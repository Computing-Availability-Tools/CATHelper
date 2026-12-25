# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""推理异常检测器（design §4.4 / spec §4.5）。

重构后检测器仅依赖 config.yaml（算法阈值）+ 运行时注入的 tk2cat 映射
（set_vocabulary）。不再依赖 mtype_config.json / token2category 预生成文件
（模型识别 fallback 已移除）：get_tk2cat 返回预计算映射或 (None, None)，
后者降级为无词表检测（rare/garbled 走 top1 logp 路径，repetition/acf/trajectory 不受影响）。
topk 由参数 topk_n 传入，消除 self.topk 首次锁定问题。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple
import numpy as np
import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    return config_data


def check_path_exists(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"path does not exist: {path}")
    return True


# 单个请求的检测结果
@dataclass
class DetectionResult:
    is_ill: bool = False
    ill_type: int = 0
    # 检出位置信息（design_anomaly_localization.md §5）：
    # - hits: 生僻字逐 token 命中 [{idx, token_id, logp_top1?, cats?, topk_ids?, rule?}]，
    #   idx 为检测序列中的绝对索引（logprob=排序后 top-1 序列；token=采样序列）；
    # - windows: 乱码/重复触发窗口 [{start, end, kind}]，end 为开区间。
    # 全部为纯 Python 类型（可 pickle 跨进程返回）。
    hits: List[Dict[str, Any]] = field(default_factory=list)
    windows: List[Dict[str, Any]] = field(default_factory=list)
    # token 模式（纯 Token 序列检测）附加输出：最早触发前缀长度（1-based）与命中规则描述；
    # logprob 模式恒为默认值。
    fired_at: int = -1
    reason: str = "" 


# localization 容量上限（防御异常形态输入，保证记录体积可控）
MAX_HITS = 200
MAX_WINDOWS = 50
# 命中详情携带的 topk 候选数
HIT_CANDIDATES = 5


# 重复检测的内部计数器
@dataclass
class RepetitionCounters:
    both: int = 0  # acf + trajectory 同时检出
    acf_only: int = 0  # 仅acf检出
    traj_only: int = 0  # 仅trajectory检出


# 生僻字/乱码检测的窗口结果
@dataclass
class RareGarbledResult:
    rare_flag: bool = False
    garbled_flag: bool = False


class ILLDetector:
    """推理异常检测器"""

    def __init__(
        self,
        config_path: str = "./configs/detector.yaml",
    ) -> None:
        # 加载配置文件
        config_data = load_yaml(config_path)
        # 验证配置参数的合法性
        self._validate_config(config_data)

        # 运行时预计算映射（middleware 注入；None -> 无词表检测）
        self._precomputed_tk2cat: Optional[Dict[str, str]] = None
        self._precomputed_vocab_size: Optional[int] = None

        # 检测算法配置参数
        self.window_size: int = config_data["window_size"]
        self.stride: int = config_data["stride"]

        _rare = config_data["rare_character"]
        self.rare_explogp_sum_thresh: float = _rare["explogp_sum_thresh"]
        self.rare_cat_thresh: int = _rare["category_thresh"]
        self.rare_top1_logp_thresh: float = _rare["top1_logp_thresh"]

        _garbled = config_data["garbled"]
        self.garbled_top1_logp_thresh: float = _garbled["top1_logp_thresh"]
        self.garbled_window_ratio: float = _garbled["window_ratio"]
        self.garbled_window_thresh: int = _garbled["window_thresh"]

        _repet = config_data["repetition"]
        _traj = _repet["trajectory"]
        self.repet_n: int = _traj["n"]
        self.repet_distinct_n_thresh: float = _traj["distinct_n_thresh"]
        self.repet_logp_thresh: float = _traj["logp_thresh"]

        _acf = _repet["acf"]
        self.w_std_threshold: float = 1e-12  # w_std_threshold: 1e-12
        self.acf_threshold: float = _acf["acf_threshold"]
        self.acf_harmonic_threshold: float = self.acf_threshold // 2  # 2倍/3倍处的谐波阈值，acf_threshold//2
        self.acf_logp_thresh: float = _acf["logp_thresh"]
        self.acf_min_period: int = 3
        self.acf_max_period: int = self.window_size // 3
        self.linalg_logp_thresh: float = 0.9

        self.single_window_thresh: int = _repet["single_window_thresh"]
        self.multi_window_thresh: int = _repet["multi_window_thresh"]

        # 符合乱码条件的窗口计数
        self._garbled_count: int = 0

        # 生僻字检测时需要过滤和删掉的类别
        self._FILTER_CATEGORIES = {"english_latin_space", "english_latin"}
        self._REMOVE_CATEGORIES = {"punctuation", "whitespace"}

    def _validate_config(self, config_data: Dict):
        """
        验证配置参数的合法性
        """
        # ========== 基础参数校验 ==========
        window_size = config_data.get("window_size")
        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError(f"window_size 必须为正整数, 当前值: {window_size}")

        stride = config_data.get("stride")
        if not isinstance(stride, int) or stride <= 0:
            raise ValueError(f"stride 必须为正整数, 当前值: {stride}")

        if window_size < stride:
            raise ValueError(f"window_size ({window_size}) 必须大于或等于 stride ({stride})")

        # ========== rare_character 校验 ==========
        rare = config_data.get("rare_character", {})
        rare_explogp = rare.get("explogp_sum_thresh")
        if not isinstance(rare_explogp, (int, float)) or not (0 <= rare_explogp <= 1):
            raise ValueError(f"rare_character.explogp_sum_thresh 必须在 0-1 之间, 当前值为: {rare_explogp}")

        category_thresh = rare.get("category_thresh")
        if not isinstance(category_thresh, int) or category_thresh < 0:
            raise ValueError(f"rare_character.category_thresh 必须为非负整数, 当前值为: {category_thresh}")

        top1_logp_thresh = rare.get("top1_logp_thresh")
        if not isinstance(top1_logp_thresh, (int, float)) or top1_logp_thresh > 0:
            raise ValueError(f"rare_character.top1_logp_thresh 必须是负数或 0, 当前值为: {top1_logp_thresh}")

        # ========== garbled 校验 ==========
        garbled = config_data.get("garbled", {})

        garbled_top1 = garbled.get("top1_logp_thresh")
        if not isinstance(garbled_top1, (int, float)) or garbled_top1 > 0:
            raise ValueError(f"garbled.top1_logp_thresh 必须是负数或 0, 当前值为: {garbled_top1}")

        garbled_ratio = garbled.get("window_ratio")
        if not isinstance(garbled_ratio, (int, float)) or not (0 <= garbled_ratio <= 1):
            raise ValueError(f"garbled.window_ratio 必须在 0-1 之间, 当前值为: {garbled_ratio}")

        garbled_window_thresh = garbled.get("window_thresh")
        if not isinstance(garbled_window_thresh, int) or garbled_window_thresh < 0:
            raise ValueError(f"garbled.window_thresh 必须为非负整数, 当前值为: {garbled_window_thresh}")

        # ========== repetition 校验 ==========
        repet = config_data.get("repetition", {})

        traj = repet.get("trajectory", {})
        traj_n = traj.get("n")
        if not isinstance(traj_n, int) or traj_n <= 0:
            raise ValueError(f"repetition.trajectory.n 必须是正整数, 当前值为: {traj_n}")

        traj_distinct = traj.get("distinct_n_thresh")
        if not isinstance(traj_distinct, (int, float)) or not (0 <= traj_distinct <= 1):
            raise ValueError(f"repetition.trajectory.distinct_n_thresh 必须在 0-1 之间, 当前值为: {traj_distinct}")

        traj_logp_thresh = traj.get("logp_thresh")
        if not isinstance(traj_logp_thresh, (int, float)) or traj_logp_thresh > 0:
            raise ValueError(f"repetition.trajectory.logp_thresh 必须是负数, 当前值为: {traj_logp_thresh}")

        acf = repet.get("acf", {})
        acf_threshold = acf.get("acf_threshold")
        if not isinstance(acf_threshold, (int, float)) or not (0 <= acf_threshold <= 1):
            raise ValueError(f"repetition.acf.acf_threshold 应该在 0-1 之间, 当前值为: {acf_threshold}")

        acf_logp_thresh = acf.get("logp_thresh")
        if not isinstance(acf_logp_thresh, (int, float)) or acf_logp_thresh > 0:
            raise ValueError(f"repetition.acf.logp_thresh 必须是负数, 当前值为: {acf_logp_thresh}")

        single_window_thresh = repet.get("single_window_thresh")
        if not isinstance(single_window_thresh, int) or single_window_thresh < 0:
            raise ValueError(f"repetition.single_window_thresh 必须为非负整数, 当前值为: {single_window_thresh}")

        multi_window_thresh = repet.get("multi_window_thresh")
        if not isinstance(multi_window_thresh, int) or multi_window_thresh < 0:
            raise ValueError(f"repetition.multi_window_thresh 必须为非负整数, 当前值为: {multi_window_thresh}")

    def set_vocabulary(self, tk2cat: Dict[str, str], vocab_size: int) -> None:
        """注入运行时生成的 token2category 映射（幂等，重复调用覆盖）。"""
        self._precomputed_tk2cat = tk2cat
        self._precomputed_vocab_size = vocab_size

    # 滑窗
    def sliding_window(self, seq: List) -> Generator[Tuple[int, List], None, None]:
        """
        生成滑窗
        return:
            i: 窗口序列的起始索引
            window_seq: 窗口序列
        """
        for i in range(0, len(seq), self.stride):
            yield i, seq[i : min(i + self.window_size, len(seq))]

    def get_tk2cat(self) -> Tuple[Optional[Dict[str, str]], Optional[int]]:
        """返回注入的预计算映射 + vocab_size；未注入 -> (None, None) 降级无词表检测。"""
        return self._precomputed_tk2cat, self._precomputed_vocab_size

    # N-gram
    def get_ngrams(self, tokens: List[int]) -> List[Tuple[int, ...]]:
        n = self.repet_n
        return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)] if len(tokens) >= n else []

    def get_distinct_n(self, tokens: List[int]) -> float:
        all_grams = self.get_ngrams(tokens)
        if not all_grams:
            return 1.0
        return len(set(all_grams)) / len(all_grams)

    # 乱码检测
    def _detect_garbled(
        self,
        window_token_ids: np.ndarray,
        window_logprobs: np.ndarray,
        tk2cat: Dict[str, int],
        vocab_size: int,
    ) -> bool:
        seq_len = len(window_logprobs)  # 当前序列长度

        # 1) 如果有词表信息,使用生僻字的检测方法
        if tk2cat is not None:
            flag, rare_character_count, _ = self._detect_rare_character(
                window_token_ids, window_logprobs, tk2cat, vocab_size
            )
            if flag and rare_character_count / seq_len > self.garbled_window_ratio:
                return True
            return False

        # 2) 如果没有词表信息
        dims = np.where(np.exp(window_logprobs).sum(-1) < self.rare_explogp_sum_thresh)[
            0
        ]  # 找出当前window里topk概率总和小于阈值的dims

        if dims.size == 0:
            return False

        if len(dims) / seq_len <= self.garbled_window_ratio:
            return False
        # window_logprobs以已降序排列, window_logprobs[:, 0]表示取序列中 top1 的 logprob
        log_dims = np.where(window_logprobs[:, 0] < self.garbled_top1_logp_thresh)[0]
        return len(log_dims) / seq_len > self.garbled_window_ratio

    # 维护_garbled_count 状态, 返回是否触发乱码警告
    def _update_garbled_state(self, garbled_flag: bool) -> bool:
        if garbled_flag:
            self._garbled_count += 1
        return self._garbled_count > self.garbled_window_thresh

    # 生僻字检测
    def _detect_rare_character(
        self,
        window_token_ids: np.ndarray,
        window_logprobs: np.ndarray,
        tk2cat: Dict[str, int],
        vocab_size: int,
        *,
        offset: int = 0,
        collect: bool = False,
    ) -> Tuple[bool, int, List[Dict[str, Any]]]:
        """生僻字检测。

        collect=True 时返回逐 token 命中详情（供 localization 落盘）；
        hits idx = offset + 窗口内位置（检测序列绝对索引）。
        """
        # 当tk2cat为None时，使用top1的logp < 阈值 来判定
        if tk2cat is None:
            # window_logprobs以已降序排列, window_logprobs[:, 0]表示取序列中 top1 的 logprob
            log_dims = np.where(window_logprobs[:, 0] < self.rare_top1_logp_thresh)[0]
            hits: List[Dict[str, Any]] = []
            if collect:
                for d in log_dims:
                    hits.append({
                        "idx": int(offset + d),
                        "token_id": int(window_token_ids[d, 0]),
                        "logp_top1": float(window_logprobs[d, 0]),
                    })
            return len(log_dims) != 0, len(log_dims), hits

        dims = np.where(np.exp(window_logprobs).sum(-1) < self.rare_explogp_sum_thresh)[
            0
        ]  # 找出当前window里topk概率总和小于阈值的dims

        if dims.size == 0:
            return False, 0, []

        cat_hit_count = 0
        hits = []
        for dim in dims:
            categories = set(
                tk2cat[str(int(item))] for item in window_token_ids[dim] if int(item) <= vocab_size
            )  # 统计topk的token-id对应的类别
            # 剔除一些类别
            if len(categories.intersection(self._FILTER_CATEGORIES)) == 2:
                categories.discard("english_latin")
            categories -= self._REMOVE_CATEGORIES
            if len(categories) > self.rare_cat_thresh:
                cat_hit_count += 1
                if collect:
                    hits.append({
                        "idx": int(offset + dim),
                        "token_id": int(window_token_ids[dim, 0]),
                        "logp_top1": float(window_logprobs[dim, 0]),
                        "cats": sorted(categories),
                        "topk_ids": [
                            int(x) for x in
                            window_token_ids[dim, :min(HIT_CANDIDATES, window_token_ids.shape[1])]
                        ],
                    })
        return cat_hit_count > 0, cat_hit_count, hits

    # 【单窗口】 轨迹检测 n-grams
    def _trajectory_detector(self, window_logprobs: List[float], window_tokens: List[int]) -> bool:
        distinct_n = self.get_distinct_n(window_tokens)
        if distinct_n >= self.repet_distinct_n_thresh:
            return False
        return np.min(window_logprobs) > self.repet_logp_thresh

    # 【单窗口】ACF检测
    def _acf_detector(self, window_logprobs: List[float]) -> bool:
        w_std = window_logprobs.std()
        if w_std < self.w_std_threshold:
            return False

        w_norm = (window_logprobs - window_logprobs.mean()) / w_std
        f = np.fft.rfft(w_norm, n=2 * self.window_size)[: self.window_size]
        acf = np.fft.irfft(f * np.conj(f)[: self.window_size])
        acf /= acf[0]

        acf_segment = acf[self.acf_min_period : self.acf_max_period + 1]
        if len(acf_segment) == 0:
            return False

        peak_lag = np.argmax(acf_segment) + self.acf_min_period
        peak_val = acf_segment[peak_lag - self.acf_min_period]
        if peak_val <= self.acf_threshold:
            return False

        harmonic_confirmed = any(
            h * peak_lag < self.window_size and acf[h * peak_lag] > self.acf_harmonic_threshold for h in [2, 3]
        )
        if not harmonic_confirmed or np.linalg.norm(acf[1:] - acf[:-1]) <= self.linalg_logp_thresh:
            return False

        return np.min(window_logprobs) > self.acf_logp_thresh

    # 【单窗口-总体判定】acf+轨迹检测
    def _detect_repetitions(
        self,
        window_logprobs: np.ndarray,
        window_tokens: List[int],
        count_res: RepetitionCounters,
    ) -> Tuple[bool, RepetitionCounters, Optional[str]]:
        # acf
        res_acf = self._acf_detector(window_logprobs)
        # 轨迹检测
        res_traj = self._trajectory_detector(window_logprobs, window_tokens)

        # 总体判定
        if res_acf and res_traj:
            count_res.both += 1
        elif res_acf:
            count_res.acf_only += 1
        elif res_traj:
            count_res.traj_only += 1

        if count_res.both > self.multi_window_thresh:
            return True, count_res, "both"
        if count_res.acf_only > self.single_window_thresh:
            return True, count_res, "acf_only"
        if count_res.traj_only > self.single_window_thresh:
            return True, count_res, "traj_only"
        return False, count_res, None

    def _sort_and_truncate_topk(
        self,
        logprobs: np.ndarray,
        token_ids: np.ndarray,
        topk: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """按 logprob 降序排序（stable）并截断到 topk 列。

        返回 (sorted_logprobs, sorted_token_ids)，形状均为 (num_tokens, topk)。
        """
        if logprobs.size == 0:
            return logprobs, token_ids
        # stable sort 保证 tie-breaking 与 Python sorted() 一致
        order = np.argsort(-logprobs, axis=1, kind="stable")
        lp_sorted = np.take_along_axis(logprobs, order, axis=1)[:, :topk]
        tid_sorted = np.take_along_axis(token_ids, order, axis=1)[:, :topk]
        return lp_sorted, tid_sorted

    # 主流程
    def detector(
        self,
        logprobs: np.ndarray,
        token_ids: np.ndarray,
        topk_n: Optional[int] = None,
    ) -> DetectionResult:
        """
        单个请求的检测入口

        Args:
            logprobs: shape=(num_tokens, topk_actual), float32
            token_ids: shape=(num_tokens, topk_actual), int32
            topk_n: top-K 截断值；None 时用全部列

        Return:
            DetectionResult 包含 is_ill 和 ill_type
        """
        # 当数据为空时，直接返回
        if logprobs.size == 0 or token_ids.size == 0:
            return DetectionResult()

        tk2cat, vocab_size = self.get_tk2cat()  # 获取token ids to category

        topk = topk_n if topk_n is not None else logprobs.shape[1]
        # 按 logprob 降序排列（stable），截断到 topk 列
        logprobs, token_ids = self._sort_and_truncate_topk(logprobs, token_ids, topk)

        # tokens = top-1 token_id（排序后）作为输出 token 序列
        tokens = token_ids[:, 0].tolist()

        # 如果logp为 nan/inf 时，直接返回 NaN Value
        if np.isnan(logprobs).any() or np.isinf(logprobs).any():
            return DetectionResult(is_ill=True, ill_type=4)

        if len(tokens) < self.stride:  # 只检测生僻字
            rare_flag, _, hits = self._detect_rare_character(
                token_ids, logprobs, tk2cat, vocab_size, collect=True
            )
            if rare_flag:
                return DetectionResult(is_ill=True, ill_type=1, hits=hits[:MAX_HITS])
            return DetectionResult()

        # 初始化状态
        self._garbled_count = 0
        rare_flag = 0
        repet_counters = RepetitionCounters()
        hits: List[Dict[str, Any]] = []
        windows: List[Dict[str, Any]] = []

        # 滑窗检测
        for start, window_tokens in self.sliding_window(tokens):
            end = start + len(window_tokens)
            window_token_ids = token_ids[start:end]

            window_logprobs = logprobs[start:end]  # 包含 topk logprobs数据
            window_top1_logprobs = window_logprobs[:, 0]  # 包含 top1 logprobs数据

            # 1) 生僻字（逐窗口收集命中详情，供 localization）
            rare_in_window, _, window_hits = self._detect_rare_character(
                window_token_ids, window_logprobs, tk2cat, vocab_size,
                offset=start, collect=True,
            )
            rare_flag = rare_in_window or rare_flag  # 即使检出生僻字，也不停止
            if window_hits:
                hits.extend(window_hits)

            # 2） 乱码（记录触发窗口）
            garbled = self._detect_garbled(window_token_ids, window_logprobs, tk2cat, vocab_size)
            if garbled:
                windows.append({"start": int(start), "end": int(end), "kind": "garbled"})
            if self._update_garbled_state(garbled):
                return DetectionResult(
                    is_ill=True, ill_type=2,
                    hits=hits[:MAX_HITS], windows=windows[:MAX_WINDOWS],
                )

            # 最后一个不完整的窗口小于阈值时跳过重复检测
            if len(window_top1_logprobs) < self.stride:
                continue

            # 3) 重复检测（记录触发窗口）
            flag_repet, repet_counters, repet_chain = self._detect_repetitions(
                window_top1_logprobs, window_tokens, repet_counters
            )
            if flag_repet:
                # 可视化口径：按触发链倒推到首个贡献窗口（连续阳性时近似重复起点），
                # 仅影响高亮范围，不影响检出判定与返回时机
                rollback_windows = (
                    self.multi_window_thresh
                    if repet_chain == "both"
                    else self.single_window_thresh
                )
                windows.append({
                    "start": int(max(0, start - rollback_windows * self.stride)),
                    "end": int(end),
                    "kind": "repet",
                })
                return DetectionResult(
                    is_ill=True, ill_type=3,
                    hits=hits[:MAX_HITS], windows=windows[:MAX_WINDOWS],
                )

        # 当检查到最后，除生僻字外无其他异常，则返回生僻字异常
        if rare_flag:
            return DetectionResult(
                is_ill=True, ill_type=1,
                hits=hits[:MAX_HITS], windows=windows[:MAX_WINDOWS],
            )
        return DetectionResult()

    # 批量处理多个请求
    def run(
        self,
        logprobs: List[np.ndarray],
        token_ids: List[np.ndarray],
        topk_n: Optional[int] = None,
    ) -> List[List]:
        """
        Args:
            logprobs: per choice 数组列表, 每个 shape=(num_tokens, topk_actual)
            token_ids: per choice 数组列表, 同上
        return:
            二维列表, 多请求下输出结果, 如:[[False,0],[True,1]] 表示第1个请求推理正常, 第2个请求推理异常,存在生僻字
        """
        nums = len(logprobs)
        results = [self.detector(logprobs[i], token_ids[i], topk_n=topk_n) for i in range(nums)]
        return [[res.is_ill, res.ill_type] for res in results]
