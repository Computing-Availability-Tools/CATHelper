# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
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

"""纯 Token 序列异常检测单文件实现（提取自 msprobe response_anomaly 新算法）。

合并自上游 5 个模块（内容不变，仅合并命名空间与重写配置路径）：

- tool_spans 段：tool_call/think 起止标记识别、因果分段过滤（_tool_spans.py）；
- rare_chars 段：生僻字/UTF-8 乱码合并检出（bad_utf8 + 门控 GBDT，_rare_chars.py）；
- repetition 段：重复/兜圈检出（64-token 块边界 V/RUN/M 组件，_repetition.py）；
- vocab 段：分词器词表解析、原始字节解码与两级查表缓存（_vocab.py）；
- TokenILLDetector：薄封装，整合两检测器输出为 DetectionResult（fired_at 仲裁 +
  全部异常位置），供 detector_runner 双算法分发调用。

配置与模型资产（与 legacy 的 configs/detector.yaml 分离）：
- configs/repetition.json      重复检测阈值（RepetitionDetector）；
- configs/rare_chars_model.npz 生僻字 GBDT 模型（RareCharDetector）；
- RareChar 判定阈值硬编码于 rare_chars 段常量（GB_GATE=0.05、score>3.85 且字母类）。
"""

from __future__ import annotations



# ===================== 工具调用区间识别与因果分段（上游 _tool_spans.py） =====================




from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 单个起止标记的 token ID 序列（单 token 为 1 元组，多 token 为有序元组）
MarkerSeq = Tuple[int, ...]
# 成对闭合的工具调用起止标记与显式思考起止标记，均为 (start_seq, end_seq)
ToolMarkerPair = Tuple[MarkerSeq, MarkerSeq]
ThinkPair = Tuple[MarkerSeq, MarkerSeq]

# 常见单 token 工具调用起止标记对，覆盖 Qwen/GLM、DeepSeek、Kimi-K2、Mistral、Llama 等主流协议
SINGLE_TOOL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
    ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
    ("<|tool_call_begin|>", "<|tool_call_end|>"),
    ("<|tool_call|>", "<|/tool_call|>"),
    ("<|call|>", "<|/call|>"),
    ("<function_call>", "</function_call>"),
    ("<|plugin|>", "<|/plugin|>"),
    ("<|action_start|>", "<|action_end|>"),
    ("[TOOL_CALLS]", "[/TOOL_CALLS]"),
    ("<|python_tag|>", "<|eom_id|>"),
)
# 常见单 token 显式思考起止标记对；其区间内出现的 tool_call 标记视为思维链引用，不触发跳过
SINGLE_THINK_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|thought_start|>", "<|thought_end|>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("[THINK]", "[/THINK]"),
    ("<thought>", "</thought>"),
)

# DeepSeek DSML 容器标签（V3.2 function_calls / V4 tool_calls / V4.1 前导空格 calls）
_DSML_TAGS = ("function_calls", "tool_calls", " calls")
# DSML 标签（含 ByteLevel 空格 Ġ 与 SentencePiece 空格 ▁ 形式）的全部非空子串，
# 用于读取 tokenizer.json 的 merges 时按需剪枝，仅保留与 DSML 标签编码相关的合并规则
_DSML_SUBS = frozenset(
    s[i:j]
    for s in ("function_calls", "tool_calls", " calls", "\u0120calls", "\u2581calls")
    for i in range(len(s))
    for j in range(i + 1, len(s) + 1)
)
# 自动识别所需的全部单 token 候选词片（单 token 起止对、Kimi-K3 XTML 及 DeepSeek DSML 前缀）
_ALL_CANDIDATES: Tuple[str, ...] = (
    *(t for p in (*SINGLE_TOOL_PAIRS, *SINGLE_THINK_PAIRS) for t in p),
    "<|open|>",
    "<|close|>",
    "<|sep|>",
    "tools",
    "think",
    "｜DSML｜",
    "<dsml:",
    "</dsml:",
)
# 与区间标记识别相关的词片全集，供 _vocab.py 在解析 tokenizer_config.json 时按需筛选附加词片
SPAN_RELEVANT_PIECES = frozenset(_ALL_CANDIDATES) | _DSML_SUBS


def _build_dsml_merge_ranks(merges: Sequence[Any]) -> Dict[Tuple[str, str], int]:
    """从 BPE merges 列表中筛选与 DSML 标签子串相关的合并规则，返回 (left, right) -> rank 优先级映射。

    兼容 tokenizer.json 中 "a b" 字符串与 ["a", "b"] 二元组两种 merges 存储格式；
    仅保留合并结果落入 _DSML_SUBS 的条目，避免为少量固定标签构造全量词表合并表。
    """
    ranks: Dict[Tuple[str, str], int] = {}
    for rank, item in enumerate(merges):
        parts = item.split(" ") if isinstance(item, str) else item
        if isinstance(parts, (list, tuple)) and len(parts) == 2 and all(isinstance(x, str) for x in parts):
            if parts[0] + parts[1] in _DSML_SUBS:
                ranks[(parts[0], parts[1])] = rank
    return ranks


def _bpe_encode_ascii(
    text: str,
    piece_to_id: Dict[str, int],
    merge_ranks: Dict[Tuple[str, str], int],
    space_char: Optional[str] = None,
) -> Optional[MarkerSeq]:
    """在无实时分词器对象时，按 BPE 合并优先级离线编码 ASCII 标签文本为 token ID 序列。

    若文本包含空格，优先替换为显式指定的 space_char（如 ByteLevel 的 Ġ 或 SentencePiece 的 ▁），
    未指定时按词表命中情况回退推断；若初始单字符或合并后词片不在 piece_to_id 中，返回 None。
    """
    if " " in text:
        # 优先使用调用方指定的空格表示字符，否则按词表存在性依次回退至 Ġ -> ▁ -> 普通空格
        rep = space_char or ("\u0120" if "\u0120" in piece_to_id else ("\u2581" if "\u2581" in piece_to_id else " "))
        text = text.replace(" ", rep)
    syms = list(text)
    if any(ch not in piece_to_id for ch in syms):
        return None
    # 按 BPE 规则循环查找当前相邻对中 rank 最小（优先级最高）的一对并自左向右贪心合并
    while len(syms) > 1:
        best = min(((merge_ranks[p], p) for p in zip(syms, syms[1:]) if p in merge_ranks), default=None)
        if best is None:
            break
        pa, pb = best[1]
        merged: List[str] = []
        i, n = 0, len(syms)
        while i < n:
            if i + 1 < n and syms[i] == pa and syms[i + 1] == pb:
                merged.append(pa + pb)
                i += 2
            else:
                merged.append(syms[i])
                i += 1
        syms = merged
    return tuple(int(piece_to_id[s]) for s in syms) if all(s in piece_to_id for s in syms) else None


def _encode_via_fn(encode_fn: Callable[[str], Any], text: str) -> Optional[MarkerSeq]:
    """安全调用分词器编码回调将 text 转为 token ID 元组；兼容 Encoding.ids 与普通序列，异常或空结果返回 None。"""
    try:
        res = encode_fn(text)
    except Exception:
        return None
    ids = res.ids if hasattr(res, "ids") else res
    return tuple(int(x) for x in ids) if ids else None


def detect_span_markers(
    piece_to_id: Dict[str, int],
    chunks: Optional[Sequence[bytes]] = None,
    merges: Optional[Sequence[Any]] = None,
    encode_fn: Optional[Callable[[str], Any]] = None,
    space_char: Optional[str] = None,
) -> Tuple[Tuple[ToolMarkerPair, ...], Tuple[ThinkPair, ...]]:
    """单次扫描词表，自动识别工具调用起止序列与显式思考起止标记对（不要求 special=True）。

    支持三类协议来源：
      1. SINGLE_TOOL_PAIRS / SINGLE_THINK_PAIRS 中的单 token 起止对；
      2. Kimi-K3 XTML 多 token 标记（<|open|>tools<|sep|> 与 <|open|>think<|sep|>）；
      3. DeepSeek DSML 多 token 容器标记（优先经 encode_fn 实时编码，不可用时回退至 merges 离线 BPE 推导）。
    返回 (tool_call_markers, think_pairs)，未识别到的协议自动跳过。
    """
    # 仅对未在 piece_to_id 直接命中的少量候选标记按需反查 chunks 字节，避免构造全词表 dict
    bytes_to_id: Dict[bytes, int] = {}
    if chunks is not None:
        needed = {s.encode("utf-8") for s in _ALL_CANDIDATES if s not in piece_to_id}
        if needed:
            for i, b in enumerate(chunks):
                if b in needed and b not in bytes_to_id:
                    bytes_to_id[b] = i
                    if len(bytes_to_id) == len(needed):
                        break

    def lookup(text: str) -> Optional[int]:
        """优先查词片字符串表，未命中时回退至 chunks UTF-8 字节反查表。"""
        tid = piece_to_id.get(text)
        return int(tid) if tid is not None else bytes_to_id.get(text.encode("utf-8"))

    tools: Dict[MarkerSeq, MarkerSeq] = {}
    thinks: Dict[MarkerSeq, MarkerSeq] = {}

    # 1) 识别单 token 工具调用与思考起止标记对（起止 token 均存在于词表才注册）
    for s_tok, e_tok in SINGLE_TOOL_PAIRS:
        sid, eid = lookup(s_tok), lookup(e_tok)
        if sid is not None and eid is not None:
            tools.setdefault((sid,), (eid,))
    for s_tok, e_tok in SINGLE_THINK_PAIRS:
        sid, eid = lookup(s_tok), lookup(e_tok)
        if sid is not None and eid is not None:
            thinks.setdefault((sid,), (eid,))

    # 2) 识别 Kimi-K3 XTML 多 token 标记：<|open|>tools<|sep|> 与 <|open|>think<|sep|>
    id_open, id_close, id_sep = lookup("<|open|>"), lookup("<|close|>"), lookup("<|sep|>")
    if id_open is not None and id_close is not None and id_sep is not None:
        id_tools, id_think = lookup("tools"), lookup("think")
        if id_tools is not None:
            tools.setdefault((id_open, id_tools, id_sep), (id_close, id_tools, id_sep))
        if id_think is not None:
            thinks.setdefault((id_open, id_think, id_sep), (id_close, id_think, id_sep))

    # 3) 识别 DeepSeek DSML 多 token 标记（去掉外侧 '<'、'</'、'>'，保证跨 BPE 上下文稳定匹配）
    dsml_specs: List[Tuple[str, int, str, int]] = []
    id_dsml = lookup("｜DSML｜")
    if id_dsml is not None:
        dsml_specs.append(("｜DSML｜", id_dsml, "｜DSML｜", id_dsml))
    id_xml_s, id_xml_e = lookup("<dsml:"), lookup("</dsml:")
    if id_xml_s is not None and id_xml_e is not None:
        dsml_specs.append(("<dsml:", id_xml_s, "</dsml:", id_xml_e))

    if dsml_specs:
        # 延迟构造 DSML 子集 merge 优先级表，并按标签缓存 BPE 尾部序列供多种前缀规格复用
        ranks: Optional[Dict[Tuple[str, str], int]] = None
        for tag in _DSML_TAGS:
            tail: Optional[MarkerSeq] = None
            tail_ready = False
            for sp, sid, ep, eid in dsml_specs:
                # 优先使用实时分词器编码，并校验首 token 与前缀一致且总长 >= 2
                if encode_fn is not None:
                    s_seq = _encode_via_fn(encode_fn, sp + tag)
                    e_seq = s_seq if sp == ep else _encode_via_fn(encode_fn, ep + tag)
                    if s_seq and e_seq and len(s_seq) >= 2 and s_seq[0] == sid and e_seq[0] == eid:
                        tools.setdefault(s_seq, e_seq)
                        continue
                # 无实时编码回调或编码未命中时，回退至 merges 离线推导标签尾部并拼接前缀 token ID
                if merges is not None:
                    if not tail_ready:
                        ranks = _build_dsml_merge_ranks(merges) if ranks is None else ranks
                        tail = _bpe_encode_ascii(tag, piece_to_id, ranks, space_char=space_char)
                        tail_ready = True
                    if tail is not None:
                        tools.setdefault((sid,) + tail, (eid,) + tail)

    return tuple(tools.items()), tuple(thinks.items())


def detect_tool_call_markers(*args: Any, **kwargs: Any) -> Tuple[ToolMarkerPair, ...]:
    """detect_span_markers 的便捷封装，仅返回从分词器词表自动识别出的工具调用起止 token 序列对。"""
    return detect_span_markers(*args, **kwargs)[0]


def _normalize_seq(seq: Any, label: str, vocab_size: Optional[int] = None) -> MarkerSeq:
    """将单个起止标记规范化为非空整数 token ID 元组，并校验元素类型与词表范围。

    支持传入单个整数 token ID 或非空 list / tuple / np.ndarray，显式拒绝 bool / np.bool_；
    若指定 vocab_size，要求所有 ID 落在 [0, vocab_size) 内，否则抛出携带 label 上下文的 ValueError。
    """
    # Python 中 bool 为 int 子类，需显式排除 bool / np.bool_ 避免误当作 token ID 0/1
    is_int = isinstance(seq, (int, np.integer)) and not isinstance(seq, (bool, np.bool_))
    raw = (seq,) if is_int else seq
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) == 0:
        raise ValueError(f"{label} must be a token id or non-empty sequence of token ids, got {seq!r}")
    out: List[int] = []
    for x in raw:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
            raise ValueError(f"{label} must contain integer token ids, got {x!r}")
        tid = int(x)
        if tid < 0 or (vocab_size is not None and tid >= vocab_size):
            raise ValueError(f"{label} token id {tid} out of range")
        out.append(tid)
    return tuple(out)


def _normalize_pairs(pairs: Any, label: str, vocab_size: Optional[int] = None) -> Tuple[ToolMarkerPair, ...]:
    """将起止标记对集合校验并规范化为去重后的 ((start_seq, end_seq), ...) 元组。

    入参为 None 时返回空元组；拒绝 str / bytes（防止非法字符串被逐字符迭代）；
    逐项要求为二元组/二元列表 (start, end) 并调用 _normalize_seq 校验元素类型与词表范围；
    若存在相同的起始序列 start_seq，按首次出现顺序保留第一条配对。
    """
    if pairs is None:
        return ()
    if isinstance(pairs, (str, bytes)):
        raise ValueError(f"{label} must be 'auto', None, or a sequence of (start, end) pairs, got {pairs!r}")
    out: Dict[MarkerSeq, MarkerSeq] = {}
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"each {label} entry must be a (start, end) pair, got {item!r}")
        s = _normalize_seq(item[0], f"{label} start", vocab_size)
        e = _normalize_seq(item[1], f"{label} end", vocab_size)
        out.setdefault(s, e)
    return tuple(out.items())


def resolve_tool_call_markers(
    tables: Dict[str, Any],
    tool_call_markers: Any = "auto",
    think_pairs: Any = "auto",
    vocab_size: Optional[int] = None,
) -> Tuple[Tuple[ToolMarkerPair, ...], Tuple[ThinkPair, ...]]:
    """结合词表元数据与调用方配置，解析最终生效的 (tool_call_markers, think_pairs)。

    解析规则：
      - tool_call_markers 为 None 或解析结果为空时，直接禁用区间跳过并返回 ((), ())；
      - 取值 'auto' 时从 tables 属性（或回退字典键 _tool_call_markers / _think_pairs）读取自动识别结果，
        若提供 vocab_size 则静默过滤越界 ID（兼容 tokenizer_config.json 中超出实际词表的附加标记）；
      - 显式传入自定义标记对时，启用严格校验并在越界或格式非法时抛出 ValueError。
    """
    if tool_call_markers is None:
        return (), ()

    def resolve_one(val: Any, name: str):
        """解析单个标记配置项：'auto' 读取词表元数据并容错过滤越界项，显式配置执行严格校验。"""
        if isinstance(val, str) and val == "auto":
            norm = _normalize_pairs(getattr(tables, name, tables.get(f"_{name}", ())), name)
            if vocab_size is None:
                return norm
            return tuple((s, e) for s, e in norm if all(t < vocab_size for t in s) and all(t < vocab_size for t in e))
        return _normalize_pairs(val, name, vocab_size=vocab_size)

    spans = resolve_one(tool_call_markers, "tool_call_markers")
    if not spans:
        return (), ()
    thinks = () if think_pairs is None else resolve_one(think_pairs, "think_pairs")
    return spans, thinks


def _index_by_first(pairs: Sequence[Tuple[MarkerSeq, Any]]) -> Dict[int, List[Tuple[List[int], Any]]]:
    """按起始序列的首个 token ID 建立倒排索引，同桶内按长度降序排列以支持最长前缀优先匹配。

    同时将起始序列预转为 list，便于扫描阶段与 tok_list 切片直接做等值比较。
    """
    idx: Dict[int, List[Tuple[List[int], Any]]] = {}
    for s, e in pairs:
        idx.setdefault(s[0], []).append((list(s), e))
    for entries in idx.values():
        entries.sort(key=lambda item: -len(item[0]))
    return idx


def _find_seq(tok_list: List[int], seq: MarkerSeq, start: int) -> int:
    """在 tok_list[start:] 中查找目标 token 序列 seq 的首次出现下标，未命中返回 -1。

    借助 list.index 沿首 token 快速跳跃定位；多 token 序列校验完整切片，
    失配时步进 1 位继续查找以正确处理重叠前缀（如在 [1, 1, 1, 2] 中查找 (1, 1, 2)）。
    """
    first, k = seq[0], len(seq)
    target = list(seq) if k > 1 else None
    limit, pos = len(tok_list) - k + 1, start
    while pos < limit:
        try:
            pos = tok_list.index(first, pos, limit)
        except ValueError:
            return -1
        if target is None or tok_list[pos : pos + k] == target:
            return pos
        pos += 1
    return -1


def split_non_tool_segments(
    tokens: Sequence[int],
    tool_call_markers: Tuple[ToolMarkerPair, ...],
    think_pairs: Tuple[ThinkPair, ...] = (),
    tool_spans: Optional[List[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    """因果扫描 token 序列，返回所有非 tool_call 区间在原始序列中的半开切片 [(start, end), ...]。

    扫描语义：
      - 快路径：若序列中不出现任何工具起始首 token，直接返回 [(0, n)]，避免构造 Python 列表；
      - 思考区保护：显式 <think>...</think> 内出现的 tool_call 标记不触发跳过（未闭合思考区保护至序列末尾）；
      - 闭合校验：仅当 tool_call 起始标记匹配到对应结束标记时才跳过该区间（期间字面 </think> 不打断跳过），
        未闭合起始标记仅推进游标继续向后扫描，不丢弃尾部内容，也不影响后续闭合调用的跳过；
      - 工具区间输出：当传入 tool_spans 列表时，按扫描顺序追加所有成对闭合的 tool_call 半开区间 (start, end)。
    """
    tok = np.asarray(tokens, dtype=np.int64)
    n = len(tok)
    if n == 0 or not tool_call_markers:
        return [(0, n)] if n else []

    # 1) 向量化快路径预检：无任何工具起始首 token 命中时直接返回整段，免去思考标记扫描与 list 转换
    tool_firsts = {s[0] for s, _ in tool_call_markers}
    tool_hits = (
        np.flatnonzero(tok == next(iter(tool_firsts)))
        if len(tool_firsts) == 1
        else np.flatnonzero(np.isin(tok, np.fromiter(tool_firsts, dtype=np.int64)))
    )
    if not len(tool_hits):
        return [(0, n)]

    # 2) 汇总工具与思考起始首 token 的候选下标并建立倒排索引（think_firsts 已被包含时直接复用 tool_hits）
    think_firsts = {s[0] for s, _ in think_pairs}
    cand_pos = (
        tool_hits.tolist()
        if think_firsts <= tool_firsts
        else np.flatnonzero(np.isin(tok, np.fromiter(tool_firsts | think_firsts, dtype=np.int64))).tolist()
    )
    tool_by_first, think_by_first = _index_by_first(tool_call_markers), _index_by_first(think_pairs)
    tok_list = tok.tolist()

    def match(table: Dict[int, List[Tuple[List[int], Any]]], pos: int) -> Tuple[int, Any]:
        """在 pos 处按倒排桶（已按长度降序）执行最长前缀匹配，返回 (匹配长度, 结束序列) 或 (0, None)。"""
        for s_list, end_seq in table.get(tok_list[pos], ()):
            if tok_list[pos : pos + len(s_list)] == s_list:
                return len(s_list), end_seq
        return 0, None

    # 3) 按候选位置因果推进：cursor 标记已消费区间右边界，seg_start 标记当前待输出的非工具切片起点
    segs: List[Tuple[int, int]] = []
    seg_start = cursor = 0
    for pos in cand_pos:
        if pos < cursor:
            continue
        # 优先判定思考区：进入后跳过至思考结束标记（未闭合则保护至末尾），屏蔽思考内容中的工具标记引用
        k, end_seq = match(think_by_first, pos)
        if k:
            end_pos = _find_seq(tok_list, end_seq, pos + k)
            cursor = n if end_pos < 0 else end_pos + len(end_seq)
            continue
        # 判定工具调用区：仅跳过成对闭合区间，未闭合时仅推进 cursor 以继续识别后续闭合调用
        k, end_seq = match(tool_by_first, pos)
        if k:
            end_pos = _find_seq(tok_list, end_seq, pos + k)
            if end_pos < 0:
                cursor = pos + k
                continue
            if pos > seg_start:
                segs.append((seg_start, pos))
            end = end_pos + len(end_seq)
            if tool_spans is not None:
                tool_spans.append((pos, end))
            cursor = seg_start = end

    if seg_start < n:
        segs.append((seg_start, n))
    return segs


# ===================== 生僻字/UTF-8 乱码检测器（上游 _rare_chars.py） =====================



import codecs
from collections.abc import Sequence
import os
import unicodedata as unicd
import zipfile

import numpy as np

from .logging import get_logger

logger = get_logger()

# 路径长度校验常量（上游 FileCheckConst 等价值）
DIRECTORY_LENGTH = 4096
FILE_NAME_LENGTH = 255


# 20 类 token 文字/符号分类编码（0..19）；序列首尾无邻居哨兵使用编码 31
_CLS_A = "space_punct latin digit han kana hangul cyrillic greek arabic hebrew thai"
_CLS_B = "indic other_letter symbol emoji partial replacement control mixed combining special"
CLASSES = f"{_CLS_A} {_CLS_B}".split()
CI = {c: i for i, c in enumerate(CLASSES)}
_LET_NAMES = "latin han kana hangul cyrillic greek arabic hebrew thai indic other_letter mixed".split()
# 标记 12 类文字字母（用于统计前缀同文字字母占比 fs 与局部窗口占比 fsw）
_LET = np.isin(np.arange(len(CLASSES)), [CI[c] for c in _LET_NAMES])
# K=16 种首尾邻接字符细分类别（见 _charcat）；WIN=64 为 fsw 回看字母数；GB_GATE=0.05 为少数文字 GBDT 门控阈值
K, WIN, GB_GATE = 16, 64, 0.05
_CJK_PUNCT_A = "\u3002\uff0c\u3001\uff1b\uff1a\uff1f\uff01\u201c\u201d\u2018\u2019\uff08\uff09"
_CJK_PUNCT_B = "\u3010\u3011\u300a\u300b\u2014\u2026\u00b7\u300c\u300d\u300e\u300f\u3008\u3009"
_CJK_PUNCT = set(_CJK_PUNCT_A + _CJK_PUNCT_B)
# Unicode 字母码点区间（成对的半开区间 [lo, hi)）到 10 类具体文字名称的映射
_LETTER_SCRIPTS = (
    ((0x0, 0x250, 0x1E00, 0x1F00, 0xFF21, 0xFF5B), "latin"),
    ((0x370, 0x400, 0x1F00, 0x2000), "greek"),
    ((0x400, 0x530), "cyrillic"),
    ((0x590, 0x600), "hebrew"),
    ((0x600, 0x700, 0x750, 0x780, 0xFB50, 0xFF00), "arabic"),
    ((0x900, 0xE00), "indic"),
    ((0xE00, 0xE80), "thai"),
    ((0x3040, 0x3100, 0x31F0, 0x3200, 0xFF66, 0xFFA0), "kana"),
    ((0xAC00, 0xD7B0, 0x1100, 0x1200, 0x3130, 0x3190), "hangul"),
    ((0x3400, 0xA000, 0xF900, 0xFB00, 0x20000, 0x31350), "han"),
)
# 非拉丁文字名称到 16 类邻接字符细分编码（见 _charcat）的归并映射
_SCRIPT_CAT = {
    "han": 9,
    "kana": 13,
    "hangul": 13,
    "greek": 11,
    "cyrillic": 11,
    "arabic": 11,
    "hebrew": 11,
    "thai": 11,
    "indic": 11,
    "other_letter": 11,
}
# GBDT 模型的 21 维输入特征：
#   cls/pcls/ncls : 当前/前/后 token 的文字类编码（序列外邻居取哨兵 31）
#   first/last    : 当前 token 首/尾字符的粗粒度类型（0..5，见 _kind）；lead 为是否以空白字节开头
#   pcat/ncat     : 前 token 尾字符 / 后 token 首字符的 16 类细分编码（0..15，见 _charcat）
#   fs / fsw      : 当前文字类在前缀全部字母 / 最近 64 个字母中的同类别占比
#   answer        : 是否已进入 think_end 之后的正式回答阶段；bad_utf8 为增量 UTF-8 解码是否损坏
#   u / u_mean    : token 内字符在参考语料中的最小 / 平均 log10 一元频率
#   cp / cn       : 首字符前接 pcat、尾字符后接 ncat 的平滑 log10 条件转移概率
#   c_max / c_mean: token 内字符传统字符集稀有层级（0..4，见 _codec_tier）的最大值 / 均值
#   c_len / c_rare / c_nscripts : 解码字符长度、是否含层级 >= 3 的生僻字符、非标点空白文字体系数
_GB_A = "cls pcls ncls first last lead pcat ncat fs fsw answer bad_utf8"
_GB_B = "u u_mean cp cn c_max c_mean c_len c_rare c_nscripts"
GB_INPUTS = f"{_GB_A} {_GB_B}".split()
# 仅依赖单 token 自身的 11 维静态特征列，在词表加载期预计算存入 tables["tf"]
_TOKF_NAMES = "cls first last lead u u_mean c_max c_mean c_len c_rare c_nscripts".split()
_TOKF_COLS = [GB_INPUTS.index(k) for k in _TOKF_NAMES]
_COL = {k: i for i, k in enumerate(GB_INPUTS)}
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")
DEFAULT_MODEL_PATH = os.path.join(CONFIGS_DIR, "rare_chars_model.npz")
_MAX_FILE_BYTES = 512 * 1024 * 1024
_MAX_NPZ_ENTRIES = 64

_TIER_CACHE, _MODEL_CACHE = {}, {}


def _warn_if_symlink(path):
    """逐级检查路径组件是否包含软链接；若命中则记录安全提示日志（不阻断读取）。"""
    cur = os.path.sep if os.path.isabs(path) else ""
    for part in os.path.abspath(path).split(os.path.sep):
        if not part:
            continue
        cur = os.path.join(cur, part) if cur else part
        if os.path.islink(cur):
            logger.warning(f"The path component [{cur}] is a soft link. Please ensure the file is trusted.")


def check_read_file(path, max_size=_MAX_FILE_BYTES):
    """校验输入文件的存在性、软链接提示、路径长度、常规文件类型、可读性及字节大小上限，返回规范化真实路径。"""
    raw = os.path.expanduser(os.fspath(path))
    if not os.path.exists(raw):
        raise FileNotFoundError(f"{path}: file not found")
    _warn_if_symlink(raw)
    real = os.path.realpath(raw)
    if len(real) > DIRECTORY_LENGTH or len(os.path.basename(real)) > FILE_NAME_LENGTH:
        raise ValueError(f"{path}: file path length exceeds limit")
    if not os.path.isfile(real):
        raise ValueError(f"{path}: expected a regular file")
    if not os.access(real, os.R_OK):
        raise PermissionError(f"{path}: file is not readable")
    if os.path.getsize(real) > max_size:
        raise ValueError(f"{path}: file size exceeds {max_size} bytes")
    return real


def check_read_dir(path):
    """校验输入目录的存在性、软链接提示、路径长度、目录类型及可读性，返回规范化真实路径。"""
    raw = os.path.expanduser(os.fspath(path))
    if not os.path.exists(raw):
        raise FileNotFoundError(f"{path}: directory not found")
    _warn_if_symlink(raw)
    real = os.path.realpath(raw)
    if len(real) > DIRECTORY_LENGTH:
        raise ValueError(f"{path}: directory path length exceeds limit")
    if not os.path.isdir(real):
        raise ValueError(f"{path}: expected a directory")
    if not os.access(real, os.R_OK):
        raise PermissionError(f"{path}: directory is not readable")
    return real


def load_safe_npz(real_path, max_size=_MAX_FILE_BYTES):
    """预检 .npz 归档的条目数、路径穿越风险与解压总大小（防 Zip 炸弹），并以禁用 pickle 方式安全加载数组。"""
    with zipfile.ZipFile(real_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_NPZ_ENTRIES:
            raise ValueError(f"{real_path}: too many entries in .npz archive")
        total = 0
        for member in infos:
            if os.path.isabs(member.filename) or ".." in member.filename.replace("\\", "/").split("/"):
                raise ValueError(f"{real_path}: unsafe archive entry {member.filename!r}")
            total += member.file_size
            if total > max_size:
                raise ValueError(f"{real_path}: uncompressed .npz size exceeds {max_size} bytes")
    with np.load(real_path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _script(ch):
    """根据 Unicode 码点与通用类别，判定单个字符所属的文字或符号类别名称。"""
    o, cat = ord(ch), unicd.category(ch)
    if o == 0xFFFD:
        return "replacement"
    if cat in ("Cc", "Cf", "Co", "Cs", "Cn") and ch not in "\n\r\t":
        return "control"
    if cat[0] == "M":
        return "combining"
    if cat[0] == "N" and cat[1:] == "d":
        return "digit" if o < 128 else "other_letter"
    if cat[0] == "L":
        for rng, name in _LETTER_SCRIPTS:
            if any(rng[j] <= o < rng[j + 1] for j in range(0, len(rng), 2)):
                return name
        return "other_letter"
    if cat == "So" and (o >= 0x1F000 or 0x2600 <= o < 0x2800):
        return "emoji"
    return "symbol" if cat in ("So", "Sm", "Sc", "Sk") and o >= 128 else "space_punct"


def _classify(s):
    """聚合解码文本 s 中所有非空白标点字符的类别，确定整个 token 的主类别名称（多语种字母混杂记为 mixed）。"""
    kinds = {_script(ch) for ch in s} - {"space_punct"}
    for k in ("replacement", "control"):
        if k in kinds:
            return k
    letters = kinds - {"digit", "combining", "symbol", "emoji"}
    if letters:
        return "mixed" if len(letters) > 1 else next(iter(letters))
    return next((k for k in ("emoji", "symbol", "combining", "digit") if k in kinds), "space_punct")


def _kind(ch):
    """粗粒度字符类型：0 空/空白、1 小写字母、2 大写字母、3 数字、4 标点符号、5 无大小写字母（如汉字/假名/阿拉伯文）。"""
    if not ch or ch.isspace():
        return 0
    return 3 if ch.isdigit() else ((1 if ch.islower() else 2 if ch.isupper() else 5) if ch.isalpha() else 4)


def _charcat(ch):
    """邻接上下文的 16 类字符细分编码（0 空、1 空白、2 换行、3/4 大小写拉丁、5 数字、6..8/14/15 ASCII 标点、9..13 非拉丁）。"""
    if not ch or ch.isspace():
        return 0 if not ch else (2 if ch in "\n\r" else 1)
    o = ord(ch)
    if o < 128:
        if "a" <= ch <= "z":
            return 3
        if "A" <= ch <= "Z":
            return 4
        if "0" <= ch <= "9":
            return 5
        if ch in ".,;:!?":
            return 6
        if ch in "()[]{}\"'`":
            return 7
        if ch == "\\":
            return 14
        return 15 if ch == "_" else 8
    s = _script(ch)
    if s == "latin":
        return 4 if ch.isupper() else 3
    if s in _SCRIPT_CAT:
        return _SCRIPT_CAT[s]
    return 10 if (0x3000 <= o < 0x3040 or 0xFF00 <= o < 0xFF66 or unicd.category(ch)[0] == "P") else 12


def _enc(ch, codec):
    """尝试以指定传统字符集编码单个字符；若该字符不在编码表内则返回 None。"""
    try:
        return ch.encode(codec)
    except UnicodeEncodeError:
        return None


def _codec_tier(ch):
    """基于传统字符编码标准评估字符生僻度（0..4，数值越大越罕见）。

    0: 可打印 ASCII 与常规空白；
    1: GB2312 一级汉字（0xB0-0xD7）、Big5 常用字（0xA4-0xC6）、EUC-KR 常用谚文、平片假名、Latin-1、基础希腊及常用标点；
    2: GB2312 二级字、EUC-KR 次常用字、Latin-2、基础西里尔/阿拉伯/希伯来/天城文/TIS-620 泰文及 Emoji；
    3: GBK 扩展汉字、非常用字母变体及一般符号；
    4: 超出 GBK 的极生僻汉字、罕见扩展文字、控制/未分配字符及 U+FFFD。
    """
    t = _TIER_CACHE.get(ch)
    if t is not None:
        return t
    o, cat = ord(ch), unicd.category(ch)
    if o < 128:
        t = 0 if (ch >= " " or ch in "\n\r\t") else 4
    elif o == 0xFFFD or cat in ("Cc", "Cf", "Co", "Cs", "Cn"):
        t = 4
    else:
        s = _script(ch)
        if s == "han":
            b2 = _enc(ch, "gb2312")
            if b2:
                t = 1 if 0xB0 <= b2[0] <= 0xD7 else 2
            else:
                b5 = _enc(ch, "big5")
                t = (1 if 0xA4 <= b5[0] <= 0xC6 else 3) if b5 else (3 if _enc(ch, "gbk") else 4)
        elif s == "hangul":
            b = _enc(ch, "euc_kr")
            t = (1 if len(b) == 2 and 0xB0 <= b[0] <= 0xC8 else 2) if b else 4
        elif s == "kana":
            t = 1 if (0x3041 <= o <= 0x3096) or (0x30A1 <= o <= 0x30FA) or o in (0x30FC, 0x30FB) else 3
        elif s == "latin":
            t = 1 if _enc(ch, "iso8859_1") else (2 if _enc(ch, "iso8859_2") else 3)
        elif s == "greek":
            t = 1 if (0x0391 <= o <= 0x03A9 and o != 0x03A2) or (0x03B1 <= o <= 0x03C9) else 3
        elif s == "cyrillic":
            t = 2 if (0x0410 <= o <= 0x044F) or o in (0x0401, 0x0451) else 4
        elif s == "arabic":
            t = 2 if 0x0621 <= o <= 0x064A else 4
        elif s == "thai":
            t = 2 if _enc(ch, "tis_620") else 4
        elif s in ("hebrew", "indic"):
            t = 2 if (0x05D0 <= o <= 0x05EA) or (0x0904 <= o <= 0x0939) else 3
        elif ch in _CJK_PUNCT or (0x2000 <= o <= 0x206F) or (0x2190 <= o <= 0x22FF) or _enc(ch, "gb2312"):
            t = 1
        else:
            t = 2 if s == "emoji" else 3
    _TIER_CACHE[ch] = t
    return t


class _TableDict(dict):
    """支持弱引用的查表字典子类，便于实例级二级缓存在进程缓存逐出时随 GC 自动释放。"""


class _PackedBytes(Sequence):
    """将词表 bytes 列表紧凑打包为单一连续字节块与偏移数组，消除海量小对象碎片。"""

    __slots__ = ("_buf", "_off")

    def __init__(self, chunks):
        self._buf = b"".join(chunks)
        dtype = np.int32 if len(self._buf) <= np.iinfo(np.int32).max else np.int64
        self._off = np.r_[dtype(0), np.cumsum(np.fromiter(map(len, chunks), dtype=dtype, count=len(chunks)))]

    @property
    def nbytes(self):
        return len(self._buf) + int(self._off.nbytes)

    def __len__(self):
        return len(self._off) - 1

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        i = int(idx) + (len(self) if int(idx) < 0 else 0)
        if not 0 <= i < len(self):
            raise IndexError("packed token index out of range")
        return self._buf[int(self._off[i]) : int(self._off[i + 1])]


def load_rare_model():
    """加载并缓存内置生僻字 GBDT 打分模型及字符频率/转移统计表。"""
    p = check_read_file(DEFAULT_MODEL_PATH)
    mkey = (p, os.stat(p).st_mtime_ns)
    if mkey not in _MODEL_CACHE:
        d = load_safe_npz(p)
        inputs = [str(x) for x in d["gb_inputs"]]
        cols = [GB_INPUTS.index(k) for k in inputs]
        pad_row = np.full((1, K), np.float32(d["uni_default_c"]), dtype=np.float32)
        d["mkey"] = mkey
        d["ch_idx"] = {chr(int(c)): i for i, c in enumerate(d["uni_cp"].tolist())}
        d["pv_pad"] = np.vstack((np.asarray(d["uni_prev"], dtype=np.float32), pad_row))
        d["nx_pad"] = np.vstack((np.asarray(d["uni_next"], dtype=np.float32), pad_row))
        d["cols"] = None if cols == list(range(len(GB_INPUTS))) else np.array(cols)
        d["uses_fsw"] = "fsw" in inputs
        _MODEL_CACHE[mkey] = d
    return _MODEL_CACHE[mkey]


def build_rare_tables(chunks, texts, bad_u8, special_ids, model):
    """从解码后的词表预构建逐 token 生僻字检测查表字典（在线检测仅按 token ID 直接索引）。"""
    vocab_size = len(chunks)
    rcls = np.zeros(vocab_size, np.int8)
    u8 = np.asarray(bad_u8, dtype=bool).copy()
    fcat = np.zeros(vocab_size, np.int8)
    lcat = np.zeros(vocab_size, np.int8)
    def_u = float(model["uni_default_u"])
    ch_idx, u_arr = model["ch_idx"], model["uni_u"]
    default_ch = len(model["uni_prev"])
    ch_dtype = np.uint16 if default_ch <= np.iinfo(np.uint16).max else np.int32
    fch = np.full(vocab_size, default_ch, dtype=ch_dtype)
    lch = np.full(vocab_size, default_ch, dtype=ch_dtype)
    # 额外预留第 vocab_size 行作为序列外边界哨兵（索引 -1 时读取到类别码 31）
    tf = np.zeros((vocab_size + 1, len(_TOKF_COLS)), np.float32)
    tf[:vocab_size, 4:6], tf[vocab_size, 0] = def_u, 31
    sp_code, part_code = CI["special"], CI["partial"]

    for i, (b, s, is_bad) in enumerate(zip(chunks, texts, u8.tolist())):
        lead_v = b[:1] in (b" ", b"\n", b"\t", b"\r")
        if is_bad:
            rcls[i] = sp_code if i in special_ids else part_code
        else:
            rcls[i] = sp_code if i in special_ids else CI[_classify(s)]
        first_v, last_v = _kind(s[:1]), _kind(s[-1:])
        fcat[i], lcat[i] = _charcat(s[:1]), _charcat(s[-1:])
        u_v, um_v, cmx, cmn, cln, crr, cns = def_u, def_u, 0.0, 0.0, 0.0, 0.0, 0.0
        # 非特殊 token：残缺 UTF-8 字节赋予高稀有度默认分 3.5；正常文本提取字符一元频率、邻接转移与编码层级
        if rcls[i] != sp_code:
            if is_bad:
                cmx = cmn = 3.5
            elif s:
                us = [float(u_arr[ch_idx[ch]]) if ch in ch_idx else def_u for ch in s]
                u_v, um_v = float(np.float32(min(us))), float(np.float32(sum(us) / len(us)))
                if s[0] in ch_idx:
                    fch[i] = ch_idx[s[0]]
                if s[-1] in ch_idx:
                    lch[i] = ch_idx[s[-1]]
                tiers = [_codec_tier(ch) for ch in s]
                cmx, cmn = float(max(tiers)), float(np.float32(sum(tiers) / len(tiers)))
                cln, crr = float(len(s)), float(cmx >= 3)
                cns = float(len({_script(ch) for ch in s} - {"space_punct"}))
        tf[i] = (rcls[i], first_v, last_v, lead_v, u_v, um_v, cmx, cmn, cln, crr, cns)
    return _TableDict(
        rcls=rcls,
        u8=u8,
        bytes=_PackedBytes(chunks),
        # 末尾补 0 使 prv/nxt 为 -1（序列起止边界外）时自动映射至类别 0（无邻接字符）
        lcat_s=np.r_[lcat, np.int8(0)],
        fcat_s=np.r_[fcat, np.int8(0)],
        fch=fch,
        lch=lch,
        tf=tf,
    )


def _gb_score(m, x_mat):
    """在堆序完全二叉树数组上向量化计算 GBDT 决策函数分值（gb_base + 各树命中的叶子权重之和）。"""
    if not len(x_mat):
        return np.zeros(0)
    if m["cols"] is not None:
        x_mat = x_mat[:, m["cols"]]
    feat, thr, cat, mask, leaf = m["gb_feat"], m["gb_thr"], m["gb_cat"].astype(bool), m["gb_mask"], m["gb_leaf"]
    n, num_trees, depth = len(x_mat), len(feat), int(m["gb_depth"])
    node = np.zeros((n, num_trees), np.int64)
    rows, cols = np.arange(n)[:, None], np.arange(num_trees)
    for _ in range(depth):
        v = x_mat[rows, feat[cols, node]]
        # 类别分裂节点：mask 第 v 位为 1 走左子树（2*node+1），为 0 走右子树（2*node+2）；数值节点：v > thr 走右子树
        go_r = ((mask[cols, node] >> np.clip(v, 0, 31).astype(np.int64)) & 1) == 0
        node = 2 * node + 1 + np.where(cat[cols, node], go_r, v > thr[cols, node])
    leaf_idx = node - ((1 << depth) - 1)
    return float(m["gb_base"]) + np.ascontiguousarray(leaf[cols, leaf_idx]).sum(1)


def _bad_utf8(tok, tables):
    """流式增量 UTF-8 校验：识别跨 token 拼合失败产生的新增 U+FFFD（合法多字节拆分与流末尾未完结字节前缀不报错）。"""
    out = np.zeros(len(tok), bool)
    u8, by = tables["u8"], tables["bytes"]
    need = u8[tok]
    if not need.any():
        return out
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for i in range(int(np.argmax(need)), len(tok)):
        t = int(tok[i])
        if u8[t] or dec.getstate()[0]:
            b = by[t]
            # 仅当增量解码输出的替换符多于该 token 自身字面已有的 U+FFFD 时，才属于字节流拼合损坏
            out[i] = dec.decode(b).count("\ufffd") > b.decode("utf-8", "ignore").count("\ufffd")
    return out


def _share(cls, isl):
    """计算每个字母 token 的类别在截至当前的全部字母 token 中的累积占比（非字母位置恒为 1.0）。"""
    fs = np.ones(len(cls))
    li = np.flatnonzero(isl)
    if len(li):
        lc = cls[li]
        if not (lc == int(lc[0])).all():
            tot = np.arange(1, len(li) + 1)
            for c in np.unique(lc).tolist():
                m = lc == c
                fs[li[m]] = np.cumsum(m)[m] / tot[m]
    return fs


def _window_share(cls, isl, idx):
    """计算指定位置 idx 处的字母类别在其前序最多 WIN (64) 个字母中的平滑占比 (cnt + 1) / (win_len + 1)。"""
    out = np.ones(len(idx))
    letter_mask = isl[idx]
    if letter_mask.any():
        seq, j = cls[isl], (np.cumsum(isl) - isl)[idx]
        lo, c = np.maximum(j - WIN, 0), cls[idx]
        for cc in np.unique(c[letter_mask]).tolist():
            cum = np.r_[0, np.cumsum(seq == cc)]
            sel = letter_mask & (c == cc)
            out[sel] = (cum[j[sel]] - cum[lo[sel]] + 1) / (j[sel] - lo[sel] + 1)
    return out


class RareCharDetector:
    """基于纯 Token ID 序列的整条记录生僻字与 UTF-8 乱码检测器。"""

    def __init__(self, tables, model, think_end=None, tool_call_markers="auto", think_pairs="auto"):
        """绑定预构建词表查表字典、GBDT 打分模型、思考结束 token ID 及工具调用排除规则。"""
        self.tables = tables
        self.model = model
        self.think_end = think_end
        vocab_size = len(tables["rcls"])
        self.tool_call_markers, self.think_pairs = resolve_tool_call_markers(
            tables,
            tool_call_markers=tool_call_markers,
            think_pairs=think_pairs,
            vocab_size=vocab_size,
        )

    def _check_tokens(self, tokens):
        """将输入转为一维 int64 数组，并校验所有 token ID 均落在词表有效区间 [0, vocab_size) 内。"""
        tok = np.asarray(tokens, np.int64)
        if tok.ndim != 1:
            raise ValueError(f"tokens must be a 1D sequence of token IDs, got shape {tok.shape}")
        vocab_size = len(self.tables["rcls"])
        if len(tok) and (int(tok.min()) < 0 or int(tok.max()) >= vocab_size):
            raise ValueError(f"token id out of range [0, {vocab_size})")
        return tok

    def _segment_features(self, tok, segs):
        """在非 tool_call 分段上提取特征：保留跨段累计语种占比与 answer，断开段界邻接与 UTF-8 状态。"""
        tables = self.tables
        seg_slices = [tok[s:e] for s, e in segs]
        cat_tok = seg_slices[0] if len(seg_slices) == 1 else np.concatenate(seg_slices)
        total = len(cat_tok)

        cls = tables["rcls"][cat_tok]
        isl = _LET[cls]
        fs = _share(cls, isl)
        prv, nxt = np.r_[-1, cat_tok[:-1]], np.r_[cat_tok[1:], -1]

        if len(seg_slices) == 1:
            bad_utf8 = _bad_utf8(cat_tok, tables)
        else:
            bad_utf8 = np.zeros(total, bool)
            cur = 0
            for seg_tok in seg_slices:
                m = len(seg_tok)
                prv[cur] = -1
                nxt[cur + m - 1] = -1
                bad_utf8[cur : cur + m] = _bad_utf8(seg_tok, tables)
                cur += m

        answer = np.ones(total, bool) if self.think_end is None else np.zeros(total, bool)
        if self.think_end is not None:
            hit = np.flatnonzero(cat_tok == self.think_end)
            if len(hit):
                first_hit = int(hit[0])
                answer[first_hit:] = True

        pcat, ncat = tables["lcat_s"][prv], tables["fcat_s"][nxt]
        gb = np.full(total, -np.inf)
        gate = np.flatnonzero((fs < GB_GATE) | bad_utf8)
        if len(gate):
            t, pc, nc = cat_tok[gate], pcat[gate], ncat[gate]
            x_mat = np.empty((len(gate), len(GB_INPUTS)))
            x_mat[:, _TOKF_COLS] = tables["tf"][t]
            no_text = x_mat[:, _COL["c_len"]] == 0.0
            x_mat[no_text, _COL["u"]] = x_mat[no_text, _COL["u_mean"]] = float(self.model["uni_default_u"])
            x_mat[:, _COL["pcls"]] = tables["tf"][prv[gate], 0]
            x_mat[:, _COL["ncls"]] = tables["tf"][nxt[gate], 0]
            x_mat[:, _COL["pcat"]], x_mat[:, _COL["ncat"]] = pc, nc
            x_mat[:, _COL["cp"]] = self.model["pv_pad"][tables["fch"][t], pc]
            x_mat[:, _COL["cn"]] = self.model["nx_pad"][tables["lch"][t], nc]
            x_mat[:, _COL["fs"]] = fs[gate]
            x_mat[:, _COL["fsw"]] = _window_share(cls, isl, gate) if self.model["uses_fsw"] else 1.0
            x_mat[:, _COL["answer"]], x_mat[:, _COL["bad_utf8"]] = answer[gate], bad_utf8[gate]
            gb[gate] = _gb_score(self.model, x_mat)
        return {
            "fs": fs,
            "cls": cls,
            "letter": isl,
            "bad_utf8": bad_utf8,
            "answer": answer,
            "gb": gb,
        }

    def record_features(self, tokens):
        """提取整条 token 序列的语种占比、增量 UTF-8 损坏标记及门控 GBDT 异常分值。"""
        tok = self._check_tokens(tokens)
        n = len(tok)
        if not n:
            return {
                "fs": np.zeros(0),
                "cls": np.zeros(0, np.int8),
                "letter": np.zeros(0, bool),
                "bad_utf8": np.zeros(0, bool),
                "answer": np.zeros(0, bool),
                "gb": np.zeros(0),
            }
        return self._segment_features(tok, [(0, n)])

    def detect(self, tokens):
        """按拦截规则检测生僻字或乱码异常，返回 (首次触发前缀长度 fired_at, 规则名)。"""
        tok = self._check_tokens(tokens)
        n = len(tok)
        if not n:
            return -1, ""
        segs = (
            split_non_tool_segments(tok, self.tool_call_markers, self.think_pairs)
            if self.tool_call_markers
            else [(0, n)]
        )
        return self._detect_segments(tok, segs)

    def _detect_segments(self, tok, segs):
        """在已切分的非 tool_call 区间上执行生僻字与乱码检测，返回 (原始 1-based fired_at, 规则名)。"""
        if not segs:
            return -1, ""
        n = len(tok)
        is_full = len(segs) == 1 and segs[0] == (0, n)
        feat = self._segment_features(tok, segs)
        if is_full:
            orig_pos = None
            seg_end_1b = None
        else:
            orig_pos = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in segs])
            seg_end_1b = np.concatenate([np.full(e - s, e, dtype=np.int64) for s, e in segs])

        # 拦截规则：触发确定性 UTF-8 损坏与高置信度 GBDT 字母异常
        # 第三项为右邻居依赖偏移：bad_utf8 为纯因果逐字节校验（0 -> pos+1）；GBDT 特征依赖 pos+1（1 -> min(pos+2, seg_end)）
        checks = [
            (feat["bad_utf8"], "bad_utf8", 0),
            ((feat["gb"] > 3.85) & feat["letter"], "gb>3.85 & letter", 1),
        ]
        best, best_at = (-1, ""), None
        for mask, name, lookahead in checks:
            h = np.flatnonzero(mask)
            if len(h):
                idx = int(h[0])
                if is_full:
                    fired_at = min(idx + 1 + lookahead, n)
                else:
                    fired_at = min(int(orig_pos[idx]) + 1 + lookahead, int(seg_end_1b[idx]))
                if best_at is None or fired_at < best_at:
                    best_at = fired_at
                    best = fired_at, name
        return best


# ===================== 重复生成与兜圈推理检测器（上游 _repetition.py） =====================



import json
import os

import numpy as np



# 词表归一化后为空（纯空白/标点）的分隔符标记，不进入归一化词流 x
SEP = -1
# 特征评估的原始 token 块步长
BLOCK = 64
# N-gram 历史统计的回看窗口长度（按归一化词位置计）
H = 4096
# 64 位复合键中低 24 位存归一化位置下标（最高支持 2^24 个归一化词），高 40 位存 N-gram 哈希
POSBITS = 24
POSMASK = (1 << POSBITS) - 1
# 单个位置的历史同 N-gram 计数封顶值
CCAP = 255
# 统计的归一化 N-gram 阶数（4-gram 与 8-gram）
NGS = (4, 8)
# 位置级 N-gram 标志：
#   A2/A3/A5 : 窗口 H 内此前已出现 >= 2/3/5 次（即当前至少是第 3/4/6 次出现）
#   P        : 等距周期标志（c >= 2 且前两次间距满足 |d2 - 2*d1| <= d1 >> 3）
#   N        : 新颖标志（窗口 H 内此前出现 0 次，死循环时趋近于 0）
FLAGS = ("A2", "A3", "A5", "P", "N")
# N-gram 标志比例滑窗长度（按归一化词位置计，不足窗口长度时记为 NaN）
WINS = (256, 512, 1024)
# 原始 token 维度的结构特征（sep / ws_frac / chars）回看窗口长度
RAW_W = 256
# 句级近似复述参数：计入统计的最短句长 4、强制切句上限 256、历史比较句数 512、MinHash 最少一致种子数 3/4
SENT_MIN, SENT_MAX, SENT_HIST, SENT_AGREE = 4, 256, 512, 3
SEEDS = np.array([0x51ED27, 0x9E3779, 0x7F4A7C, 0x2545F4], np.uint64)
SDUP_NS = (16,)
WREP_WINS = (1024, 2048)
MARK_WINS = (1024,)
# 连续相同闭合 tool_call 撞墙兜底阈值与允许的纯分隔符间隔上限（兼容 \n 与 DSML 外侧 >/<）
TOOL_REPEAT_MIN = 32
_TOOL_REPEAT_MAX_GAP = 8
# 每个块边界输出的 38 维特征列名顺序
FEATS = [
    *[f"{f}_n{ng}_W{w}" for ng in NGS for f in FLAGS for w in WINS],
    "sep",
    "ws_frac",
    "chars",
    "run",
    *[f"wrep_W{w}" for w in WREP_WINS],
    *[f"mark_W{w}" for w in MARK_WINS],
    *[f"sdup_N{n}" for n in SDUP_NS],
]
# 无进展思维链（CoT）绕圈推理常反复出现的中英文反思/转折词（归一化后全小写字母数字）
MARKERS = {
    "wait",
    "hmm",
    "alternatively",
    "actually",
    "maybe",
    "perhaps",
    "but",
    "however",
    "reconsider",
    "again",
    "no",
    "ok",
    "okay",
    "let",
    "不过",
    "或者",
    "等等",
    "嗯",
    "但是",
    "可能",
    "再",
    "重新",
    "还是",
    "对吗",
}
DEFAULT_CONFIG_PATH = os.path.join(CONFIGS_DIR, "repetition.json")
VOCAB_FIELDS = {"norm", "letter", "chars", "ws", "run_char", "marker", "send"}
_NPZ_CACHE = {}
_CONFIG_CACHE = {}

# SplitMix64 64 位黄金比例步进常数与两级雪崩混合乘子（见 _mix）
_HASH_C1 = np.uint64(0x9E3779B97F4A7C15)
_HASH_C2 = np.uint64(0xBF58476D1CE4E5B9)
_HASH_C3 = np.uint64(0x94D049BB133111EB)
# 64 位 FNV 标准质数，用作 N-gram 多项式滚动哈希的乘法基数
_PRIME = np.uint64(0x100000001B3)
# 64 位复合键的高 40 位哈希掩码（清零低 POSBITS=24 位的位置槽）
_HI = np.uint64(~POSMASK & 0xFFFFFFFFFFFFFFFF)
# 最低位置 1 强制转为奇数（与 2^64 互质），保证模 2^64 线性哈希无退化碰撞
_SEED_MUL = SEEDS | np.uint64(1)


def _mix(x):
    """SplitMix64 64 位整数混淆函数，将离散词 ID 打散为均匀分布的无符号整数。"""
    x = np.asarray(x, np.int64).view(np.uint64) + _HASH_C1
    x = (x ^ (x >> np.uint64(30))) * _HASH_C2
    x = (x ^ (x >> np.uint64(27))) * _HASH_C3
    return x ^ (x >> np.uint64(31))


def _ngram_hi(ids_window, m, ng):
    """计算长度为 m + ng - 1 的窗口内 m 个连续 ng-gram 的多项式滚动哈希，并仅保留高 40 位。"""
    x = _mix(ids_window)
    h = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for i in range(ng):
            end = i + m
            h = h * _PRIME + x[i:end]
    return h & _HI


def _flags(c, d1, d2):
    """将窗口内历史频次 c 与最近两次间距 d1、d2 转为位置标志字典（P 允许 d1 >> 3 即 1/8 周期抖动）。"""
    c, d1, d2 = (np.asarray(a, np.int64) for a in (c, d1, d2))
    return {
        "A2": c >= 2,
        "A3": c >= 3,
        "A5": c >= 5,
        "P": (c >= 2) & (np.abs(d2 - 2 * d1) <= (d1 >> 3)),
        "N": c == 0,
    }


def _boundaries(n):
    """生成长度为 n 的序列对应的评估块边界（64, 128, ...；若末尾不满 64 则补齐 n）。"""
    b = list(range(BLOCK, n + 1, BLOCK))
    if not b or b[-1] != n:
        b.append(n)
    return np.array(b, np.int64) if n else np.zeros(0, np.int64)


def _minhash(ids):
    """基于 4 组线性同余种子计算词集合的 MinHash 签名（句内重复词不影响最小值）。"""
    x = _mix(np.asarray(ids, np.int64))
    with np.errstate(over="ignore"):
        return (x[:, None] * _SEED_MUL + SEEDS).min(0)


def _sentences(norm, send, sep, seg_starts=()):
    """按句末符号或长度上限切分有效句子（>= SENT_MIN 词），返回 [(句末原始 token 下标, 是否近似复述)]。"""
    starts = set(seg_starts)
    out, cur, hist = [], [], []
    for i, (n, e) in enumerate(zip(norm.tolist(), send.tolist())):
        if i in starts:
            cur = []
        if n != sep:
            cur.append(n)
        if e or len(cur) >= SENT_MAX:
            if len(cur) >= SENT_MIN:
                mh = _minhash(cur)
                # 与前 SENT_HIST 句比较，至少 SENT_AGREE (3/4) 个哈希分量一致即视为复述句
                hist_arr = np.array(hist[-SENT_HIST:], np.uint64).reshape(-1, len(SEEDS))
                out.append((i, bool(((hist_arr == mh).sum(1) >= SENT_AGREE).any())))
                hist.append(mh)
            cur = []
    return out


def _position_stats(x, ng, answer_at=None):
    """向量化统计每个归一化位置在回看窗口 H 内的同 N-gram 历史频次 c 及最近两次间距 d1、d2。"""
    m = len(x)
    c, d1, d2 = (np.zeros(m, np.int64) for _ in range(3))
    if m < ng:
        return c, d1, d2
    j = np.arange(ng - 1, m, dtype=np.int64)
    # 将高 40 位 N-gram 哈希与低 24 位位置下标 j 拼入单个 uint64，排序后同哈希元素自然按位置升序排列
    keys = _ngram_hi(x, m - ng + 1, ng) | j.astype(np.uint64)
    s = np.sort(keys)
    hi = np.searchsorted(s, keys)
    floor = np.maximum(j - H, 0)
    if answer_at is not None:
        # 隔离思考与回答阶段：回答段复述思考段内容属正常总结，因此 j >= answer_at 时回看下界不越过 answer_at
        floor = np.where(j >= answer_at, np.maximum(floor, answer_at), floor)
    lo = np.searchsorted(s, (keys & _HI) | floor.astype(np.uint64))
    cnt = hi - lo
    pos = (s & np.uint64(POSMASK)).astype(np.int64)
    a = j - pos[np.maximum(hi - 1, 0)]
    b = j - pos[np.maximum(hi - 2, 0)]
    start = ng - 1
    c[start:] = np.minimum(cnt, CCAP)
    d1[start:] = np.where(cnt >= 1, a, 0)
    d2[start:] = np.where(cnt >= 2, b, 0)
    return c, d1, d2


def _win(cs, m_arr, w):
    """通过前缀和数组 cs 计算各边界最近 w 个元素的均值；不足 w 个元素时返回 NaN。"""
    out = np.full(len(m_arr), np.nan)
    ok = m_arr >= w
    out[ok] = (cs[m_arr[ok]] - cs[m_arr[ok] - w]) / w
    return out


def _runs_max(rc, chars):
    """无循环计算截至每个 token 的单一非空白字符跨连续 token 历史最大累计字符数。"""
    n = len(rc)
    if n == 0:
        return np.zeros(0, np.int64)
    # 当单字符码点变化或遇到非纯单字符 token (rc < 0) 时开启新段，用分段前缀和相减得到当前连击长度
    brk = np.ones(n, bool)
    brk[1:] = (rc[1:] != rc[:-1]) | (rc[1:] < 0)
    seg = np.cumsum(brk) - 1
    val = np.where(rc >= 0, chars, 0).astype(np.int64)
    cs = np.cumsum(val)
    start = np.flatnonzero(brk)
    seg_base = np.r_[0, cs][start]
    run_here = cs - seg_base[seg]
    run_here[rc < 0] = 0
    return np.maximum.accumulate(run_here)


def _answer_start(tok, keep, think_end):
    """定位首个 think_end 标记对应的归一化流起始下标；无思考结束标记时返回 None。"""
    if think_end is None:
        return None
    hit = np.flatnonzero(tok == think_end)
    if not len(hit):
        return None
    end = int(hit[0])
    return int(np.count_nonzero(keep[:end]))


def _features(tok, tables, think_end, seg_starts=()):
    """在所有评估块边界上提取因果的 38 维重复与兜圈特征矩阵（边界 bnd[k] 仅读取前 bnd[k] 个 token）。"""
    tok = np.asarray(tok, np.int64)
    n = len(tok)
    bnd = _boundaries(n)

    # 1) 过滤纯标点/空白分隔符 (SEP)，构建归一化词流 x，并建立原始块边界到归一化词数的映射 m_arr
    norm = tables["norm"][tok]
    keep = norm != SEP
    x = norm[keep].astype(np.int64)
    m_arr = np.r_[0, np.cumsum(keep)][bnd]
    answer_at = _answer_start(tok, keep, think_end)
    cols = {}

    # 2) N-gram 滑窗特征（30 列）：按归一化窗口 WINS (256/512/1024) 统计 4/8-gram 各标志位占比
    for ng in NGS:
        fl = _flags(*_position_stats(x, ng, answer_at))
        for f in FLAGS:
            cs = np.r_[0, np.cumsum(fl[f])]
            for w in WINS:
                cols[f"{f}_n{ng}_W{w}"] = _win(cs, m_arr, w)

    # 3) 原始 token 窗口结构特征（最近 RAW_W=256 个 token 的分隔符率、空白字符率、字符总数）与全局最长单字符连击 run
    lo = np.maximum(bnd - RAW_W, 0)
    span = np.maximum(bnd - lo, 1)
    sep_cs = np.r_[0, np.cumsum(~keep)]
    ch = tables["chars"][tok].astype(np.int64)
    ws = tables["ws"][tok].astype(np.int64)
    ch_cs, ws_cs = np.r_[0, np.cumsum(ch)], np.r_[0, np.cumsum(ws)]
    cols["sep"] = (sep_cs[bnd] - sep_cs[lo]) / span
    chars = ch_cs[bnd] - ch_cs[lo]
    cols["ws_frac"] = np.where(chars > 0, (ws_cs[bnd] - ws_cs[lo]) / np.maximum(chars, 1), 0.0)
    cols["chars"] = chars.astype(np.float64)
    rm = _runs_max(tables["run_char"][tok].astype(np.int64), ch)
    cols["run"] = rm[bnd - 1].astype(np.float64) if n else np.zeros(0)

    # 4) 词级重复率 wrep（归一化窗口内非首次出现的词占比）与反思词密度 mark（原始 token 窗口占比）
    rep = np.ones(len(x), bool)
    rep[np.unique(x, return_index=True)[1]] = False
    rcs = np.r_[0, np.cumsum(rep)]
    for w in WREP_WINS:
        cols[f"wrep_W{w}"] = _win(rcs, m_arr, w)
    mcs = np.r_[0, np.cumsum(tables["marker"][tok])]
    for w in MARK_WINS:
        cols[f"mark_W{w}"] = _win(mcs, bnd, w)

    # 5) MinHash 句级复述率 sdup：仅纳入在当前边界前已闭合的句子（side="left" 保证句末下标 < bnd 的因果性）
    sf = _sentences(norm, tables["send"][tok], SEP, seg_starts=seg_starts)
    s_idx = np.searchsorted(np.array([e for e, _ in sf], np.int64), bnd, side="left")
    dcs = np.r_[0, np.cumsum([d for _, d in sf])]
    for nn in SDUP_NS:
        cols[f"sdup_N{nn}"] = _win(dcs, s_idx, nn)

    mat = np.stack([cols[f] for f in FEATS], 1).astype(np.float32) if n else np.zeros((0, len(FEATS)), np.float32)
    return bnd, mat


def _vllm_first_prefix(tok, mn, mx, c):
    """查找存在周期 p in [mn, mx] 连续重复 c 次的最短前缀长度 t；未触发返回 -1。"""
    tok = np.asarray(tok, np.int64)
    n, best = len(tok), -1
    for p in range(max(mn, 1), mx + 1):
        need = (c - 1) * p
        if c * p > n:
            break
        # eq[i] 对应 tok[i + p] == tok[i]；通过一阶差分定位首个长度 >= (c - 1) * p 的全 True 区间
        eq = tok[p:] == tok[:-p]
        d = np.diff(np.r_[0, eq.view(np.int8), 0])
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        k = (e - s) >= need
        if k.any():
            t = int(s[k][0]) + p + need
            best = t if best < 0 else min(best, t)
    return best


def _tool_repeat_first(tok, tool_spans, norm_table, min_count=TOOL_REPEAT_MIN):
    """检查无正文间隔下连续完全相同的闭合 tool_call 是否达到 min_count 次，命中时返回 (第 N 次闭合位置, 原因)。"""
    if len(tool_spans) < min_count:
        return -1, ""
    prev_s = prev_e = streak = 0
    for s, e in tool_spans:
        if streak > 0 and (e - s) == (prev_e - prev_s) and 0 <= s - prev_e <= _TOOL_REPEAT_MAX_GAP:
            gap_ok = s == prev_e or bool((norm_table[tok[prev_e:s]] == SEP).all())
            same = gap_ok and np.array_equal(tok[prev_s:prev_e], tok[s:e])
        else:
            same = False
        streak = streak + 1 if same else 1
        prev_s, prev_e = s, e
        if streak >= min_count:
            return e, f"tool_call_repeat>={min_count}"
    return -1, ""


def _describe(comp):
    k = comp["kind"]
    if k == "M":
        parts = [f"{comp['feat']}>={comp['theta']}"]
        if comp.get("S", 1) > 1:
            parts.append(f" S{comp['S']}")
        if comp.get("guard") is not None:
            parts.append(f" sep<={comp['guard']}")
        if comp.get("nov"):
            parts.append(f" {comp['nov']['feat']}<={comp['nov']['max']}")
        for a in comp.get("and", []):
            op = ">=" if "min" in a else "<="
            parts.append(f" & {a['feat']}{op}{a.get('min', a.get('max'))}")
        return "".join(parts)
    if k == "V":
        return f"vllm[{comp['mn']},{comp['mx']}]x{comp['c']}"
    if k == "RUN":
        return f"run>={comp['min_chars']}"
    raise ValueError(f"unsupported repetition component kind: {k}")


def build_repetition_tables(chunks, texts, bad_u8, piece_lens, missing_ids, special_ids):
    """从解码后的词表构建重复检测所需的 7 列一维查表数组。

    各列含义：
      - norm     : 小写字母数字归一化词 ID（纯标点/空白为 SEP = -1；特殊 token 与残缺字节各自分配独立 ID）
      - letter   : 归一化形式是否含字母（残缺 UTF-8 字节 token 亦标为 True）
      - chars    : 解码字符数（int16 饱和截断）
      - ws       : 空白字符数（int16 饱和截断）
      - run_char : 若整个 token 由同一非空白字符重复组成（如 "===="），记录该字符码点，否则为 -1
      - marker   : 归一化词是否命中思维链反思词表 MARKERS
      - send     : 是否包含句末标点（. ? ! 。 ？ ！）或换行符
    """
    vocab_size = len(chunks)
    norm = np.full(vocab_size, SEP, np.int32)
    letter = np.zeros(vocab_size, bool)
    chars = np.zeros(vocab_size, np.int16)
    ws = np.zeros(vocab_size, np.int16)
    run_char = np.full(vocab_size, -1, np.int32)
    marker = np.zeros(vocab_size, bool)
    send = np.zeros(vocab_size, bool)
    ids = {}

    for i, (b, s, is_bad, plen) in enumerate(zip(chunks, texts, bad_u8.tolist(), piece_lens.tolist())):
        if i in missing_ids:
            continue
        if i in special_ids:
            norm[i] = ids.setdefault(("special", i), len(ids) + 1)
            chars[i] = min(int(plen), 32767)
            continue
        if is_bad:
            norm[i] = ids.setdefault(("bytes", b), len(ids) + 1)
            letter[i] = True
            chars[i] = 1
            continue
        chars[i] = min(len(s), 32767)
        send[i] = any(c in ".?!。？！\n" for c in s)
        ws[i] = min(sum(c.isspace() for c in s), 32767)
        if s and not s[0].isspace() and s == s[0] * len(s):
            run_char[i] = ord(s[0])
        key = "".join(c for c in s.lower() if c.isalnum())
        if key:
            norm[i] = ids.setdefault(key, len(ids) + 1)
            letter[i] = any(c.isalpha() for c in key)
            marker[i] = key in MARKERS
    return _TableDict(norm=norm, letter=letter, chars=chars, ws=ws, run_char=run_char, marker=marker, send=send)


def validate_repetition_tables(tables, source="<memory>"):
    """校验重复检测词表的 7 个必需字段均存在，且为一维等长的数值或布尔数组。"""
    missing = VOCAB_FIELDS - set(tables.keys())
    if missing:
        raise ValueError(f"{source}: not a repetition vocabulary: missing {', '.join(sorted(missing))}")
    vocab_size = len(tables["norm"])
    for k in VOCAB_FIELDS:
        if tables[k].ndim != 1 or len(tables[k]) != vocab_size or tables[k].dtype.kind not in "biuf":
            raise ValueError(f"{source}: invalid {k}")
    return tables


def load_vocab_npz(path):
    """安全加载并校验预构建的 7 列重复检测词表 .npz 文件（按路径与修改时间缓存）。"""
    abspath = check_read_file(path)
    key = (abspath, os.stat(abspath).st_mtime_ns)
    if key not in _NPZ_CACHE:
        tables = load_safe_npz(abspath)
        validate_repetition_tables(tables, source=abspath)
        tables["_path"] = abspath
        _NPZ_CACHE[key] = tables
    return _NPZ_CACHE[key]


def load_repetition_config(config=None):
    """加载并缓存重复检测规则组件配置（支持直接传入字典或 JSON 文件路径）。"""
    if isinstance(config, dict):
        return config
    abspath = check_read_file(config if config is not None else DEFAULT_CONFIG_PATH)
    key = (abspath, os.stat(abspath).st_mtime_ns)
    if key not in _CONFIG_CACHE:
        with open(abspath, encoding="utf-8") as f:
            _CONFIG_CACHE[key] = json.load(f)
    return _CONFIG_CACHE[key]


class RepetitionDetector:
    """基于纯 Token ID 序列的整条记录重复生成与兜圈推理检测器。"""

    def __init__(self, tables, think_end=None, config=None, tool_call_markers="auto", think_pairs="auto"):
        self.tables = validate_repetition_tables(tables)
        self.think_end = think_end
        self.cfg = load_repetition_config(config)
        self.comps = self.cfg["components"]
        unsupported = {c["kind"] for c in self.comps} - {"V", "RUN", "M"}
        if unsupported:
            raise ValueError(f"unsupported repetition component kinds: {sorted(unsupported)}")
        vocab_size = len(self.tables["norm"])
        self.tool_call_markers, self.think_pairs = resolve_tool_call_markers(
            self.tables,
            tool_call_markers=tool_call_markers,
            think_pairs=think_pairs,
            vocab_size=vocab_size,
        )

    @classmethod
    def from_npz(cls, path, think_end="auto", config=None, tool_call_markers="auto", think_pairs="auto"):
        """从预构建的词表 .npz 文件直接构造检测器（think_end='auto' 时读取归档内的 chat / think_end 元数据）。"""
        tables = load_vocab_npz(path)
        vocab_size = len(tables["norm"])
        if think_end == "auto":
            if tables.get("chat") is not None and bool(tables["chat"]):
                resolved_think = None
            elif tables.get("think_end") is not None and int(tables["think_end"]) >= 0:
                resolved_think = int(tables["think_end"])
            else:
                raise ValueError("think_end='auto' requires bundle metadata in the .npz file")
        elif think_end is None:
            resolved_think = None
        else:
            bad_type = isinstance(think_end, (bool, np.bool_)) or not isinstance(think_end, (int, np.integer))
            if bad_type or not 0 <= int(think_end) < vocab_size:
                raise ValueError(f"invalid think_end={think_end!r} for vocab size {vocab_size}")
            resolved_think = int(think_end)
        return cls(
            tables,
            think_end=resolved_think,
            config=config,
            tool_call_markers=tool_call_markers,
            think_pairs=think_pairs,
        )

    def _check_tokens(self, tokens):
        tok = np.asarray(tokens, np.int64)
        if tok.ndim != 1:
            raise ValueError(f"tokens must be a 1D sequence of token IDs, got shape {tok.shape}")
        vocab_size = len(self.tables["norm"])
        if len(tok) and (int(tok.min()) < 0 or int(tok.max()) >= vocab_size):
            raise ValueError(f"token id out of range [0, {vocab_size})")
        return tok

    def record_features(self, tokens):
        """校验输入 token 序列并提取各评估块边界上的 38 维重复与兜圈特征矩阵。"""
        tok = self._check_tokens(tokens)
        return _features(tok, self.tables, self.think_end)

    def _detect_segment(self, tok, think_end, seg_starts=()):
        bnd, feat_mat = _features(tok, self.tables, think_end, seg_starts=seg_starts)
        col = {f: i for i, f in enumerate(FEATS)}
        best = (-1, "")
        for comp in self.comps:
            k = comp["kind"]
            if seg_starts and (k != "M" or not comp["feat"].startswith("sdup_")):
                continue
            if k == "M":
                # 窗口尚未填满产生的 NaN 按保守方向替换（下界条件填 -1，上界条件填 2），确保不误触发
                cond = np.nan_to_num(feat_mat[:, col[comp["feat"]]].astype(np.float64), nan=-1) >= comp["theta"]
                if comp.get("guard") is not None:
                    cond &= feat_mat[:, col["sep"]].astype(np.float64) <= comp["guard"]
                if comp.get("nov"):
                    nov_col = col[comp["nov"]["feat"]]
                    cond &= np.nan_to_num(feat_mat[:, nov_col].astype(np.float64), nan=2) <= comp["nov"]["max"]
                for a in comp.get("and", []):
                    v = feat_mat[:, col[a["feat"]]].astype(np.float64)
                    cond &= np.nan_to_num(v, nan=-1) >= a["min"] if "min" in a else np.nan_to_num(v, nan=2) <= a["max"]
            elif k == "RUN":
                cond = feat_mat[:, col["run"]] >= comp["min_chars"]
            else:
                # V 组件（精确周期重复）与流式每块检查语义对齐：在 >= 首次重复前缀长度 t 的首个块边界上报
                t = _vllm_first_prefix(tok, comp["mn"], comp["mx"], comp["c"])
                cond = np.zeros(len(bnd), bool)
                if t >= 0:
                    idx = int(np.searchsorted(bnd, t))
                    cond[idx:] = True
            # 要求条件在连续 S 个评估块边界上均成立；多组件同边界命中时保留配置列表中靠前的组件
            streak, hit = 0, -1
            for i, ok in enumerate(cond.tolist()):
                streak = streak + 1 if ok else 0
                if streak >= comp.get("S", 1):
                    hit = int(bnd[i])
                    break
            if hit >= 0 and (best[0] < 0 or hit < best[0]):
                best = hit, _describe(comp)
        return best

    def _detect_segments(self, tok, segs, tool_spans=()):
        """在已切分的非 tool_call 区间及闭合 tool_call 区间上执行重复检测，返回原始坐标系下最早触发位置与描述。"""
        if not segs and not tool_spans:
            return -1, ""
        if len(segs) == 1 and segs[0] == (0, len(tok)):
            return self._detect_segment(tok, self.think_end)
        best = (-1, "")
        if segs:
            answer_seen = False
            for s, e in segs:
                seg = tok[s:e]
                seg_te = None if answer_seen else self.think_end
                at, reason = self._detect_segment(seg, seg_te)
                if at >= 0:
                    best = (s + at, reason)
                    break
                if not answer_seen and self.think_end is not None and bool((seg == self.think_end).any()):
                    answer_seen = True
            if len(segs) > 1:
                cat_tok = np.concatenate([tok[s:e] for s, e in segs])
                orig_pos = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in segs])
                seg_starts = np.cumsum([e - s for s, e in segs[:-1]], dtype=np.int64).tolist()
                cat_at, cat_reason = self._detect_segment(cat_tok, self.think_end, seg_starts=seg_starts)
                if cat_at >= 0:
                    orig_at = int(orig_pos[cat_at - 1]) + 1
                    if best[0] < 0 or orig_at < best[0]:
                        best = (orig_at, cat_reason)
        if self.comps and tool_spans:
            tr_at, tr_reason = _tool_repeat_first(tok, tool_spans, self.tables["norm"])
            if tr_at >= 0 and (best[0] < 0 or tr_at < best[0]):
                best = (tr_at, tr_reason)
        return best

    def detect(self, tokens):
        """检测重复生成或兜圈推理异常，返回 (最早触发块边界 fired_at, 命中组件描述)；正常时返回 (-1, "")。"""
        tok = self._check_tokens(tokens)
        if not len(tok):
            return -1, ""
        tool_spans = []
        segs = (
            split_non_tool_segments(tok, self.tool_call_markers, self.think_pairs, tool_spans=tool_spans)
            if self.tool_call_markers
            else [(0, len(tok))]
        )
        return self._detect_segments(tok, segs, tool_spans=tool_spans)


# ===================== 分词器词表解析与两级查表缓存（上游 _vocab.py） =====================




from collections import OrderedDict
import itertools
import json
import os
import sys
from threading import RLock
from typing import Any, Optional, Tuple
import weakref

import numpy as np



def _default_cache_max_bytes(default_mb: int = 256) -> int:
    raw = os.environ.get("MSPROBE_VOCAB_CACHE_MB", "").strip()
    return int(raw) * 1024 * 1024 if raw.isdigit() and int(raw) > 0 else default_mb * 1024 * 1024


THINK_MARKERS = ("</think>", "<|end_of_thought|>", "[/THINK]", "<|thought_end|>")
_TOKENIZER_DICT_KEYS = ("tokenizer", "model_or_tokenizer", "model_path", "tokenizer_path")
_BUNDLE_CACHE_MAX = 64
_BUNDLE_CACHE_MAX_BYTES = _default_cache_max_bytes()
_NONWEAK_CACHE_MAX = 16

# 进程级统一缓存锁与全局单调访问序号（路径缓存、弱引用对象缓存与非弱引用对象缓存共享同一字节预算按 LRU 逐出）
_CACHE_LOCK = RLock()
_CACHE_SEQ = itertools.count()
# 文件路径级缓存：bkey -> [bundle, size, seq]
_BUNDLE_CACHE: OrderedDict = OrderedDict()
# 内存分词器实例缓存：支持弱引用对象存 _OBJ_CACHE（宿主回收即释放），不支持弱引用对象存 _NONWEAK_OBJ_CACHE
_OBJ_CACHE: OrderedDict = OrderedDict()
_NONWEAK_OBJ_CACHE: OrderedDict = OrderedDict()


def _byte_decoder():
    """构造 GPT-2 ByteLevel BPE 字符到单字节（0..255）的逆映射（68 个控制/空白字节自 U+0100 起顺延）。"""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {chr(c): b for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _steps(node):
    """递归展开 tokenizer.json 中可能嵌套为 Sequence 的 decoder / pre_tokenizer 阶段节点。"""
    if isinstance(node, dict):
        if node.get("type") == "Sequence":
            items = node.get("decoders") or node.get("pre_tokenizers") or ()
        else:
            items = (node,)
        for sub in items:
            if sub is node:
                yield node
            else:
                yield from _steps(sub)


def _make_encode_fn(tok_obj: Any, *, tiktoken: bool = False):
    """构造兼容 HF Fast / tokenizers / tiktoken / 慢速分词器的安全编码回调。"""
    enc = getattr(tok_obj, "encode", None)
    if not callable(enc):
        enc = getattr(getattr(tok_obj, "backend_tokenizer", None), "encode", None)
    if not callable(enc):
        return None
    kw = {"allowed_special": "all"} if tiktoken else {"add_special_tokens": False}

    def _enc(text: str) -> Any:
        try:
            return enc(text, **kw)
        except TypeError:
            return enc(text)

    return _enc


def _parse_spec_with_spans(spec, extra_special=(), encode_fn=None, extra_pieces=None):
    """解析 HuggingFace tokenizer.json 结构，还原原始 UTF-8 字节串、特殊标记及工具/思考起止标记。"""
    model = spec.get("model") if isinstance(spec, dict) else None
    vocab_raw = model.get("vocab") if isinstance(model, dict) else None
    # Unigram 模型的 vocab 为 [[piece, score], ...] 列表；BPE 模型通常为 {piece: id} 字典
    if isinstance(vocab_raw, list):
        id_p = {i: e[0] for i, e in enumerate(vocab_raw)}
    elif isinstance(vocab_raw, dict):
        id_p = {int(i): str(p) for p, i in vocab_raw.items()}
    else:
        raise ValueError("invalid tokenizer JSON model.vocab")
    p2i = {p: i for i, p in id_p.items()}
    sp_ids = {int(x) for x in extra_special}
    added = {}
    nxt = max(id_p, default=-1) + 1
    for tok in spec.get("added_tokens", ()):
        c = tok["content"]
        tid = p2i.get(c, int(tok["id"]) if "id" in tok else nxt)
        if c not in p2i:
            id_p[tid] = c
            p2i[c] = tid
            nxt = max(nxt, tid + 1)
        added[tid] = c
        if tok.get("special", False):
            sp_ids.add(tid)
    vocab_size = max(id_p, default=-1) + 1

    # 识别解码器方案：GPT-2 ByteLevel vs SentencePiece（Metaspace / Unigram / ▁ 替换 / <0xXX> ByteFallback）
    decs = list(_steps(spec.get("decoder")))
    dtypes = {d.get("type") for d in decs}
    ptypes = {p.get("type") for p in _steps(spec.get("pre_tokenizer"))}
    is_bl = ("ByteLevel" in dtypes) or (not dtypes and "ByteLevel" in ptypes)
    has_rep = any(d.get("type") == "Replace" and d.get("pattern", {}).get("String") == "\u2581" for d in decs)
    is_spm = bool(dtypes & {"Metaspace", "ByteFallback"}) or model.get("type") == "Unigram" or has_rep
    bf = "ByteFallback" in dtypes or (is_spm and "<0x00>" in p2i and "<0xFF>" in p2i)
    bd = _byte_decoder() if is_bl else None
    rep = next((d.get("replacement", "\u2581") for d in decs if d.get("type") == "Metaspace"), "\u2581")

    chunks = []
    piece_lens = np.zeros(vocab_size, dtype=np.int32)
    missing_ids = set()
    for i in range(vocab_size):
        if i not in id_p:
            missing_ids.add(i)
            sp_ids.add(i)
            chunks.append(b"")
            continue
        p = id_p[i]
        piece_lens[i] = len(p)
        if is_bl:
            try:
                b = bytes(bd[c] for c in p)
            except KeyError as e:
                # added_tokens / special_tokens 或 get_vocab() 宽松模式下可能直接存放字面 UTF-8 字符而非 ByteLevel 映射字符
                if i not in added and i not in sp_ids and not spec.get("_lenient"):
                    raise ValueError(f"token {i} outside ByteLevel alphabet") from e
                b = p.encode("utf-8")
        elif is_spm and i not in sp_ids and i not in added:
            b = None
            if bf and len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
                try:
                    b = bytes([int(p[3:5], 16)])
                except ValueError:
                    pass
            chunks.append(p.replace(rep, " ").encode("utf-8") if b is None else b)
            continue
        else:
            b = p.encode("utf-8")
        chunks.append(b)
    think_det = next((int(p2i[m]) for m in THINK_MARKERS if m in p2i), None)
    merges = model.get("merges") if isinstance(model, dict) else None
    p2i_spans = {**extra_pieces, **p2i} if extra_pieces else p2i
    space_char = "\u0120" if is_bl else ("\u2581" if is_spm else None)
    tool_markers, think_pairs = detect_span_markers(
        p2i_spans, chunks=chunks, merges=merges, encode_fn=encode_fn, space_char=space_char
    )
    return chunks, piece_lens, missing_ids, sp_ids, think_det, tool_markers, think_pairs


def _parse_spec(spec, extra_special=()):
    """解析 HuggingFace tokenizer.json 结构，还原每个 token ID 对应的原始 UTF-8 字节串与特殊标记集合。"""
    return _parse_spec_with_spans(spec, extra_special)[:5]


def _parse_object_with_spans(tok_obj, extra_pieces=None):
    """按优先级解析内存分词器实例：tokenizers.Tokenizer -> HF Fast -> tiktoken -> 慢速 get_vocab()。"""
    extra = {int(x) for x in (getattr(tok_obj, "all_special_ids", None) or ())}
    raw_json = None
    if hasattr(tok_obj, "to_str") and callable(tok_obj.to_str) and hasattr(tok_obj, "get_vocab_size"):
        raw_json = tok_obj.to_str()
    elif hasattr(tok_obj, "backend_tokenizer") and hasattr(tok_obj.backend_tokenizer, "to_str"):
        raw_json = tok_obj.backend_tokenizer.to_str()
    if raw_json is not None:
        return _parse_spec_with_spans(
            json.loads(raw_json), extra, encode_fn=_make_encode_fn(tok_obj), extra_pieces=extra_pieces
        )
    if hasattr(tok_obj, "mergeable_ranks") or hasattr(tok_obj, "_mergeable_ranks"):
        ranks = getattr(tok_obj, "mergeable_ranks", None) or getattr(tok_obj, "_mergeable_ranks")
        id_b = {int(v): (k if isinstance(k, bytes) else str(k).encode("utf-8")) for k, v in ranks.items()}
        p2i = {k.decode("utf-8", "ignore"): int(v) for k, v in ranks.items() if isinstance(k, bytes)}
        for s_tok, tid in (getattr(tok_obj, "_special_tokens", None) or {}).items():
            tid = int(tid)
            id_b[tid], p2i[s_tok] = s_tok.encode("utf-8"), tid
            extra.add(tid)
        vocab_size = max(id_b, default=-1) + 1
        missing_ids = {i for i in range(vocab_size) if i not in id_b}
        extra.update(missing_ids)
        chunks = [id_b.get(i, b"") for i in range(vocab_size)]
        lens = [len(b.decode("utf-8", "ignore")) if b else 0 for b in chunks]
        piece_lens = np.array(lens, dtype=np.int32)
        think_det = next((p2i[m] for m in THINK_MARKERS if m in p2i), None)
        p2i_spans = {**extra_pieces, **p2i} if extra_pieces else p2i
        tool_markers, think_pairs = detect_span_markers(
            p2i_spans, chunks=chunks, encode_fn=_make_encode_fn(tok_obj, tiktoken=True)
        )
        return chunks, piece_lens, missing_ids, extra, think_det, tool_markers, think_pairs
    if hasattr(tok_obj, "get_vocab") and callable(tok_obj.get_vocab):
        vd = tok_obj.get_vocab()
        if not isinstance(vd, dict) or not vd:
            raise ValueError("empty vocabulary from get_vocab()")
        # 慢速分词器无 JSON decoder 描述：抽样前 2000 个词片嗅探 ▁ (U+2581) 或 Ġ (U+0120) 推断空格编码方式
        sample = [str(k) for k in list(vd)[:2000]]
        spm = any("\u2581" in p for p in sample)
        bl = (not spm) and ("\u0120" in "".join(sample))
        if bl:
            dec = {"type": "ByteLevel"}
        elif spm:
            dec = {"type": "Sequence", "decoders": [{"type": "Metaspace"}, {"type": "ByteFallback"}]}
        else:
            dec = None
        lenient_spec = {
            "model": {"type": "Unigram" if spm else "BPE", "vocab": vd},
            "decoder": dec,
            "_lenient": True,
        }
        return _parse_spec_with_spans(
            lenient_spec, extra, encode_fn=_make_encode_fn(tok_obj), extra_pieces=extra_pieces
        )
    raise ValueError(f"unsupported tokenizer target: {type(tok_obj).__name__}")


def _decode_and_build(chunks, piece_lens, missing_ids, sp_ids, rare_model):
    """对单 token 原始字节做独立 UTF-8 解码，标记无法完整解码的残缺字节 token，并构建两套查表。"""
    texts = []
    bad_u8 = np.zeros(len(chunks), dtype=bool)
    for b in chunks:
        try:
            texts.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            bad_u8[len(texts)] = True
            texts.append(b.decode("utf-8", "ignore"))
    rare_tables = build_rare_tables(chunks, texts, bad_u8, sp_ids, rare_model)
    rep_tables = build_repetition_tables(chunks, texts, bad_u8, piece_lens, missing_ids, sp_ids)
    return rare_tables, rep_tables


def _attach_spans(rare_tables, rep_tables, tool_markers, think_pairs):
    """在查表对象属性上挂载自动识别的工具调用与思考起止标记，不污染查表字典键集合。"""
    tm = tuple(tool_markers)
    tp = tuple(think_pairs)
    for tables in (rare_tables, rep_tables):
        tables.tool_call_markers = tm
        tables.think_pairs = tp


def _dir_vocab_signature(abspath: str) -> Tuple[Tuple[str, int, int], ...]:
    entries = []
    with os.scandir(abspath) as it:
        for entry in it:
            if entry.name.startswith("."):
                continue
            if entry.is_file():
                st = entry.stat()
                entries.append((entry.name, st.st_mtime_ns, st.st_size))
    entries.sort()
    return tuple(entries)


def _value_size_bytes(val: Any) -> int:
    if isinstance(val, np.ndarray):
        return max(sys.getsizeof(val), int(val.nbytes))
    nbytes = getattr(val, "nbytes", None)
    if isinstance(nbytes, int):
        return sys.getsizeof(val) + nbytes
    if isinstance(val, (list, tuple)):
        return sys.getsizeof(val) + sum(map(_value_size_bytes, val))
    return sys.getsizeof(val)


def _bundle_size_bytes(bundle: Tuple[Any, Any, Any]) -> int:
    rare_tables, rep_tables, think_det = bundle
    size = sys.getsizeof(bundle) + sys.getsizeof(think_det)
    for tables in (rare_tables, rep_tables):
        size += sys.getsizeof(tables) + sum(map(_value_size_bytes, tables.values()))
        size += _value_size_bytes(getattr(tables, "tool_call_markers", ()))
        size += _value_size_bytes(getattr(tables, "think_pairs", ()))
    return size


def _evict_caches_locked(evicted: list) -> None:
    while len(_NONWEAK_OBJ_CACHE) > _NONWEAK_CACHE_MAX:
        evicted.append(_NONWEAK_OBJ_CACHE.popitem(last=False))
    caches = (_BUNDLE_CACHE, _OBJ_CACHE, _NONWEAK_OBJ_CACHE)
    total = sum(v[2] for c in caches for v in c.values())
    while total > _BUNDLE_CACHE_MAX_BYTES or sum(map(len, caches)) > _BUNDLE_CACHE_MAX:
        heads = [(next(iter(c.values()))[3], next(iter(c.values()))[2], c) for c in caches if c]
        if not heads:
            break
        _, drop_size, victim = min(heads, key=lambda x: x[0])
        evicted.append(victim.popitem(last=False))
        total -= drop_size


def _get_bundle_cache(bkey: Any) -> Optional[Tuple[Any, Any, Any]]:
    with _CACHE_LOCK:
        entry = _BUNDLE_CACHE.get(bkey)
        if entry is not None:
            entry[3] = next(_CACHE_SEQ)
            _BUNDLE_CACHE.move_to_end(bkey)
            return entry[1]
        return None


def _put_bundle_cache(bkey: Any, bundle: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
    size = _bundle_size_bytes(bundle)
    src_id = (bkey[0], bkey[1], *bkey[3:]) if bkey[0] == "dir_fallback" else ("file", bkey[0], *bkey[2:])
    evicted: list = []
    with _CACHE_LOCK:
        if size > _BUNDLE_CACHE_MAX_BYTES:
            for k in [k for k, v in _BUNDLE_CACHE.items() if v[0] == src_id]:
                evicted.append(_BUNDLE_CACHE.pop(k))
            res = bundle
        elif bkey in _BUNDLE_CACHE:
            _BUNDLE_CACHE[bkey][3] = next(_CACHE_SEQ)
            _BUNDLE_CACHE.move_to_end(bkey)
            res = _BUNDLE_CACHE[bkey][1]
        else:
            for k in [k for k, v in _BUNDLE_CACHE.items() if v[0] == src_id]:
                evicted.append(_BUNDLE_CACHE.pop(k))
            _BUNDLE_CACHE[bkey] = [src_id, bundle, size, next(_CACHE_SEQ)]
            _BUNDLE_CACHE.move_to_end(bkey)
            _evict_caches_locked(evicted)
            res = bundle
    del evicted
    return res


def _object_vocab_sig(tok_obj: Any) -> Tuple[Any, ...]:
    """生成 O(1) 轻量化词表状态签名，自动感知 add_tokens() / add_special_tokens() 引起的词表变化。"""
    if hasattr(tok_obj, "get_vocab_size") and callable(tok_obj.get_vocab_size):
        size_part: Any = int(tok_obj.get_vocab_size())
    elif hasattr(tok_obj, "backend_tokenizer") and callable(getattr(tok_obj.backend_tokenizer, "get_vocab_size", None)):
        size_part = int(tok_obj.backend_tokenizer.get_vocab_size())
    elif hasattr(tok_obj, "mergeable_ranks") or hasattr(tok_obj, "_mergeable_ranks"):
        ranks = getattr(tok_obj, "mergeable_ranks", None) or getattr(tok_obj, "_mergeable_ranks")
        size_part = len(ranks)
    elif hasattr(tok_obj, "__len__"):
        size_part = len(tok_obj)
    elif hasattr(tok_obj, "get_vocab") and callable(tok_obj.get_vocab):
        size_part = len(tok_obj.get_vocab())
    else:
        size_part = None

    special = tuple(int(x) for x in (getattr(tok_obj, "all_special_ids", None) or ()))
    tik_sp = getattr(tok_obj, "_special_tokens", None)
    tik_part = tuple(sorted((str(k), int(v)) for k, v in tik_sp.items())) if isinstance(tik_sp, dict) else ()
    added_dec = getattr(tok_obj, "get_added_tokens_decoder", None)
    if callable(added_dec):
        added_len: Any = len(added_dec())
    elif hasattr(tok_obj, "added_tokens_encoder"):
        added_len = len(tok_obj.added_tokens_encoder)
    else:
        added_len = None
    return size_part, special, tik_part, added_len


def _load_object_bundle(target: Any, rare_model: Any):
    sig = (rare_model["mkey"], _object_vocab_sig(target))
    okey = (id(target), rare_model["mkey"])
    cached = None
    with _CACHE_LOCK:
        for cache, is_weak in ((_OBJ_CACHE, True), (_NONWEAK_OBJ_CACHE, False)):
            entry = cache.get(okey)
            if entry is not None and (entry[0]() if is_weak else entry[0]) is target:
                entry[3] = next(_CACHE_SEQ)
                cache.move_to_end(okey)
                cached = entry[1]
                break

    if cached is None or cached[0] != sig:
        chunks, piece_lens, missing_ids, sp_ids, think_det, tool_markers, think_pairs = _parse_object_with_spans(target)
        rare_tables, rep_tables = _decode_and_build(chunks, piece_lens, missing_ids, sp_ids, rare_model)
        _attach_spans(rare_tables, rep_tables, tool_markers, think_pairs)
        cached = (sig, rare_tables, rep_tables, think_det)
        size = _bundle_size_bytes((rare_tables, rep_tables, think_det))
        evicted: list = []
        if size > _BUNDLE_CACHE_MAX_BYTES:
            with _CACHE_LOCK:
                for cache, is_weak in ((_OBJ_CACHE, True), (_NONWEAK_OBJ_CACHE, False)):
                    old = cache.get(okey)
                    if old is not None and ((old[0]() in (target, None)) if is_weak else (old[0] is target)):
                        evicted.append(cache.pop(okey))
        else:

            def _on_gc(_ref: Any, _k: Any = okey) -> None:
                dropped = None
                with _CACHE_LOCK:
                    if _k in _OBJ_CACHE and _OBJ_CACHE[_k][0] is _ref:
                        dropped = _OBJ_CACHE.pop(_k)
                del dropped

            try:
                owner: Any = weakref.ref(target, _on_gc)
                dest, is_weak = _OBJ_CACHE, True
            except TypeError:
                owner, dest, is_weak = target, _NONWEAK_OBJ_CACHE, False
            with _CACHE_LOCK:
                cur = dest.get(okey)
                if cur is not None and (cur[0]() if is_weak else cur[0]) is target and cur[1][0] == sig:
                    cur[3] = next(_CACHE_SEQ)
                    dest.move_to_end(okey)
                    cached = cur[1]
                else:
                    if cur is not None:
                        evicted.append(dest.pop(okey))
                    dest[okey] = [owner, cached, size, next(_CACHE_SEQ)]
                    dest.move_to_end(okey)
                    _evict_caches_locked(evicted)
        del evicted

    return cached[1], cached[2], rare_model, cached[3]


def load_auto_tokenizer_offline(path: str, loader: Any = None) -> Any:
    """Load a built-in tokenizer strictly offline with trust_remote_code disabled."""
    if loader is None:
        from transformers import AutoTokenizer

        loader = AutoTokenizer.from_pretrained
    try:
        return loader(  # nosec B615: local offline load with trust_remote_code=False
            path,
            trust_remote_code=False,
            local_files_only=True,
        )
    except ValueError as exc:
        if "trust_remote_code" in str(exc):
            raise ValueError(
                f"{path}: custom tokenizer code execution is disabled (trust_remote_code=False); "
                "pass an initialized in-memory tokenizer instance (e.g., llm.get_tokenizer()) instead."
            ) from exc
        raise


def load_vocab_bundle(target):
    """Parse and cache rare-character and repetition lookup tables for a tokenizer target."""
    rare_model = load_rare_model()
    if isinstance(target, os.PathLike):
        target = os.fspath(target)
    if not isinstance(target, str):
        return _load_object_bundle(target, rare_model)

    expanded = os.path.expanduser(target)
    extra, cfg_think, cfg_pieces = set(), None, {}
    if os.path.isdir(expanded):
        abspath = check_read_dir(expanded)
        # 补充读取 tokenizer_config.json 中声明的特殊 token、思考与工具调用标记（部分模型未写入 tokenizer.json）
        cfg_candidate = os.path.join(abspath, "tokenizer_config.json")
        if os.path.isfile(cfg_candidate):
            cfg_path = check_read_file(cfg_candidate)
            with open(cfg_path, encoding="utf-8") as f:
                for tid_s, meta in (json.load(f).get("added_tokens_decoder") or {}).items():
                    if isinstance(meta, dict):
                        tid_i = int(tid_s)
                        if meta.get("special", False):
                            extra.add(tid_i)
                        content = meta.get("content")
                        if isinstance(content, str):
                            if content in SPAN_RELEVANT_PIECES:
                                cfg_pieces[content] = tid_i
                            if cfg_think is None and content in THINK_MARKERS:
                                cfg_think = tid_i
        json_candidate = os.path.join(abspath, "tokenizer.json")
        json_path = check_read_file(json_candidate) if os.path.isfile(json_candidate) else None
    else:
        json_path = check_read_file(expanded)

    cfg_span_key = tuple(sorted(cfg_pieces.items()))
    extra_key = tuple(sorted(extra))
    tail_key = (extra_key, cfg_think, cfg_span_key, rare_model["mkey"])
    if json_path is None:
        bkey = ("dir_fallback", abspath, _dir_vocab_signature(abspath), *tail_key)
    else:
        bkey = (json_path, os.stat(json_path).st_mtime_ns, *tail_key)
    bundle = _get_bundle_cache(bkey)
    if bundle is None:
        if json_path is None:
            # 目录不含 tokenizer.json 时，仅限本地离线且禁用 trust_remote_code 加载内置慢速分词器提取词表
            tok_obj = load_auto_tokenizer_offline(abspath)
            chunks, piece_lens, missing_ids, sp_ids, think_det, tool_markers, think_pairs = _parse_object_with_spans(
                tok_obj, extra_pieces=cfg_pieces
            )
            sp_ids |= extra
        else:
            with open(json_path, encoding="utf-8") as f:
                chunks, piece_lens, missing_ids, sp_ids, think_det, tool_markers, think_pairs = _parse_spec_with_spans(
                    json.load(f), extra, extra_pieces=cfg_pieces
                )
        rare_tables, rep_tables = _decode_and_build(chunks, piece_lens, missing_ids, sp_ids, rare_model)
        _attach_spans(rare_tables, rep_tables, tool_markers, think_pairs)
        bundle = _put_bundle_cache(bkey, (rare_tables, rep_tables, cfg_think if think_det is None else think_det))
    rare_tables, rep_tables, think_det = bundle
    return rare_tables, rep_tables, rare_model, think_det


def is_yaml_path(value: Any) -> bool:
    """Return True when value looks like a YAML configuration file path."""
    if isinstance(value, (str, os.PathLike)):
        return os.fspath(value).lower().endswith((".yaml", ".yml"))
    return False


def looks_like_tokenizer_path(value: Any) -> bool:
    """Return True if value is a PathLike, existing path, or path-shaped string rather than a bare model name."""
    if isinstance(value, os.PathLike):
        return True
    if not isinstance(value, str):
        return False
    if os.path.exists(os.path.expanduser(value)):
        return True
    return os.sep in value or "/" in value or value.startswith((".", "~")) or value.lower().endswith(".json")


def extract_tokenizer_target(model_config: Any) -> Tuple[Optional[Any], bool]:
    """Extract an explicit tokenizer target (path or object) from model_config if present."""
    if model_config is None:
        return None, False
    if isinstance(model_config, dict):
        for key in _TOKENIZER_DICT_KEYS:
            val = model_config.get(key)
            if val is not None:
                return val, True
        return None, False
    if isinstance(model_config, (str, os.PathLike)):
        if looks_like_tokenizer_path(model_config):
            return model_config, True
        return None, False
    return model_config, True


# ===================== TokenILLDetector 薄封装（原 token_detector.py） =====================




from typing import List, Sequence

import numpy as np

from .detector import MAX_HITS, DetectionResult

# 命中规则名（与上游拦截规则一致）
RULE_BAD_UTF8 = "bad_utf8"
RULE_GB = "gb>3.85"
# GBDT 异常判定阈值（上游 _detect_segments 同值）
GB_THRESH = 3.85


class TokenILLDetector:
    """纯 Token 序列异常检测器（绑定 tokenizer 目标，进程内单例使用）。"""

    def __init__(self, tokenizer_target) -> None:
        rare_tables, rep_tables, rare_model, think_end = load_vocab_bundle(tokenizer_target)
        self.vocab_size = len(rare_tables["rcls"])
        self.rare_det = RareCharDetector(rare_tables, rare_model, think_end=think_end)
        self.rep_det = RepetitionDetector(rep_tables, think_end=think_end)

    def detector(self, tokens: Sequence[int]) -> DetectionResult:
        """单条采样 token 序列检测：fired_at 仲裁产出 ill_type=2/3，附带全部异常位置。"""
        tok = self.rare_det._check_tokens(tokens)
        n = len(tok)
        if n == 0:
            return DetectionResult()

        # 与上游 detect() 同一 tool-call/think 分段
        tool_spans: List = []
        segs = (
            split_non_tool_segments(
                tok, self.rare_det.tool_call_markers, self.rare_det.think_pairs,
                tool_spans=tool_spans,
            )
            if self.rare_det.tool_call_markers
            else [(0, n)]
        )
        if not segs:
            return DetectionResult()

        # ---- 乱码（ill_type=2，生僻字并入，token 模式合并类型）：特征一次计算，
        # 产出 fired_at + 全部命中位置 ----
        is_full = len(segs) == 1 and segs[0] == (0, n)
        feat = self.rare_det._segment_features(tok, segs)
        if is_full:
            abs_pos = np.arange(n, dtype=np.int64)
        else:
            abs_pos = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in segs])

        rc_at, rc_reason = self._rare_fired_at(feat, abs_pos, segs, n)
        # ---- 重复/兜圈（ill_type=3）----
        rep_at, rep_reason = self.rep_det._detect_segments(tok, segs, tool_spans=tool_spans)

        # fired_at 仲裁：更早者胜，同位置并列优先 ill_type=2
        if rc_at >= 0 and (rep_at < 0 or rc_at <= rep_at):
            return self._rare_result(tok, feat, abs_pos, rc_at, rc_reason)
        if rep_at >= 0:
            return DetectionResult(
                is_ill=True,
                ill_type=3,
                fired_at=int(rep_at),
                windows=[{"start": 0, "end": int(rep_at), "kind": "repet"}],
                reason=rep_reason,
            )
        return DetectionResult()

    @staticmethod
    def _rare_fired_at(feat: dict, abs_pos: np.ndarray, segs, n: int):
        """复刻上游 RareCharDetector._detect_segments 拦截规则（bad_utf8 / 门控 GBDT），
        返回 (fired_at, reason)；正常时 (-1, "")。"""
        is_full = len(segs) == 1 and segs[0] == (0, n)
        if is_full:
            seg_end_1b = None
        else:
            seg_end_1b = np.concatenate([np.full(e - s, e, dtype=np.int64) for s, e in segs])
        checks = [
            (feat["bad_utf8"], RULE_BAD_UTF8, 0),
            ((feat["gb"] > GB_THRESH) & feat["letter"], RULE_GB, 1),
        ]
        best, best_at = (-1, ""), None
        for mask, name, lookahead in checks:
            h = np.flatnonzero(mask)
            if len(h):
                idx = int(h[0])
                if is_full:
                    fired_at = min(idx + 1 + lookahead, n)
                else:
                    fired_at = min(int(abs_pos[idx]) + 1 + lookahead, int(seg_end_1b[idx]))
                if best_at is None or fired_at < best_at:
                    best_at = fired_at
                    best = fired_at, name
        return best

    @staticmethod
    def _rare_result(
        tok: np.ndarray, feat: dict, abs_pos: np.ndarray, fired_at: int, reason: str
    ) -> DetectionResult:
        """ill_type=2 结果：全部命中位置（bad_utf8 或 门控 GBDT 命中）映射回绝对下标。"""
        mask = feat["bad_utf8"] | ((feat["gb"] > GB_THRESH) & feat["letter"])
        hits: List[dict] = []
        for i in np.flatnonzero(mask)[:MAX_HITS]:
            idx = int(abs_pos[i])
            is_bad = bool(feat["bad_utf8"][i])
            hits.append({
                "idx": idx,
                "token_id": int(tok[idx]),
                "rule": RULE_BAD_UTF8 if is_bad else RULE_GB,
            })
        return DetectionResult(
            is_ill=True,
            ill_type=2,
            fired_at=int(fired_at),
            hits=hits,
            reason=reason,
        )
