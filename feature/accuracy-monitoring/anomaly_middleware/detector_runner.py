"""检测运行器（design §4.4 / §6.2）。

多进程并行检测，按算法模式分发（algo="logprob" | "token"）：
- ProcessPoolExecutor + 共享内存零拷贝数据传递；
  logprob：共享内存 (n, T, K) logprobs/token_ids 矩阵；
  token：共享内存 (n, T) 采样 token 序列（无 logprobs）。
- 模块级 _worker_init（每进程构造检测器：logprob=ILLDetector+tk2cat；
  token=TokenILLDetector+词表 bundle）。
- 模块级 _detect_sync（从共享内存零拷贝读取 → 逐候选检测 → 返回结果）。
- 检测任务：fire-and-forget asyncio.create_task，异常全捕获计 error，不影响客户端。
- 进程池崩溃：BrokenProcessPool → 重建 + 计 error + log。
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import shared_memory
from typing import Any, List, Optional, Sequence, Set, Tuple

import numpy as np

from .detector import DetectionResult
from .logging import get_logger
from .metrics import ILL_NORMAL, Metrics

logger = get_logger()

# 模块级 worker 状态（每进程独立）
_worker_state = {}


def _worker_init(
    config_path: Optional[str],
    tk2cat,
    vocab_size: Optional[int],
    topk_n: Optional[int],
    algo: str,
    tokenizer_target: Optional[str],
):
    """每进程初始化：按算法模式构造检测器。"""
    _worker_state["algo"] = algo
    if algo == "token":
        from .token_detector import TokenILLDetector

        _worker_state["detector"] = TokenILLDetector(tokenizer_target)
        return
    from .detector import ILLDetector

    det = ILLDetector(config_path)
    if tk2cat is not None:
        det.set_vocabulary(tk2cat, vocab_size)
    _worker_state["detector"] = det
    _worker_state["topk_n"] = topk_n


def _detect_sync(metadata: dict):
    """worker 检测入口：从共享内存零拷贝读取 → 逐候选检测 → 返回结果。

    返回 list[DetectionResult]（含 localization 命中详情，可 pickle）。
    token 模式单候选异常（如 token id 越界）捕获记日志、该候选按正常返回。
    """
    shm = shared_memory.SharedMemory(name=metadata["shm_name"])
    try:
        det = _worker_state["detector"]
        results: List[DetectionResult] = []
        if metadata.get("algo") == "token":
            seqs = np.ndarray(
                metadata["shapes"]["token_ids"], buffer=shm.buf,
                offset=metadata["offsets"]["token_ids"], dtype=np.int32,
            )
            for i in range(metadata["num_choices"]):
                n = metadata["choice_lengths"][i]
                try:
                    results.append(det.detector(seqs[i][:n]))
                except Exception as exc:
                    logger.error(
                        "token 检测单候选失败 choice=%d: %s", i, exc,
                    )
                    results.append(DetectionResult())
            return results
        off = metadata["offsets"]
        shapes = metadata["shapes"]
        logprobs = np.ndarray(
            shapes["logprobs"], buffer=shm.buf,
            offset=off["logprobs"], dtype=np.float32,
        )
        token_ids = np.ndarray(
            shapes["token_ids"], buffer=shm.buf,
            offset=off["token_ids"], dtype=np.int32,
        )
        topk_n = _worker_state["topk_n"]
        for i in range(metadata["num_choices"]):
            n = metadata["choice_lengths"][i]
            res = det.detector(logprobs[i][:n], token_ids[i][:n], topk_n=topk_n)
            results.append(res)
        return results
    finally:
        shm.close()


def _build_shared_memory(
    logprobs_list: List[np.ndarray],
    token_ids_list: List[np.ndarray],
):
    """logprob：将 per-choice (T, K) 矩阵写入 SharedMemory，返回 (metadata, shm)。"""
    num_choices = len(logprobs_list)
    if num_choices == 0:
        raise ValueError("no choices to detect")

    choice_lengths = [len(lp) for lp in logprobs_list]
    max_tokens = max(choice_lengths) if choice_lengths else 0
    if max_tokens == 0:
        raise ValueError("no tokens to detect")

    topk_n = logprobs_list[0].shape[1] if logprobs_list[0].ndim > 1 else 1

    # 变长候选 padding 到 max_tokens
    logprobs_padded = np.full(
        (num_choices, max_tokens, topk_n), -100.0, dtype=np.float32,
    )
    token_ids_padded = np.zeros(
        (num_choices, max_tokens, topk_n), dtype=np.int32,
    )
    for i, (lp, tid) in enumerate(zip(logprobs_list, token_ids_list)):
        n = choice_lengths[i]
        if n > 0 and lp.ndim > 1:
            cols = min(lp.shape[1], topk_n)
            logprobs_padded[i, :n, :cols] = lp[:, :cols]
            token_ids_padded[i, :n, :cols] = tid[:, :cols]

    # 分配 SharedMemory（对齐 token_ids 起始地址）
    lp_bytes = logprobs_padded.nbytes
    alignment = 16
    lp_aligned = (lp_bytes + alignment - 1) // alignment * alignment
    total_bytes = lp_aligned + token_ids_padded.nbytes

    shm = shared_memory.SharedMemory(create=True, size=total_bytes)

    # 写入数组
    np.ndarray(
        logprobs_padded.shape, buffer=shm.buf, dtype=np.float32,
    )[:] = logprobs_padded
    np.ndarray(
        token_ids_padded.shape, buffer=shm.buf, offset=lp_aligned, dtype=np.int32,
    )[:] = token_ids_padded

    metadata = {
        "shm_name": shm.name,
        "algo": "logprob",
        "num_choices": num_choices,
        "topk_n": topk_n,
        "choice_lengths": choice_lengths,
        "shapes": {
            "logprobs": logprobs_padded.shape,
            "token_ids": token_ids_padded.shape,
        },
        "offsets": {
            "logprobs": 0,
            "token_ids": lp_aligned,
        },
    }
    return metadata, shm


def _build_shared_memory_token(token_ids_list: List[Sequence[int]]):
    """token：将 per-choice (T,) 采样序列写入 SharedMemory，返回 (metadata, shm)。"""
    num_choices = len(token_ids_list)
    if num_choices == 0:
        raise ValueError("no choices to detect")

    choice_lengths = [len(t) for t in token_ids_list]
    max_tokens = max(choice_lengths) if choice_lengths else 0
    if max_tokens == 0:
        raise ValueError("no tokens to detect")

    seqs = np.zeros((num_choices, max_tokens), dtype=np.int32)
    for i, tid in enumerate(token_ids_list):
        n = choice_lengths[i]
        if n:
            seqs[i, :n] = np.asarray(list(tid[:n]), dtype=np.int32)

    shm = shared_memory.SharedMemory(create=True, size=seqs.nbytes)
    np.ndarray(seqs.shape, buffer=shm.buf, dtype=np.int32)[:] = seqs

    metadata = {
        "shm_name": shm.name,
        "algo": "token",
        "num_choices": num_choices,
        "choice_lengths": choice_lengths,
        "shapes": {"token_ids": seqs.shape},
        "offsets": {"token_ids": 0},
    }
    return metadata, shm


class DetectorRunner:
    def __init__(
        self,
        config_path: Optional[str],
        max_workers: int = 4,
        topk_n: Optional[int] = None,
        tk2cat=None,
        vocab_size: Optional[int] = None,
        algo: str = "logprob",
        tokenizer_target: Optional[str] = None,
    ) -> None:
        self._config_path = config_path
        self._topk_n = topk_n
        self._tk2cat = tk2cat
        self._vocab_size = vocab_size
        self._algo = algo
        self._tokenizer_target = tokenizer_target
        self._max_workers = max(1, max_workers)
        self._executor = ProcessPoolExecutor(
            max_workers=self._max_workers,
            initializer=_worker_init,
            initargs=(
                config_path, tk2cat, vocab_size, topk_n,
                algo, tokenizer_target,
            ),
        )

    async def run_async(
        self,
        logprobs_list: List[np.ndarray],
        token_ids_list: List[np.ndarray],
    ):
        if self._algo == "token":
            metadata, shm = _build_shared_memory_token(token_ids_list)
        else:
            metadata, shm = _build_shared_memory(logprobs_list, token_ids_list)
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._executor, _detect_sync, metadata,
            )
        except BrokenProcessPool:
            self._rebuild_pool()
            raise
        finally:
            shm.close()
            shm.unlink()

    def _rebuild_pool(self) -> None:
        """进程池崩溃后重建。"""
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self._executor = ProcessPoolExecutor(
            max_workers=self._max_workers,
            initializer=_worker_init,
            initargs=(
                self._config_path, self._tk2cat,
                self._vocab_size, self._topk_n,
                self._algo, self._tokenizer_target,
            ),
        )
        logger.warning("检测进程池已重建")

    def shutdown(self) -> None:
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def normalize_result(res: Any) -> Tuple[bool, int, list, list]:
    """归一化检测结果为 (is_ill, ill_type, hits, windows)。

    兼容三种形态：
    - DetectionResult（新，worker 返回）；
    - dict（含 is_ill/ill_type/hits/windows）；
    - [is_ill, ill_type] 列表（旧格式 / 测试 / e2e 注入 override）。
    """
    if hasattr(res, "is_ill") and hasattr(res, "ill_type"):
        return (
            bool(res.is_ill), int(res.ill_type),
            list(getattr(res, "hits", []) or []),
            list(getattr(res, "windows", []) or []),
        )
    if isinstance(res, dict):
        return (
            bool(res.get("is_ill")), int(res.get("ill_type") or 0),
            list(res.get("hits") or []), list(res.get("windows") or []),
        )
    if res and len(res) >= 2:
        return bool(res[0]), int(res[1]), [], []
    return False, 0, [], []


def schedule_detection(
    runner: DetectorRunner,
    logprobs_list: List[np.ndarray],
    token_ids_list: List[np.ndarray],
    *,
    request_id: str,
    model: str,
    metrics: Metrics,
    pending_tasks: Set,
    anomaly_store: Any = None,
    prompt: Any = None,
    texts: Optional[Sequence] = None,
    text_tokenids: Optional[Sequence[Sequence[int]]] = None,
    reasoning_contents: Optional[Sequence[Optional[str]]] = None,
    resolver: Any = None,
    mode: str = "logprob",
    prompt_tokenids: Optional[Sequence[int]] = None,
) -> asyncio.Task:
    """fire-and-forget 检测任务。异常全捕获计 error，不影响客户端。

    mode="logprob"：logprobs_list/token_ids_list 为 (T, K) 检测矩阵；
    mode="token"：token_ids_list 为 per-choice 采样序列（logprobs_list 传空）。
    若传入 anomaly_store，则对每个异常候选保存现场（编号 + pickle 落盘）
    并经 metrics 暴露最新异常编号/时间戳。落盘的 ``locations``（token 级
    hits/windows，两算法同构）供 webui 历史导入直接对齐高亮（无需重算）；
    文本对齐（token→字符）由 webui 侧按需完成。
    """

    async def _run() -> None:
        results = None
        with metrics.detection_duration.time():
            try:
                results = await runner.run_async(logprobs_list, token_ids_list)
                metrics.record_detection(results, model)
            except BrokenProcessPool:
                runner._rebuild_pool()
                logger.error(
                    "检测进程池崩溃, 已重建, request_id=%s 该请求检测失败",
                    request_id,
                )
                metrics.record_error()
            except Exception as exc:
                logger.error(
                    "检测失败 request_id=%s model=%s: %s",
                    request_id, model, exc,
                )
                metrics.record_error()
        # 异常信息保存（不计入检测耗时；保存失败不影响客户端/检测/后续请求）
        if results is not None and anomaly_store is not None:
            loop = asyncio.get_running_loop()
            ts = time.time()
            ptids = list(prompt_tokenids) if prompt_tokenids else []
            for idx in range(len(results)):
                try:
                    res = results[idx]
                    if res is None or (isinstance(res, (list, tuple)) and len(res) < 2):
                        continue
                    is_ill, ill_type, hits, windows = normalize_result(res)
                    if not (is_ill and ill_type != ILL_NORMAL):
                        continue  # 仅异常候选
                    lp = logprobs_list[idx] if idx < len(logprobs_list) else None
                    tid = token_ids_list[idx] if idx < len(token_ids_list) else None
                    text = texts[idx] if texts and idx < len(texts) else None
                    tokids = (
                        text_tokenids[idx]
                        if text_tokenids and idx < len(text_tokenids) else None
                    )
                    reasoning = (
                        reasoning_contents[idx]
                        if reasoning_contents and idx < len(reasoning_contents) else None
                    )
                    # 异常位置落盘（token 级事实 + 命中点字符区间，全捕获；
                    # 对齐为 O(命中数) CPU 操作 → 线程 offload）：webui 历史导入
                    # 据此直接渲染高亮，无需 tokenizer、无需重算。
                    locations = None
                    try:
                        from .localization import build_locations

                        locations = await loop.run_in_executor(
                            None,
                            lambda: build_locations(
                                ill_type=ill_type,
                                hits=hits,
                                windows=windows,
                                tokenids=tokids,
                                text=text,
                                reasoning_content=reasoning,
                                resolver=resolver,
                                seq_len=len(tid) if tid is not None else 0,
                            ),
                        )
                    except Exception as exc:
                        logger.warning(
                            "locations 构建失败 request_id=%s 异常候选 %d: %s",
                            request_id, idx, exc,
                        )
                    record = {
                        "time": ts,
                        "prompt": prompt,
                        "ill_type": ill_type,
                        "topk_logprobs": lp.tolist() if lp is not None else [],
                        "tokens_ids": tid.tolist() if tid is not None else [],
                        "text": text,
                        "text_tokenid": tokids if tokids is not None else [],
                        "reasoning_content": reasoning,
                        "model_name": model,
                        "locations": locations or {
                            "hits": hits, "windows": windows,
                            "spans": {"text": [], "reasoning": []}, "align": {},
                        },
                        "algo": mode,
                        "prompt_tokenids": ptids,
                    }
                    aid = await anomaly_store.save(record)
                    metrics.record_anomaly(aid, ts, model)
                except Exception as exc:
                    logger.error(
                        "异常信息保存失败 request_id=%s 候选 %d: %s",
                        request_id, idx, exc,
                    )

    task = asyncio.create_task(_run())
    pending_tasks.add(task)

    def _done(t: asyncio.Task) -> None:
        pending_tasks.discard(t)
        try:
            t.exception()
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    task.add_done_callback(_done)
    return task
