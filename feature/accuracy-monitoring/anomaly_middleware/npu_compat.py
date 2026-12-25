"""NPU rejection_sampler 性能补丁状态只读检查（中间件启动钩子用）。

与 tools/patch_npu_rejection_sampler.py（自包含补丁脚本）配套：该脚本在
vllm serve 拉起**前**对 site-packages 中的 rejection_sampler.py 做磁盘补丁
（首跑生效的唯一通道——worker 子进程在中间件 __init__ 之前已 import 该模块），
本模块只做只读状态判定 + 日志输出，不做任何修改。

模块级零副作用：不 import torch_npu / vllm，一切探测仅在显式调用时进行
（遵循 capture.py 纪律）。钩子调用方需 try/except 包裹（fail-safe，
失败不影响检测功能）。
"""
from __future__ import annotations

import importlib.util
import os
import re

# 与 tools/patch_npu_rejection_sampler.py 保持一致的判定正则
STMT_RE = re.compile(
    r"^[ \t]*accepted_tokens\s*\[\s*accepted_tokens\s*==\s*"
    r"PLACEHOLDER_TOKEN_ID\s*\]\s*=\s*0[ \t]*$",
    re.M,
)
PATCHED_RE = re.compile(
    r"^[ \t]*accepted_tokens\s*=\s*accepted_tokens\s*\.\s*masked_fill_?\s*\("
    r"\s*accepted_tokens\s*==\s*PLACEHOLDER_TOKEN_ID",
    re.M,
)
TARGET_REL = ("v1", "sample", "rejection_sampler.py")


def probe_is_npu() -> bool:
    """torch_npu 可导入且可用 → NPU（lazy import，GPU 环境无 torch_npu → False）。"""
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        return bool(torch_npu.npu.is_available())
    except Exception:
        return False


def _find_pkg_root() -> str | None:
    try:
        spec = importlib.util.find_spec("vllm")
    except Exception:
        return None
    if spec is None or not spec.origin:
        return None
    return os.path.dirname(os.path.abspath(spec.origin))


def locate_target_file() -> str | None:
    root = _find_pkg_root()
    if root is None:
        return None
    path = os.path.join(root, *TARGET_REL)
    return path if os.path.isfile(path) else None


def classify(src: str) -> str:
    """内容判定：patched / unpatched / unknown（missing 由调用方判文件存在）。"""
    if PATCHED_RE.search(src):
        return "patched"
    if STMT_RE.search(src):
        return "unpatched"
    return "unknown"


def check_patch_status() -> dict:
    """只读状态：{device, file, state}。file=None 表示未定位到目标文件。"""
    device = "npu" if probe_is_npu() else "other"
    path = locate_target_file()
    if path is None:
        return {"device": device, "file": None, "state": "missing"}
    try:
        with open(path, encoding="utf-8") as f:
            state = classify(f.read())
    except OSError:
        state = "unknown"
    return {"device": device, "file": path, "state": state}


def log_patch_status(logger) -> None:
    """把补丁状态写入 vllm 推理日志（一行）。

    - 非 NPU / 文件缺失 → debug（不打扰）
    - 已补丁 → info（"替换成功"的运行时证据，重启后本行即为生效标志）
    - 未补丁 → warning（本次运行仍走旧语句，提示拉起前执行补丁脚本）
    - 形态未识别 → warning（供人工排查）
    """
    if not probe_is_npu():
        logger.debug("NPU compat: 非 NPU 环境, 跳过 rejection_sampler 补丁状态检查")
        return
    status = check_patch_status()
    if status["file"] is None:
        logger.debug("NPU compat: 未定位到 rejection_sampler.py, 跳过补丁状态检查")
        return
    state = status["state"]
    if state == "patched":
        logger.info(
            "NPU compat: rejection_sampler 已应用 masked_fill 性能补丁 (%s), 本次运行生效",
            status["file"],
        )
    elif state == "unpatched":
        logger.warning(
            "NPU compat: rejection_sampler 含旧 setitem 语句 (%s) — "
            "本次运行 worker 已加载旧代码, 补丁重启后才生效; "
            "请在下次拉起 vllm serve 前执行 tools/patch_npu_rejection_sampler.py",
            status["file"],
        )
    else:
        logger.warning(
            "NPU compat: rejection_sampler 语句形态未识别, 请人工检查 (%s)",
            status["file"],
        )
