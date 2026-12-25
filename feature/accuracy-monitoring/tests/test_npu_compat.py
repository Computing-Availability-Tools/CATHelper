"""NPU 补丁状态只读检查单元测试（anomaly_middleware/npu_compat.py）。

覆盖：内容判定分类、路径定位、check_patch_status 各状态、log_patch_status
日志分支，以及 middleware __init__ 第 ⑧ 步钩子的接线与 fail-safe。
"""
from __future__ import annotations

import os

import pytest

from anomaly_middleware import npu_compat
from anomaly_middleware.npu_compat import classify, check_patch_status, log_patch_status

SAMPLE = (
    "class RejectionSampler:\n"
    "    def _get_logprobs_tensors(self):\n"
    "        accepted_tokens = sampled_token_ids.clone().flatten()\n"
    "        # we replace rejected token ids with 0 to avoid gather_logprobs error\n"
    "        accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0\n"
)
SAMPLE_PATCHED = SAMPLE.replace(
    "accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0",
    "accepted_tokens = accepted_tokens.masked_fill("
    "accepted_tokens == PLACEHOLDER_TOKEN_ID, 0)",
)


class FakeLogger:
    def __init__(self):
        self.records = []

    def debug(self, msg, *args):
        self.records.append(("debug", msg % args if args else msg))

    def info(self, msg, *args):
        self.records.append(("info", msg % args if args else msg))

    def warning(self, msg, *args):
        self.records.append(("warning", msg % args if args else msg))


def _write_target(tmp_path, content):
    pkg = tmp_path / "vllm"
    (pkg / "v1" / "sample").mkdir(parents=True, exist_ok=True)
    f = pkg / "v1" / "sample" / "rejection_sampler.py"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def fake_env(monkeypatch):
    """NPU + 定位到 tmp_path 的 fake vllm 包根。"""
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: True)
    monkeypatch.setattr(npu_compat, "_find_pkg_root", lambda: None)
    return monkeypatch


# --------------------------- 内容判定 --------------------------- #

def test_classify_unpatched():
    assert classify(SAMPLE) == "unpatched"


def test_classify_patched():
    assert classify(SAMPLE_PATCHED) == "patched"


def test_classify_unknown():
    assert classify("def _get_logprobs_tensors(self):\n    return None\n") == "unknown"


def test_classify_ignores_unrelated_masked_fill():
    src = SAMPLE + "        logits.masked_fill_(token_mask, float('-inf'))\n"
    assert classify(src) == "unpatched"


# --------------------------- 状态判定 --------------------------- #

def test_check_status_unpatched(tmp_path, fake_env):
    f = _write_target(tmp_path, SAMPLE)
    fake_env.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    status = check_patch_status()
    assert status == {"device": "npu", "file": str(f), "state": "unpatched"}


def test_check_status_patched(tmp_path, fake_env):
    f = _write_target(tmp_path, SAMPLE_PATCHED)
    fake_env.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    status = check_patch_status()
    assert status["state"] == "patched"


def test_check_status_missing_file(tmp_path, fake_env):
    fake_env.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    status = check_patch_status()
    assert status == {"device": "npu", "file": None, "state": "missing"}


def test_check_status_other_device(tmp_path, monkeypatch):
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: False)
    monkeypatch.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path))
    status = check_patch_status()
    assert status["device"] == "other"


def test_check_status_unreadable_file(tmp_path, fake_env):
    f = _write_target(tmp_path, SAMPLE)
    fake_env.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    real_open = open

    def broken_open(path, *a, **kw):
        if str(path) == str(f):
            raise OSError("permission denied")
        return real_open(path, *a, **kw)

    fake_env.setattr("builtins.open", broken_open)
    assert check_patch_status()["state"] == "unknown"


# --------------------------- 日志分支 --------------------------- #

def test_log_status_non_npu_debug_only(monkeypatch):
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: False)
    lg = FakeLogger()
    log_patch_status(lg)
    assert len(lg.records) == 1 and lg.records[0][0] == "debug"


def test_log_status_patched_info(tmp_path, monkeypatch):
    _write_target(tmp_path, SAMPLE_PATCHED)
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: True)
    monkeypatch.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    lg = FakeLogger()
    log_patch_status(lg)
    assert len(lg.records) == 1
    level, msg = lg.records[0]
    assert level == "info" and "已应用 masked_fill 性能补丁" in msg


def test_log_status_unpatched_warning(tmp_path, monkeypatch):
    _write_target(tmp_path, SAMPLE)
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: True)
    monkeypatch.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    lg = FakeLogger()
    log_patch_status(lg)
    level, msg = lg.records[0]
    assert level == "warning" and "patch_npu_rejection_sampler.py" in msg


def test_log_status_unknown_warning(tmp_path, monkeypatch):
    _write_target(tmp_path, "def _get_logprobs_tensors(self):\n    return None\n")
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: True)
    monkeypatch.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path / "vllm"))
    lg = FakeLogger()
    log_patch_status(lg)
    level, msg = lg.records[0]
    assert level == "warning" and "未识别" in msg


def test_log_status_missing_file_debug(tmp_path, monkeypatch):
    monkeypatch.setattr(npu_compat, "probe_is_npu", lambda: True)
    monkeypatch.setattr(npu_compat, "_find_pkg_root", lambda: str(tmp_path))
    lg = FakeLogger()
    log_patch_status(lg)
    assert lg.records[0][0] == "debug"


# --------------------------- 中间件钩子接线 --------------------------- #

def _make_middleware(monkeypatch, hook_spy):
    """enabled=True + logprob 模式构造 AnomalyMiddleware，捕获第 ⑧ 步调用。"""
    from anomaly_middleware.middleware import AnomalyMiddleware

    # middleware 第 ⑧ 步在函数内延迟 `from .npu_compat import log_patch_status`，
    # spy 必须打到 npu_compat 模块属性
    monkeypatch.setattr(npu_compat, "log_patch_status", hook_spy)
    monkeypatch.setenv("VLLM_ANOMALY_ENABLED", "1")
    monkeypatch.setenv("VLLM_ANOMALY_ALGORITHM", "logprob")
    monkeypatch.setenv("VLLM_ANOMALY_TOP_LOGPROBS", "20")  # 仅采集宽度
    monkeypatch.setenv(
        "VLLM_ANOMALY_TOKENIZER_MODEL", "/home/gyl/models/Qwen3-0.6B"
    )

    class _FakeApp:
        async def __call__(self, scope, receive, send):
            pass

    return AnomalyMiddleware(_FakeApp())


@pytest.mark.skipif(
    not os.path.isdir("/home/gyl/models/Qwen3-0.6B"),
    reason="本机无 Qwen3-0.6B tokenizer",
)
def test_middleware_hook_called_in_logprob_mode(monkeypatch):
    calls = []
    mw = _make_middleware(
        monkeypatch, lambda logger: calls.append(logger) or None
    )
    mw.shutdown()
    assert len(calls) == 1  # logprob 模式 → 第 ⑧ 步触发一次


@pytest.mark.skipif(
    not os.path.isdir("/home/gyl/models/Qwen3-0.6B"),
    reason="本机无 Qwen3-0.6B tokenizer",
)
def test_middleware_hook_not_called_in_token_mode(monkeypatch):
    calls = []

    def _spy(logger):
        calls.append(logger)

    from anomaly_middleware.middleware import AnomalyMiddleware

    monkeypatch.setattr(
        "anomaly_middleware.npu_compat.log_patch_status", _spy
    )
    monkeypatch.setattr(
        "anomaly_middleware.middleware.log_patch_status", _spy, raising=False
    )
    monkeypatch.setenv("VLLM_ANOMALY_ALGORITHM", "token")  # token 模式
    monkeypatch.setenv("VLLM_ANOMALY_ENABLED", "1")
    monkeypatch.setenv(
        "VLLM_ANOMALY_TOKENIZER_MODEL", "/home/gyl/models/Qwen3-0.6B"
    )

    class _FakeApp:
        async def __call__(self, scope, receive, send):
            pass

    mw = AnomalyMiddleware(_FakeApp())
    mw.shutdown()
    assert calls == []  # token 模式 → 钩子不触发
