"""AnomalyMiddleware 构造期 eager 初始化测试（spec §2.13 §2.15 §4.4 §4.6）。

构造期同步加载 tokenizer + 算法模式决策 + 构造检测器 + DetectorRunner：
- tokenizer 加载失败 -> fail-fast（raise，spec §2.15）。
- legacy 模式：detector.yaml fail-fast；tk2cat 生成失败 -> 软降级（spec §2.13）。
- token 模式：vLLM 协议不支持 return_token_ids 或词表构建失败 -> 软降级 legacy。
- runner 构造期按 algo 注入。
"""
from __future__ import annotations

import pytest

from _helpers import FakeVLLM
from anomaly_middleware import AnomalyMiddleware
from anomaly_middleware.env import PluginConfig

_QWEN_DIR = "/home/gyl/models/Qwen3-0.6B"


class _FakeTok:
    """伪 tokenizer：get_vocab / vocab_size / decode。"""

    def __init__(self, vocab):
        self._vocab = dict(vocab)
        self.vocab_size = max(vocab.values()) + 1

    def get_vocab(self):
        return self._vocab

    def decode(self, ids):
        inv = {v: k for k, v in self._vocab.items()}
        return "".join(inv.get(i, "") for i in ids)


@pytest.fixture
def fake_tok():
    return _FakeTok({"你": 0, "好": 1, " ": 2})


@pytest.fixture
def fake_mapping():
    return ({"0": "chinese_cjk", "1": "chinese_cjk", "2": "whitespace"}, 3)


def _patch_tok(monkeypatch, fake_tok, source="/tmp/fake-model"):
    """打桩：acquire_tokenizer_with_source 返回伪 tokenizer + 指定源路径。"""
    import anomaly_middleware.token_resolver as tr

    monkeypatch.setattr(
        tr, "acquire_tokenizer_with_source",
        lambda explicit=None: (fake_tok, source),
    )


def _patch_ok(monkeypatch, fake_tok, fake_mapping):
    """打桩：tokenizer + generate_tk2cat；强制 logprob 模式（env algorithm=logprob）。"""
    import anomaly_middleware.token_categorizer as gmc

    _patch_tok(monkeypatch, fake_tok)
    monkeypatch.setattr(gmc, "generate_tk2cat", lambda tok: fake_mapping)
    monkeypatch.delenv("VLLM_ANOMALY_ENABLED", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_SAVE_PATH", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_TOKENIZER_MODEL", raising=False)
    monkeypatch.setenv("VLLM_ANOMALY_ALGORITHM", "logprob")
    monkeypatch.setenv("VLLM_ANOMALY_TOP_LOGPROBS", "20")  # 仅采集宽度


def _app():
    return FakeVLLM(lambda scope, body: ("json", {}))


# --------------------------- legacy 构造期同步加载 --------------------------- #
def test_init_loads_resolver_tk2cat_runner(monkeypatch, fake_tok, fake_mapping):
    """构造期同步加载 tokenizer + tk2cat + 构造 runner（spec §2.15 §4.4 §4.6）。"""
    _patch_ok(monkeypatch, fake_tok, fake_mapping)
    mw = AnomalyMiddleware(_app())
    assert mw._resolver is not None
    assert mw._legacy is True
    assert mw._algo == "logprob"
    assert mw._tk2cat == fake_mapping[0]
    assert mw._vocab_size == fake_mapping[1]
    assert mw._runner is not None
    assert mw._runner._topk_n == mw._legacy_n_detect  # topk_n 注入
    assert mw._runner._algo == "logprob"
    assert mw._runner._tk2cat == fake_mapping[0]  # tk2cat 注入
    assert mw._runner._vocab_size == fake_mapping[1]
    mw.shutdown()


def test_init_tk2cat_failure_soft_degrades(monkeypatch, fake_tok, fake_mapping):
    """tk2cat 生成失败 -> 软降级（_tk2cat=None），服务仍启动（spec §2.13）。"""
    import anomaly_middleware.token_categorizer as gmc

    _patch_tok(monkeypatch, fake_tok)
    monkeypatch.setenv("VLLM_ANOMALY_ALGORITHM", "logprob")
    monkeypatch.setattr(gmc, "generate_tk2cat", lambda tok: (_ for _ in ()).throw(
        RuntimeError("no decode path")))
    monkeypatch.delenv("VLLM_ANOMALY_ENABLED", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_SAVE_PATH", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_TOKENIZER_MODEL", raising=False)
    mw = AnomalyMiddleware(_app())
    assert mw._resolver is not None  # tokenizer 加载成功
    assert mw._tk2cat is None  # 映射失败 -> None（降级）
    assert mw._vocab_size is None
    assert mw._runner is not None  # 服务仍启动
    mw.shutdown()


def test_init_tokenizer_failure_raises(monkeypatch):
    """tokenizer 加载失败 -> fail-fast（raise，spec §2.15）。"""
    import anomaly_middleware.token_resolver as tr

    def _raise(explicit=None):
        raise RuntimeError("no tokenizer")

    monkeypatch.setattr(tr, "acquire_tokenizer_with_source", _raise)
    monkeypatch.delenv("VLLM_ANOMALY_ENABLED", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_SAVE_PATH", raising=False)
    with pytest.raises(RuntimeError):
        AnomalyMiddleware(_app())


# --------------------------- token 模式构造期 --------------------------- #
def _qwen_available():
    import os

    return os.path.isdir(_QWEN_DIR)


@pytest.mark.skipif(not _qwen_available(), reason="本机无 Qwen3-0.6B 模型目录")
def test_init_token_mode_bundle_preheat(monkeypatch, fake_tok):
    """token 模式：协议支持 + 词表预热成功 → algo=token，runner 携带 tokenizer 目标。"""
    _patch_tok(monkeypatch, fake_tok, source=_QWEN_DIR)
    monkeypatch.delenv("VLLM_ANOMALY_ENABLED", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_SAVE_PATH", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_TOKENIZER_MODEL", raising=False)
    monkeypatch.setenv("VLLM_ANOMALY_ALGORITHM", "token")
    mw = AnomalyMiddleware(_app())
    assert mw._legacy is False
    assert mw._algo == "token"
    assert mw._runner is not None
    assert mw._runner._algo == "token"
    assert mw._runner._tokenizer_target == _QWEN_DIR
    mw.shutdown()


@pytest.mark.skipif(not _qwen_available(), reason="本机无 Qwen3-0.6B 模型目录")
def test_init_token_mode_bundle_failure_soft_degrades(monkeypatch, fake_tok):
    """token 模式词表构建失败（非法源路径）→ 软降级 legacy（spec §2.13）。"""
    _patch_tok(monkeypatch, fake_tok, source="/nonexistent-model-dir-xyz")
    monkeypatch.delenv("VLLM_ANOMALY_ENABLED", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_SAVE_PATH", raising=False)
    monkeypatch.delenv("VLLM_ANOMALY_TOKENIZER_MODEL", raising=False)
    monkeypatch.setenv("VLLM_ANOMALY_ALGORITHM", "token")
    mw = AnomalyMiddleware(_app())
    assert mw._legacy is True  # 软降级
    assert mw._algo == "logprob"
    assert mw._runner is not None
    mw.shutdown()
