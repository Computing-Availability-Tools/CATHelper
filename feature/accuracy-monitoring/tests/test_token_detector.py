"""TokenILLDetector 单元测试（纯 Token 序列检测，spec：双算法共存方案 §5.6/§5.7）。

依赖本机 Qwen3-0.6B 词表（tables/rare_chars_model.npz 移植包内置）；
无模型目录时整组跳过。
"""
from __future__ import annotations

import numpy as np
import pytest

from anomaly_middleware.token_detector import TokenILLDetector

_QWEN_DIR = "/home/gyl/models/Qwen3-0.6B"

pytestmark = pytest.mark.skipif(
    not __import__("os").path.isdir(_QWEN_DIR),
    reason="本机无 Qwen3-0.6B 模型目录",
)


@pytest.fixture(scope="module")
def det():
    return TokenILLDetector(_QWEN_DIR)


def _ids(det, *token_ids):
    return np.array(token_ids, dtype=np.int64)


def test_normal_text_no_detection(det):
    """正常文本不检出（真实生成片段）。"""
    r = det.detector(_ids(det, 151667, 198, 99692, 3837, 20002, 104029))
    assert r.is_ill is False
    assert r.ill_type == 0
    assert r.fired_at == -1
    assert r.reason == ""
    assert r.hits == []
    assert r.windows == []


def test_repetition_detected_with_window(det):
    """周期片段循环 → ill_type=3，window [0, fired_at)，kind=repet。"""
    loop = [99692, 3837, 20002] * 200
    r = det.detector(np.array(loop, dtype=np.int64))
    assert r.is_ill is True
    assert r.ill_type == 3
    assert r.fired_at > 0
    assert r.reason
    assert len(r.windows) == 1
    w = r.windows[0]
    assert w["start"] == 0
    assert w["end"] == r.fired_at
    assert w["kind"] == "repet"


def test_random_ids_bad_utf8_hits(det):
    """随机采样触发 bad_utf8 → ill_type=2（乱码，合并类型），hits 携带全部命中位置与规则。"""
    rng = np.random.default_rng(0)
    r = det.detector(rng.integers(0, det.vocab_size, size=400))
    assert r.is_ill is True
    assert r.ill_type == 2
    assert r.fired_at > 0
    assert r.reason == "bad_utf8"
    assert 0 < len(r.hits) <= 200
    for h in r.hits:
        assert 0 <= h["idx"] < 400
        assert h["rule"] in ("bad_utf8", "gb>3.85")
    # hits 按序（绝对下标升序；bad_utf8 掩码天然升序）
    idxs = [h["idx"] for h in r.hits]
    assert idxs == sorted(idxs)


def test_fired_at_consistent_with_first_hit(det):
    """fired_at 与首命中一致（bad_utf8 规则 lookahead=0 → fired_at = 首命中 idx+1）。"""
    rng = np.random.default_rng(0)
    r = det.detector(rng.integers(0, det.vocab_size, size=400))
    assert r.ill_type == 2
    assert r.hits[0]["idx"] == r.fired_at - 1


def test_empty_sequence_normal(det):
    r = det.detector(np.array([], dtype=np.int64))
    assert r.is_ill is False and r.fired_at == -1


def test_token_id_out_of_range_raises(det):
    """token id 越界 → ValueError（runner 层捕获按正常返回）。"""
    with pytest.raises(ValueError):
        det.detector(_ids(det, det.vocab_size + 5))


def test_single_token_sequence(det):
    """单 token 正常序列不检出（短序列只做确定性规则）。"""
    r = det.detector(_ids(det, 99692))
    assert r.is_ill is False
