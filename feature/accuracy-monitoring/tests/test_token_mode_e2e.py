"""token 模式（纯 Token 序列检测）中间件 e2e（spec：双算法共存方案 §5.1/§5.3）。

- 注入：仅 return_token_ids=true（不注入 logprobs/rtati）；
- 抽取：per-choice 采样 token_ids + prompt_token_ids（chat 顶层 / completions choice 内）；
- 剥离：注入的两字段置 None（与原生响应形态一致），客户端自带字段不剥离；
- 检测：runner 收到采样序列（mode=token），legacy 的 logprobs 路径不再触发。
"""
from __future__ import annotations

import json

import pytest

from conftest import drain

pytestmark = pytest.mark.asyncio


class _RecordingRunner:
    """记录 run_async 入参的假 runner（不真正检测）。"""

    def __init__(self):
        self.calls = []

    async def run_async(self, logprobs_list, token_ids_list):
        self.calls.append(
            ([lp.tolist() if hasattr(lp, "tolist") else lp for lp in logprobs_list],
             [t.tolist() if hasattr(t, "tolist") else list(t) for t in token_ids_list])
        )
        from anomaly_middleware.detector import DetectionResult
        return [DetectionResult() for _ in token_ids_list]

    def _rebuild_pool(self):
        pass

    def shutdown(self):
        pass


# --------------------------- chat 非流式 --------------------------- #
async def test_chat_nonstream_token_mode_inject_extract_strip(client_factory):
    client, fake, mw = client_factory(_chat_resp_fn(), algorithm="token")
    runner = _RecordingRunner()
    mw._runner = runner
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    body = resp.json()

    # 注入：仅 return_token_ids（无 logprobs/rtati）
    injected = json.loads(fake.received[0][1])
    assert injected["return_token_ids"] is True
    assert "logprobs" not in injected
    assert "top_logprobs" not in injected
    assert "return_tokens_as_token_ids" not in injected

    # 剥离：注入的两字段置 None（与原生响应形态一致）
    assert body["choices"][0]["token_ids"] is None
    assert body["prompt_token_ids"] is None
    assert body["choices"][0]["message"]["content"] == "你好"

    # 检测：runner 收到采样序列（mode=token）
    await drain(mw)
    assert len(runner.calls) == 1
    lp_list, tid_list = runner.calls[0]
    assert lp_list == []
    assert tid_list == [[151667, 198, 99692]]


async def test_chat_nonstream_client_own_fields_kept(client_factory):
    """客户端自带 return_token_ids / logprobs → 不剥离（快照恢复）。"""
    client, fake, mw = client_factory(_chat_resp_fn(), algorithm="token")
    mw._runner = _RecordingRunner()
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}],
              "return_token_ids": True},
    )
    body = resp.json()
    assert body["choices"][0]["token_ids"] == [151667, 198, 99692]
    assert body["prompt_token_ids"] == [42, 43]


# --------------------------- chat 流式 --------------------------- #
async def test_chat_stream_token_mode_delta_accumulate_strip(client_factory):
    client, fake, mw = client_factory(_chat_stream_fn(), algorithm="token")
    runner = _RecordingRunner()
    mw._runner = runner
    content = b""
    async with client.stream(
        "POST", "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    ) as r:
        assert r.status_code == 200
        async for chunk in r.aiter_bytes():
            content += chunk
    # 每块 token_ids 均已剥离（置 None）
    for line in content.split(b"\n"):
        if line.startswith(b"data:") and b"[DONE]" not in line:
            obj = json.loads(line[5:].strip())
            if obj.get("choices"):
                assert obj["choices"][0].get("token_ids") is None
    await drain(mw)
    lp_list, tid_list = runner.calls[0]
    assert tid_list == [[100, 200]]


# --------------------------- completions --------------------------- #
async def test_completions_token_mode_choice_fields_strip(client_factory):
    """completions：token_ids 与 prompt_token_ids 均在 choices[i] 内，注入后剥离。"""
    client, fake, mw = client_factory(_comp_resp_fn(), algorithm="token")
    runner = _RecordingRunner()
    mw._runner = runner
    resp = await client.post(
        "/v1/completions", json={"model": "m", "prompt": "hi"}
    )
    body = resp.json()
    assert body["choices"][0]["token_ids"] is None
    assert body["choices"][0]["prompt_token_ids"] is None
    await drain(mw)
    lp_list, tid_list = runner.calls[0]
    assert tid_list == [[16, 17]]


async def test_completions_n2_per_choice(client_factory):
    client, fake, mw = client_factory(_comp_resp_fn(n=2), algorithm="token")
    runner = _RecordingRunner()
    mw._runner = runner
    resp = await client.post("/v1/completions", json={"model": "m", "prompt": "hi", "n": 2})
    assert resp.status_code == 200
    await drain(mw)
    lp_list, tid_list = runner.calls[0]
    assert tid_list == [[16, 17], [18, 19]]


# --------------------------- 模式判定 --------------------------- #
async def test_token_mode_metrics_gauge(client_factory):
    client, fake, mw = client_factory(_chat_resp_fn(), algorithm="token")
    mw._runner = _RecordingRunner()
    await client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    text = mw.metrics.render_metrics().decode()
    assert 'vllm_anomaly_algorithm{mode="token"} 1.0' in text
    assert 'vllm_anomaly_algorithm{mode="logprob"} 0.0' in text


async def test_legacy_mode_injects_logprobs_and_rtid(client_factory):
    """legacy 模式（top_logprobs 设置）：logprobs 组 + return_token_ids。"""
    client, fake, mw = client_factory(_chat_resp_fn(), top_logprobs=20)
    runner = _RecordingRunner()
    mw._runner = runner
    resp = await client.post(
        "/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    )
    injected = json.loads(fake.received[0][1])
    assert injected["logprobs"] is True
    assert injected["top_logprobs"] == 20
    assert injected["return_tokens_as_token_ids"] is True
    assert injected["return_token_ids"] is True
    # legacy 响应同样剥离注入的两字段
    body = resp.json()
    assert body["choices"][0]["token_ids"] is None
    assert body["prompt_token_ids"] is None


# --------------------------- 响应构造 --------------------------- #
def _chat_resp_fn():
    def fn(scope, body):
        return ("json", {
            "id": "chatcmpl-1",
            "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "你好"},
                "logprobs": None,
                "token_ids": [151667, 198, 99692],
                "finish_reason": "stop",
            }],
            "prompt_token_ids": [42, 43],
        })
    return fn


def _chat_stream_fn():
    def fn(scope, body):
        chunks = [
            {"id": "s", "model": "m", "choices": [
                {"index": 0, "delta": {"content": "你"}, "token_ids": [100],
                 "finish_reason": None}]},
            {"id": "s", "model": "m", "choices": [
                {"index": 0, "delta": {"content": "好"}, "token_ids": [200],
                 "finish_reason": None}]},
            None,
        ]
        return ("stream", chunks)
    return fn


def _comp_resp_fn(n=1):
    def fn(scope, body):
        return ("json", {
            "id": "cmpl-1",
            "model": "m",
            "choices": [
                {"index": i, "text": "x",
                 "token_ids": [16 + 2 * i, 17 + 2 * i],
                 "prompt_token_ids": [7, 8, 9],
                 "finish_reason": "stop"}
                for i in range(n)
            ],
        })
    return fn
