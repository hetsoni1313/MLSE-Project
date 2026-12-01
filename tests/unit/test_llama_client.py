"""Unit tests for the shared llama.cpp streaming client wrapper."""

from __future__ import annotations

import math

import httpx
import pytest

from llmops_governance.llama_client import (
    LlamaStreamClient,
    MockLlamaTransport,
    compute_tpot_ms,
)


class TestComputeTpot:
    def test_multi_token_tpot(self) -> None:
        # 5 tokens, total 100ms, ttft 20ms -> (100 - 20) / (5 - 1) = 20ms
        tpot = compute_tpot_ms(ttft_ms=20.0, total_ms=100.0, n_output_tokens=5)
        assert tpot is not None
        assert math.isclose(tpot, 20.0, rel_tol=1e-6)

    def test_single_token_tpot_is_none(self) -> None:
        assert compute_tpot_ms(ttft_ms=20.0, total_ms=25.0, n_output_tokens=1) is None

    def test_zero_token_tpot_is_none(self) -> None:
        assert compute_tpot_ms(ttft_ms=None, total_ms=25.0, n_output_tokens=0) is None


class TestLlamaStreamClient:
    @pytest.mark.asyncio
    async def test_stream_chat_multi_token(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: (["change", "_", "pin"], 24),
            ttft_delay_s=0.005,
            tpot_delay_s=0.002,
        )
        client = LlamaStreamClient(transport=transport, model_name="qwen2.5-test")
        params = client.build_strategy_params(strategy="greedy", max_tokens=16, seed=7)
        res = await client.stream_chat(
            [{"role": "user", "content": "change pin"}],
            strategy_params=params,
        )
        await client.close()

        payload = res.to_dict()
        assert set(payload.keys()) == {
            "ttft_ms",
            "tpot_ms",
            "n_output_tokens",
            "n_prompt_tokens",
            "total_ms",
            "text",
            "strategy_params",
        }
        assert res.error is None
        assert res.text == "change_pin"
        assert res.n_output_tokens == 3
        assert res.n_prompt_tokens == 24
        assert res.ttft_ms is not None
        assert res.ttft_ms > 0
        assert res.tpot_ms is not None
        assert res.tpot_ms > 0
        assert res.total_ms >= res.ttft_ms
        # Greedy must explicitly set deterministic llama.cpp params
        assert transport.recorded_payloads[0]["temperature"] == 0.0
        assert transport.recorded_payloads[0]["top_k"] == 1
        assert transport.recorded_payloads[0]["top_p"] == 1.0
        assert transport.recorded_payloads[0]["seed"] == 7

    @pytest.mark.asyncio
    async def test_stream_single_token_returns_null_tpot(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: (["ok"], 12),
            ttft_delay_s=0.003,
            tpot_delay_s=0.001,
        )
        client = LlamaStreamClient(transport=transport)
        res = await client.stream_chat([{"role": "user", "content": "hi"}])
        await client.close()

        assert res.n_output_tokens == 1
        assert res.ttft_ms is not None
        assert res.tpot_ms is None

    @pytest.mark.asyncio
    async def test_stream_zero_token_returns_null_ttft_and_tpot(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: ([], 12),
            ttft_delay_s=0.002,
        )
        client = LlamaStreamClient(transport=transport)
        res = await client.stream_chat([{"role": "user", "content": "hi"}])
        await client.close()

        assert res.n_output_tokens == 0
        assert res.ttft_ms is None
        assert res.tpot_ms is None

    @pytest.mark.asyncio
    async def test_stream_completion_native_endpoint(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: (["a", "b", "c", "d"], 32),
            ttft_delay_s=0.004,
            tpot_delay_s=0.002,
        )
        client = LlamaStreamClient(transport=transport)
        params = client.build_strategy_params(
            strategy="top_p", temperature=0.4, top_p=0.9, max_tokens=4, ignore_eos=True
        )
        res = await client.stream_completion("hello prompt", strategy_params=params)
        await client.close()

        assert res.n_output_tokens == 4
        assert res.n_prompt_tokens == 32
        assert res.tpot_ms is not None
        assert transport.recorded_payloads[0]["ignore_eos"] is True
        assert transport.recorded_payloads[0]["n_predict"] == 4

    @pytest.mark.asyncio
    async def test_http_error_and_timeout_handling(self) -> None:
        err_transport = MockLlamaTransport(status_code=503)
        client = LlamaStreamClient(transport=err_transport)
        err_res = await client.stream_chat([{"role": "user", "content": "hi"}])
        await client.close()
        assert err_res.error is not None
        assert "503" in err_res.error
        assert err_res.ttft_ms is None
        assert err_res.tpot_ms is None

        class _TimeoutTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                raise httpx.ReadTimeout("timed out", request=request)

        timeout_client = LlamaStreamClient(transport=_TimeoutTransport())
        to_res = await timeout_client.stream_chat([{"role": "user", "content": "hi"}])
        await timeout_client.close()
        assert to_res.error is not None
        assert "timeout" in to_res.error.lower()
        assert to_res.ttft_ms is None
        assert to_res.tpot_ms is None
