"""Shared async SSE streaming client for the llama.cpp HTTP server.

Measures exact client-observed Time To First Token (`ttft_ms`), Time Per Output
Token (`tpot_ms`), token counts, and `total_ms` across Tasks 1, 2, 4, 6, and 7
so every benchmark and gateway call uses identical timing semantics.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from llmops_governance.logging.setup import get_logger

logger = get_logger(__name__)

_HTTP_OK = 200


@dataclass
class StreamingResult:
    """Normalized streaming result matching the shared timing schema."""

    ttft_ms: float | None
    tpot_ms: float | None
    n_output_tokens: int
    n_prompt_tokens: int
    total_ms: float
    text: str
    strategy_params: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    model_name: str = ""
    finish_reason: str | None = None
    server_timings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical shared payload dictionary."""
        return {
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "n_output_tokens": self.n_output_tokens,
            "n_prompt_tokens": self.n_prompt_tokens,
            "total_ms": self.total_ms,
            "text": self.text,
            "strategy_params": dict(self.strategy_params),
        }


def compute_tpot_ms(
    ttft_ms: float | None,
    total_ms: float,
    n_output_tokens: int,
) -> float | None:
    """Compute TPOT = (total_ms - ttft_ms) / max(n_output_tokens - 1, 1).

    Returns `None` when `n_output_tokens <= 1` or `ttft_ms is None`, because
    time-per-output-token is undefined when fewer than 2 tokens were emitted.
    """
    if ttft_ms is None or n_output_tokens <= 1:
        return None
    decode_ms = max(total_ms - ttft_ms, 0.0)
    return decode_ms / max(n_output_tokens - 1, 1)


def _extract_chunk_delta(payload: dict[str, Any]) -> tuple[str, str | None]:
    """Extract text delta and finish_reason from OpenAI or native llama.cpp SSE JSON."""
    choices = payload.get("choices")
    if choices:
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content is None:
            content = choice.get("text") or ""
        return str(content), choice.get("finish_reason")
    # Native llama.cpp `/completion` chunk shape
    content = payload.get("content", "")
    finish_reason = "stop" if payload.get("stop") else None
    return str(content), finish_reason


@dataclass
class _StreamState:
    start: float
    ttft_ms: float | None = None
    chunks_text: list[str] = field(default_factory=list)
    chunk_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int | None = None
    finish_reason: str | None = None
    server_timings: dict[str, Any] = field(default_factory=dict)

    def apply_event(self, event: dict[str, Any]) -> None:
        delta, chunk_finish = _extract_chunk_delta(event)
        if delta:
            if self.ttft_ms is None:
                self.ttft_ms = (time.perf_counter() - self.start) * 1000.0
            self.chunks_text.append(delta)
            self.chunk_tokens += 1
        if chunk_finish is not None:
            self.finish_reason = str(chunk_finish)

        usage = event.get("usage")
        if isinstance(usage, dict):
            self.prompt_tokens = int(usage.get("prompt_tokens", self.prompt_tokens) or 0)
            if usage.get("completion_tokens") is not None:
                self.completion_tokens = int(usage["completion_tokens"])

        timings = event.get("timings")
        if isinstance(timings, dict):
            self.server_timings = dict(timings)
            if timings.get("prompt_n") is not None:
                self.prompt_tokens = int(timings["prompt_n"])
            if timings.get("predicted_n") is not None:
                self.completion_tokens = int(timings["predicted_n"])


class LlamaStreamClient:
    """Shared async streaming client for `llama-server`."""

    def __init__(
        self,
        server_url: str | None = None,
        timeout_ms: int = 30000,
        model_name: str = "local-gguf",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        base = server_url or os.getenv("LLAMA_SERVER_URL") or "http://127.0.0.1:8081"
        self._server_url = base.rstrip("/")
        self._timeout_ms = timeout_ms
        self._model_name = model_name
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._server_url,
                timeout=httpx.Timeout(self._timeout_ms / 1000.0),
                transport=self._transport,
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def build_strategy_params(
        self,
        *,
        strategy: str = "greedy",
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 42,
        max_tokens: int = 30,
        stop: list[str] | None = None,
        ignore_eos: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build explicit decoding parameters for llama.cpp (never rely on server defaults)."""
        if strategy == "greedy":
            eff_temp, eff_top_k, eff_top_p = 0.0, 1, 1.0
        elif strategy == "top_k":
            eff_temp, eff_top_k, eff_top_p = float(temperature), int(top_k), 1.0
        else:
            eff_temp, eff_top_k, eff_top_p = float(temperature), 0, float(top_p)

        params: dict[str, Any] = {
            "strategy": strategy,
            "temperature": eff_temp,
            "top_k": eff_top_k,
            "top_p": eff_top_p,
            "seed": int(seed),
            "max_tokens": int(max_tokens),
            "ignore_eos": bool(ignore_eos),
        }
        if stop:
            params["stop"] = list(stop)
        if extra:
            params.update(extra)
        return params

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        strategy_params: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> StreamingResult:
        """Stream `/v1/chat/completions` and compute TTFT/TPOT timings."""
        params = dict(strategy_params or self.build_strategy_params())
        payload: dict[str, Any] = {
            "model": model or self._model_name,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": params.get("temperature", 0.0),
            "top_k": params.get("top_k", 1),
            "top_p": params.get("top_p", 1.0),
            "seed": params.get("seed", 42),
            "max_tokens": params.get("max_tokens", 30),
            "ignore_eos": params.get("ignore_eos", False),
            "cache_prompt": params.get("cache_prompt", False),
        }
        if params.get("stop"):
            payload["stop"] = params["stop"]

        return await self._stream_request(
            endpoint="/v1/chat/completions",
            payload=payload,
            strategy_params=params,
            model_name=model or self._model_name,
        )

    async def stream_completion(
        self,
        prompt: str,
        *,
        strategy_params: dict[str, Any] | None = None,
    ) -> StreamingResult:
        """Stream native llama.cpp `/completion` endpoint with exact token controls."""
        params = dict(strategy_params or self.build_strategy_params())
        payload: dict[str, Any] = {
            "prompt": prompt,
            "stream": True,
            "n_predict": params.get("max_tokens", 128),
            "temperature": params.get("temperature", 0.0),
            "top_k": params.get("top_k", 1),
            "top_p": params.get("top_p", 1.0),
            "seed": params.get("seed", 42),
            "ignore_eos": params.get("ignore_eos", False),
            "cache_prompt": params.get("cache_prompt", False),
        }
        if params.get("stop"):
            payload["stop"] = params["stop"]
        if params.get("speculative_n_draft") is not None:
            payload["n_draft"] = params["speculative_n_draft"]

        return await self._stream_request(
            endpoint="/completion",
            payload=payload,
            strategy_params=params,
            model_name=self._model_name,
        )

    async def _stream_request(
        self,
        *,
        endpoint: str,
        payload: dict[str, Any],
        strategy_params: dict[str, Any],
        model_name: str,
    ) -> StreamingResult:
        state = _StreamState(start=time.perf_counter())

        try:
            client = await self._get_client()
            async with client.stream("POST", endpoint, json=payload) as response:
                if response.status_code != _HTTP_OK:
                    body = await response.aread()
                    return self._error_result(
                        start=state.start,
                        strategy_params=strategy_params,
                        model_name=model_name,
                        error=f"HTTP {response.status_code}: {body.decode(errors='replace')[:200]}",
                    )

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    state.apply_event(event)

        except httpx.TimeoutException:
            logger.exception("llama_stream_timeout")
            return self._error_result(
                start=state.start,
                strategy_params=strategy_params,
                model_name=model_name,
                error="Local model stream timeout",
            )
        except httpx.ConnectError:
            logger.exception("llama_stream_unavailable", server=self._server_url)
            return self._error_result(
                start=state.start,
                strategy_params=strategy_params,
                model_name=model_name,
                error="Local model server unavailable",
            )
        except Exception as exc:
            logger.exception("llama_stream_error", error=str(exc))
            return self._error_result(
                start=state.start,
                strategy_params=strategy_params,
                model_name=model_name,
                error=str(exc),
            )

        total_ms = (time.perf_counter() - state.start) * 1000.0
        n_out = (
            state.completion_tokens if state.completion_tokens is not None else state.chunk_tokens
        )
        ttft_ms = state.ttft_ms if n_out > 0 else None
        tpot_ms = compute_tpot_ms(ttft_ms, total_ms, n_out) if n_out > 0 else None

        return StreamingResult(
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            n_output_tokens=n_out,
            n_prompt_tokens=state.prompt_tokens,
            total_ms=total_ms,
            text="".join(state.chunks_text),
            strategy_params=strategy_params,
            error=None,
            model_name=model_name,
            finish_reason=state.finish_reason,
            server_timings=state.server_timings,
        )

    @staticmethod
    def _error_result(
        *,
        start: float,
        strategy_params: dict[str, Any],
        model_name: str,
        error: str,
    ) -> StreamingResult:
        return StreamingResult(
            ttft_ms=None,
            tpot_ms=None,
            n_output_tokens=0,
            n_prompt_tokens=0,
            total_ms=(time.perf_counter() - start) * 1000.0,
            text="",
            strategy_params=strategy_params,
            error=error,
            model_name=model_name,
        )


class _SimulatedSSEStream(httpx.AsyncByteStream):
    """Async SSE byte stream emitting realistic OpenAI/llama.cpp token chunks."""

    def __init__(
        self,
        tokens: list[str],
        *,
        prompt_tokens: int = 32,
        ttft_delay_s: float = 0.015,
        tpot_delay_s: float = 0.005,
        openai_format: bool = True,
        usage_tokens: int | None = None,
        extra_timings: dict[str, Any] | None = None,
    ) -> None:
        self._tokens = tokens
        self._prompt_tokens = prompt_tokens
        self._ttft_delay_s = ttft_delay_s
        self._tpot_delay_s = tpot_delay_s
        self._openai_format = openai_format
        self._usage_tokens = usage_tokens
        self._extra_timings = extra_timings

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if not self._tokens:
            if self._ttft_delay_s > 0:
                await asyncio.sleep(self._ttft_delay_s)
            if self._openai_format:
                empty_openai: dict[str, Any] = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": self._prompt_tokens, "completion_tokens": 0},
                }
                yield f"data: {json.dumps(empty_openai)}\n\ndata: [DONE]\n\n".encode()
            else:
                empty_native: dict[str, Any] = {
                    "content": "",
                    "stop": True,
                    "timings": {"prompt_n": self._prompt_tokens, "predicted_n": 0},
                }
                yield f"data: {json.dumps(empty_native)}\n\n".encode()
            return

        for idx, tok in enumerate(self._tokens):
            delay = self._ttft_delay_s if idx == 0 else self._tpot_delay_s
            if delay > 0:
                await asyncio.sleep(delay)
            is_last = idx == len(self._tokens) - 1
            out_n = self._usage_tokens if self._usage_tokens is not None else len(self._tokens)
            if self._openai_format:
                oa_chunk: dict[str, Any] = {
                    "choices": [
                        {
                            "delta": {"content": tok},
                            "finish_reason": "stop" if is_last else None,
                        }
                    ]
                }
                if is_last:
                    oa_chunk["usage"] = {
                        "prompt_tokens": self._prompt_tokens,
                        "completion_tokens": out_n,
                    }
                    if self._extra_timings:
                        oa_chunk["timings"] = {
                            "prompt_n": self._prompt_tokens,
                            "predicted_n": out_n,
                            **self._extra_timings,
                        }
                yield f"data: {json.dumps(oa_chunk)}\n\n".encode()
            else:
                native_chunk: dict[str, Any] = {
                    "content": tok,
                    "stop": is_last,
                }
                if is_last:
                    native_chunk["timings"] = {
                        "prompt_n": self._prompt_tokens,
                        "predicted_n": out_n,
                        **(self._extra_timings or {}),
                    }
                yield f"data: {json.dumps(native_chunk)}\n\n".encode()

        if self._openai_format:
            yield b"data: [DONE]\n\n"


class MockLlamaTransport(httpx.AsyncBaseTransport):
    """In-process mock transport simulating llama-server SSE streams for tests & dry-runs."""

    def __init__(
        self,
        response_factory: Callable[[dict[str, Any], str], tuple[list[str], int]] | None = None,
        *,
        ttft_delay_s: float = 0.01,
        tpot_delay_s: float = 0.004,
        status_code: int = 200,
        extra_timings: dict[str, Any] | None = None,
    ) -> None:
        self._factory = response_factory
        self._ttft_delay_s = ttft_delay_s
        self._tpot_delay_s = tpot_delay_s
        self._status_code = status_code
        self._extra_timings = extra_timings
        self.recorded_payloads: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode() or "{}")
        self.recorded_payloads.append(body)

        if self._status_code != _HTTP_OK:
            return httpx.Response(
                self._status_code,
                content=b'{"error": "simulated server error"}',
            )

        path = request.url.path
        openai_format = path.endswith("/chat/completions")
        if self._factory is not None:
            tokens, prompt_n = self._factory(body, path)
        else:
            max_toks = int(body.get("max_tokens") or body.get("n_predict") or 4)
            tokens = ["change", "_", "pin"][:max_toks]
            prompt_n = 32

        stream = _SimulatedSSEStream(
            tokens,
            prompt_tokens=prompt_n,
            ttft_delay_s=self._ttft_delay_s,
            tpot_delay_s=self._tpot_delay_s,
            openai_format=openai_format,
            extra_timings=self._extra_timings,
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=stream,
        )
