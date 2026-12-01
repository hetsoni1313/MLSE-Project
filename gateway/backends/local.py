"""Local model backend connecting to llama.cpp server's streaming OpenAI API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from gateway.backends import ModelBackend, PredictionResult
from llmops_governance.core.constants import BANKING77_LABELS, FEW_SHOT_EXAMPLES
from llmops_governance.llama_client import LlamaStreamClient
from llmops_governance.logging.setup import get_logger
from llmops_governance.mbu_analytics import resolve_local_model_bytes
from llmops_governance.utils.validation import normalize_label, validate_label

logger = get_logger(__name__)

_LABEL_LIST = "\n".join(f"- {label}" for label in BANKING77_LABELS)

_SYSTEM_PROMPT = (
    "You are a banking customer intent classifier. Classify the customer message "
    "into exactly one of the following 77 intent categories.\n"
    "Respond with ONLY the intent label, nothing else.\n\n"
    f"Intent categories:\n{_LABEL_LIST}"
)


def _build_messages(message: str) -> list[dict[str, str]]:
    """Build chat messages with few-shot examples for the local model."""
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": ex["message"]})
        messages.append({"role": "assistant", "content": ex["intent"]})
    messages.append({"role": "user", "content": message})
    return messages


class LocalModelBackend(ModelBackend):
    """Backend connecting to a llama.cpp server using shared SSE streaming timing."""

    def __init__(
        self,
        server_url: str | None = None,
        timeout_ms: int = 10000,
        model_name: str = "local-gguf",
        decoding_params: dict[str, Any] | None = None,
        model_path: str | Path | None = None,
        model_bytes: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._server_url = server_url or os.getenv("LLAMA_SERVER_URL", "http://localhost:8081")
        self._timeout_ms = timeout_ms
        self._model_name = model_name
        self._model_bytes = (
            model_bytes
            if model_bytes is not None
            else resolve_local_model_bytes(model_path=model_path)
        )
        self._transport = transport
        self._stream_client = LlamaStreamClient(
            server_url=self._server_url,
            timeout_ms=timeout_ms,
            model_name=model_name,
            transport=transport,
        )
        self._decoding_params = dict(
            decoding_params
            or self._stream_client.build_strategy_params(
                strategy="greedy",
                max_tokens=30,
                stop=["\n"],
            )
        )
        self._health_client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"local-{self._model_name}"

    def set_decoding_params(self, params: dict[str, Any]) -> None:
        """Update active decoding parameters passed to llama.cpp."""
        self._decoding_params = dict(params)

    async def predict(
        self,
        message: str,
        *,
        strategy_params: dict[str, Any] | None = None,
    ) -> PredictionResult:
        """Classify a message using streaming SSE to separate TTFT and TPOT."""
        params = dict(strategy_params or self._decoding_params)
        stream_res = await self._stream_client.stream_chat(
            messages=_build_messages(message),
            strategy_params=params,
            model=self._model_name,
        )
        strategy_name = str(params.get("strategy", "greedy"))

        if stream_res.error is not None:
            return PredictionResult(
                error=stream_res.error,
                latency_ms=stream_res.total_ms,
                ttft_ms=None,
                tpot_ms=None,
                total_ms=stream_res.total_ms,
                input_tokens=stream_res.n_prompt_tokens,
                output_tokens=stream_res.n_output_tokens,
                model_name=self._model_name,
                backend="local",
                valid_output=False,
                decoding_strategy=strategy_name,
                decoding_params=params,
            )

        raw = stream_res.text.strip()
        normalized = normalize_label(raw)
        valid = validate_label(normalized)

        tps: float | None = None
        if stream_res.n_output_tokens > 0 and stream_res.total_ms > 0:
            tps = stream_res.n_output_tokens / (stream_res.total_ms / 1000.0)

        return PredictionResult(
            prediction=normalized,
            latency_ms=stream_res.total_ms,
            ttft_ms=stream_res.ttft_ms,
            tpot_ms=stream_res.tpot_ms,
            total_ms=stream_res.total_ms,
            input_tokens=stream_res.n_prompt_tokens,
            output_tokens=stream_res.n_output_tokens,
            model_name=self._model_name,
            backend="local",
            model_bytes=self._model_bytes,
            valid_output=valid,
            raw_response=raw,
            tokens_per_second=tps,
            decoding_strategy=strategy_name,
            decoding_params=params,
        )

    async def health_check(self) -> bool:
        """Check if the llama.cpp server is healthy."""
        try:
            if self._health_client is None:
                self._health_client = httpx.AsyncClient(
                    base_url=self._server_url,
                    timeout=httpx.Timeout(self._timeout_ms / 1000.0),
                    transport=self._transport,
                )
            response = await self._health_client.get("/health")
        except Exception:
            return False
        else:
            return response.status_code == 200  # noqa: PLR2004

    async def close(self) -> None:
        """Close the HTTP clients."""
        await self._stream_client.close()
        if self._health_client is not None:
            await self._health_client.aclose()
            self._health_client = None
