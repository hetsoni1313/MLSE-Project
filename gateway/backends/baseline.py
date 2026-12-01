"""Baseline commercial API backend for Banking77 classification.

Supports OpenAI-compatible streaming Chat Completions (`stream=True`) to
timestamp TTFT and TPOT separately, and falls back to clearly labeled
`MockBaselineBackend` when no API key is configured.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, ClassVar

import httpx

from gateway.backends import ModelBackend, PredictionResult
from llmops_governance.core.constants import (
    BANKING77_LABELS,
    FEW_SHOT_EXAMPLES,
)
from llmops_governance.llama_client import compute_tpot_ms
from llmops_governance.logging.setup import get_logger
from llmops_governance.utils.validation import normalize_label, validate_label

logger = get_logger(__name__)

_HTTP_OK = 200

_SYSTEM_PROMPT = (
    "You are a banking customer intent classifier. Given a customer message, "
    "classify it into exactly one of the following 77 intent categories.\n\n"
    "Respond with ONLY the intent label, nothing else. No explanation, no "
    "punctuation, no prefix.\n\nIntent categories:\n{labels}"
)

_LABEL_LIST = "\n".join(f"- {label}" for label in BANKING77_LABELS)


def _build_messages(message: str) -> list[dict[str, str]]:
    """Build the chat messages with few-shot examples."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT.format(labels=_LABEL_LIST)},
    ]
    for ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": ex["message"]})
        messages.append({"role": "assistant", "content": ex["intent"]})
    messages.append({"role": "user", "content": message})
    return messages


class BaselineAPIBackend(ModelBackend):
    """OpenAI-compatible commercial API backend with streaming TTFT/TPOT tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_ms: int = 30000,
        stream: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._model = model
        self._base_url = base_url
        self._timeout_ms = timeout_ms
        self._stream = stream
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return f"baseline-{self._model}"

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(self._timeout_ms / 1000.0),
                transport=self._transport,
            )
        return self._client

    async def predict(
        self,
        message: str,
        *,
        strategy_params: dict[str, Any] | None = None,
    ) -> PredictionResult:
        """Classify a message using streaming commercial API (or Mock if unkeyed)."""
        if not self._api_key:
            logger.warning("no_api_key_configured", backend="baseline")
            mock = MockBaselineBackend()
            return await mock.predict(message, strategy_params=strategy_params)

        params = dict(strategy_params or {})
        temperature = float(params.get("temperature", 0.0))
        max_tokens = int(params.get("max_tokens", 30))
        strategy = str(params.get("strategy", "greedy"))

        if not self._stream:
            return await self._predict_non_streaming(message, temperature, max_tokens, strategy)

        return await self._predict_streaming(message, temperature, max_tokens, strategy, params)

    def _build_streaming_payload(
        self,
        message: str,
        temperature: float,
        max_tokens: int,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _build_messages(message),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if "top_p" in params:
            payload["top_p"] = float(params["top_p"])
        if "seed" in params:
            payload["seed"] = int(params["seed"])
        return payload

    async def _consume_sse(
        self,
        response: httpx.Response,
        start: float,
    ) -> tuple[float | None, list[str], int, int, int | None]:
        ttft_ms: float | None = None
        chunks_text: list[str] = []
        chunk_tokens = 0
        input_tokens = 0
        output_tokens: int | None = None

        async for raw_line in response.aiter_lines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - start) * 1000.0
                    chunks_text.append(str(delta))
                    chunk_tokens += 1
            usage = event.get("usage")
            if isinstance(usage, dict):
                input_tokens = int(usage.get("prompt_tokens", input_tokens) or 0)
                if usage.get("completion_tokens") is not None:
                    output_tokens = int(usage["completion_tokens"])

        return ttft_ms, chunks_text, chunk_tokens, input_tokens, output_tokens

    async def _predict_streaming(
        self,
        message: str,
        temperature: float,
        max_tokens: int,
        strategy: str,
        params: dict[str, Any],
    ) -> PredictionResult:
        start = time.perf_counter()
        payload = self._build_streaming_payload(message, temperature, max_tokens, params)

        try:
            client = await self._get_client()
            async with client.stream("POST", "/chat/completions", json=payload) as response:
                if response.status_code != _HTTP_OK:
                    body = await response.aread()
                    elapsed = (time.perf_counter() - start) * 1000.0
                    logger.error(
                        "baseline_http_error",
                        status=response.status_code,
                        body=body.decode(errors="replace")[:200],
                    )
                    return PredictionResult(
                        error=f"HTTP {response.status_code}",
                        latency_ms=elapsed,
                        total_ms=elapsed,
                        model_name=self._model,
                        backend="baseline_api",
                        valid_output=False,
                        decoding_strategy=strategy,
                        decoding_params=params,
                    )
                (
                    ttft_ms,
                    chunks_text,
                    chunk_tokens,
                    input_tokens,
                    output_tokens,
                ) = await self._consume_sse(response, start)
        except httpx.TimeoutException:
            elapsed = (time.perf_counter() - start) * 1000.0
            logger.exception("baseline_timeout", latency_ms=elapsed)
            return PredictionResult(
                error="Baseline API timeout",
                latency_ms=elapsed,
                total_ms=elapsed,
                model_name=self._model,
                backend="baseline_api",
                valid_output=False,
                decoding_strategy=strategy,
                decoding_params=params,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            logger.exception("baseline_error", error=str(exc))
            return PredictionResult(
                error=str(exc),
                latency_ms=elapsed,
                total_ms=elapsed,
                model_name=self._model,
                backend="baseline_api",
                valid_output=False,
                decoding_strategy=strategy,
                decoding_params=params,
            )

        elapsed = (time.perf_counter() - start) * 1000.0
        n_out = output_tokens if output_tokens is not None else chunk_tokens
        eff_ttft = ttft_ms if n_out > 0 else None
        tpot_ms = compute_tpot_ms(eff_ttft, elapsed, n_out) if n_out > 0 else None
        raw = "".join(chunks_text).strip()
        normalized = normalize_label(raw)
        valid = validate_label(normalized)
        tps = (n_out / (elapsed / 1000.0)) if n_out > 0 and elapsed > 0 else None

        return PredictionResult(
            prediction=normalized,
            latency_ms=elapsed,
            ttft_ms=eff_ttft,
            tpot_ms=tpot_ms,
            total_ms=elapsed,
            input_tokens=input_tokens,
            output_tokens=n_out,
            model_name=self._model,
            backend="baseline_api",
            valid_output=valid,
            raw_response=raw,
            tokens_per_second=tps,
            decoding_strategy=strategy,
            decoding_params=params,
        )

    async def _predict_non_streaming(
        self,
        message: str,
        temperature: float,
        max_tokens: int,
        strategy: str,
    ) -> PredictionResult:
        start = time.perf_counter()
        try:
            client = await self._get_client()
            response = await client.post(
                "/chat/completions",
                json={
                    "model": self._model,
                    "messages": _build_messages(message),
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            )
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            elapsed = (time.perf_counter() - start) * 1000.0

            raw = data["choices"][0]["message"]["content"].strip()
            normalized = normalize_label(raw)
            valid = validate_label(normalized)

            usage = data.get("usage", {})
            input_tokens = int(usage.get("prompt_tokens", 0) or 0)
            output_tokens = int(usage.get("completion_tokens", 0) or 0)
        except httpx.TimeoutException:
            elapsed = (time.perf_counter() - start) * 1000.0
            logger.exception("baseline_timeout", latency_ms=elapsed)
            return PredictionResult(
                error="Baseline API timeout",
                latency_ms=elapsed,
                total_ms=elapsed,
                model_name=self._model,
                backend="baseline_api",
                valid_output=False,
                decoding_strategy=strategy,
            )
        except httpx.HTTPStatusError as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            logger.exception("baseline_http_error", status=exc.response.status_code)
            return PredictionResult(
                error=f"HTTP {exc.response.status_code}",
                latency_ms=elapsed,
                total_ms=elapsed,
                model_name=self._model,
                backend="baseline_api",
                valid_output=False,
                decoding_strategy=strategy,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            logger.exception("baseline_error", error=str(exc))
            return PredictionResult(
                error=str(exc),
                latency_ms=elapsed,
                total_ms=elapsed,
                model_name=self._model,
                backend="baseline_api",
                valid_output=False,
                decoding_strategy=strategy,
            )
        else:
            return PredictionResult(
                prediction=normalized,
                latency_ms=elapsed,
                ttft_ms=None,
                tpot_ms=None,
                total_ms=elapsed,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model_name=self._model,
                backend="baseline_api",
                valid_output=valid,
                raw_response=raw,
                decoding_strategy=strategy,
            )

    async def health_check(self) -> bool:
        """Check if the API is reachable."""
        if not self._api_key:
            return False
        try:
            client = await self._get_client()
            response = await client.get("/models")
        except Exception:
            return False
        else:
            return response.status_code == _HTTP_OK

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None


class MockBaselineBackend(ModelBackend):
    """Deterministic mock backend for testing without an API key."""

    _MOCK_PREDICTIONS: ClassVar[dict[str, str]] = {
        "card": "get_physical_card",
        "pin": "change_pin",
        "transfer": "pending_transfer",
        "payment": "card_payment_not_recognised",
        "stolen": "lost_or_stolen_card",
        "balance": "balance_not_updated_after_bank_transfer",
        "exchange": "exchange_rate",
        "top up": "topping_up_by_card",
        "refund": "request_refund",
        "account": "terminate_account",
        "verify": "verify_my_identity",
        "fee": "card_payment_fee_charged",
        "atm": "atm_support",
        "contactless": "contactless_not_working",
        "cancel": "cancel_transfer",
    }

    @property
    def name(self) -> str:
        return "mock-baseline (NOT REAL API)"

    async def predict(
        self,
        message: str,
        *,
        strategy_params: dict[str, Any] | None = None,
    ) -> PredictionResult:
        """Return a deterministic mock prediction with synthetic TTFT/TPOT."""
        start = time.perf_counter()
        msg_lower = message.lower()
        prediction = "activate_my_card"
        for keyword, label in self._MOCK_PREDICTIONS.items():
            if keyword in msg_lower:
                prediction = label
                break

        params = dict(strategy_params or {"strategy": "greedy", "temperature": 0.0, "seed": 42})
        total_ms = (time.perf_counter() - start) * 1000.0 + 50.0
        ttft_ms = 34.0
        out_tokens = 5
        tpot_ms = compute_tpot_ms(ttft_ms, total_ms, out_tokens)
        return PredictionResult(
            prediction=prediction,
            latency_ms=total_ms,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_ms=total_ms,
            input_tokens=len(message.split()) * 2,
            output_tokens=out_tokens,
            model_name="mock-baseline",
            backend="mock_baseline",
            valid_output=True,
            raw_response=prediction,
            decoding_strategy=str(params.get("strategy", "greedy")),
            decoding_params=params,
            metadata={"is_mock": True, "warning": "This is a mock, not a real API result"},
        )

    async def health_check(self) -> bool:
        return True
