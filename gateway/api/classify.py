"""POST /classify — Core intent classification endpoint."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Request

from gateway.backends import PredictionResult
from gateway.routing.engine import Route
from llmops_governance.hardware import get_peak_bandwidth_gbps
from llmops_governance.logging.setup import get_logger
from llmops_governance.mbu_analytics import compute_safe_request_mbu
from llmops_governance.schemas.requests import ClassifyRequest, ClassifyResponse

logger = get_logger(__name__)
router = APIRouter(tags=["Classification"])


@router.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest, request: Request) -> ClassifyResponse:
    """Classify a customer banking message into one of 77 intent categories."""
    app_state = request.app.state
    routing_engine = app_state.routing_engine
    fallback_handler = app_state.fallback_handler
    metrics_collector = app_state.metrics_collector
    request_logger = app_state.request_logger

    start = time.perf_counter()
    route = routing_engine.determine_route(
        user_id=req.user_id,
        request_id=req.request_id,
    )

    result: PredictionResult
    fallback_used = False
    fallback_reason: str | None = None
    shadow_prediction: str | None = None

    try:
        if route == Route.SHADOW:
            baseline_result, local_result = await fallback_handler.predict_shadow(req.message)
            result = baseline_result
            if local_result:
                shadow_prediction = local_result.prediction
            actual_route = "baseline"

        elif route == Route.LOCAL:
            result, fallback_used, fallback_reason = await fallback_handler.predict_with_fallback(
                req.message
            )
            actual_route = "baseline" if fallback_used else "local"

        else:
            result = await app_state.baseline_backend.predict(req.message)
            actual_route = "baseline"

    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000.0
        logger.exception("classify_error", error=str(e))
        return ClassifyResponse(
            request_id=req.request_id or "",
            prediction="",
            route="error",
            latency_ms=elapsed,
            ttft_ms=None,
            tpot_ms=None,
            total_ms=elapsed,
            backend="error",
            model_name="unknown",
            valid_output=False,
            error=str(e),
        )

    elapsed = (time.perf_counter() - start) * 1000.0
    total_ms = round(result.total_ms if result.total_ms is not None else elapsed, 3)
    ttft_ms = round(result.ttft_ms, 3) if result.ttft_ms is not None else None
    tpot_ms = round(result.tpot_ms, 3) if result.tpot_ms is not None else None
    backend_tag = result.backend or actual_route
    bandwidth_gbps = getattr(app_state, "bandwidth_gbps", None)
    if bandwidth_gbps is None:
        bandwidth_gbps = get_peak_bandwidth_gbps()
    achieved_mbu = compute_safe_request_mbu(
        backend=backend_tag,
        model_bytes=result.model_bytes,
        tpot_ms=tpot_ms,
        bandwidth_gbps=bandwidth_gbps,
        error=result.error,
    )
    decoding_cfg = getattr(app_state.settings.model, "decoding", None)
    default_params = decoding_cfg.to_llama_params() if decoding_cfg else {"strategy": "greedy"}
    eff_decoding_params = result.decoding_params or default_params
    eff_decoding_strategy = result.decoding_strategy or str(
        eff_decoding_params.get("strategy", "greedy")
    )

    correct: bool | None = None
    if req.ground_truth:
        correct = result.prediction == req.ground_truth

    estimated_cost = _estimate_cost(
        result.input_tokens,
        result.output_tokens,
        actual_route,
        app_state,
    )

    log_data = {
        "timestamp": datetime.now(UTC),
        "request_id": req.request_id or "",
        "user_id": req.user_id,
        "route": actual_route,
        "backend": backend_tag,
        "decoding_strategy": eff_decoding_strategy,
        "decoding_params": json.dumps(eff_decoding_params, sort_keys=True),
        "model_name": result.model_name,
        "input_text": req.message,
        "predicted_label": result.prediction,
        "ground_truth_label": req.ground_truth,
        "correct": correct,
        "valid_output": result.valid_output,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "n_prompt_tokens": result.input_tokens,
        "n_output_tokens": result.output_tokens,
        "latency_ms": total_ms,
        "total_ms": total_ms,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "model_bytes": result.model_bytes,
        "bandwidth_gbps": bandwidth_gbps if backend_tag.startswith("local") else None,
        "achieved_mbu": achieved_mbu,
        "tokens_per_second": result.tokens_per_second,
        "estimated_cost": estimated_cost,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "error": result.error,
        "experiment_mode": (
            "shadow" if shadow_prediction is not None else routing_engine.config.mode
        ),
    }

    request_logger.log_request(log_data)

    metrics_collector.record_request(
        route=actual_route,
        latency_ms=total_ms,
        error=result.error is not None,
        fallback=fallback_used,
        correct=correct,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        backend=backend_tag,
    )

    return ClassifyResponse(
        request_id=req.request_id or "",
        prediction=result.prediction,
        route=actual_route,
        latency_ms=round(total_ms, 2),
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_ms=round(total_ms, 2),
        backend=backend_tag,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        n_prompt_tokens=result.input_tokens,
        n_output_tokens=result.output_tokens,
        model_bytes=result.model_bytes,
        bandwidth_gbps=bandwidth_gbps if backend_tag.startswith("local") else None,
        achieved_mbu=achieved_mbu,
        decoding_strategy=eff_decoding_strategy,
        decoding_params=eff_decoding_params,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        model_name=result.model_name,
        valid_output=result.valid_output,
        error=result.error,
        shadow_prediction=shadow_prediction,
    )


def _estimate_cost(
    input_tokens: int,
    output_tokens: int,
    route: str,
    app_state: object,
) -> float:
    """Estimate cost based on route and token usage."""
    if route == "baseline":
        try:
            pricing = app_state.settings.pricing  # type: ignore[attr-defined]
            input_cost = input_tokens * (pricing.input_price_per_mtok / 1_000_000)
            output_cost = output_tokens * (pricing.output_price_per_mtok / 1_000_000)
        except Exception:
            return 0.0
        else:
            return input_cost + output_cost
    return 0.0001
