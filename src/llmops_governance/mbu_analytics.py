"""Per-request MBU computation, safe edge-case handling, and dashboard aggregation."""

from __future__ import annotations

import math
import os
import statistics
from pathlib import Path
from typing import Any

from llmops_governance.hardware import compute_mbu, get_model_bytes, load_hardware_config

_UNDERUTILIZED_THRESHOLD = 0.30
_PERCENTILE_P10 = 0.10
_PERCENTILE_P90 = 0.90


def resolve_local_model_bytes(
    *,
    model_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    filename: str | None = None,
) -> int | None:
    """Resolve local GGUF size on disk if present; return None cleanly when absent."""
    candidates: list[Path] = []
    env_path = os.getenv("LLAMA_MODEL_PATH")
    if env_path:
        candidates.append(Path(env_path))
    if model_path is not None:
        candidates.append(Path(model_path))
    if cache_dir is not None and filename:
        candidates.append(Path(cache_dir) / filename)

    for cand in candidates:
        expanded = cand.expanduser()
        if expanded.is_file():
            return get_model_bytes(expanded)
    return None


def _is_positive_finite(val: int | float | None) -> bool:
    return val is not None and math.isfinite(float(val)) and float(val) > 0.0


def compute_safe_request_mbu(
    *,
    backend: str | None,
    model_bytes: int | float | None,
    tpot_ms: float | None,
    bandwidth_gbps: float | None,
    error: str | None = None,
) -> float | None:
    """Compute per-request MBU safely; returns None instead of inf/NaN on invalid or API rows."""
    if (
        error
        or not backend
        or not backend.startswith("local")
        or model_bytes is None
        or tpot_ms is None
        or bandwidth_gbps is None
    ):
        return None
    if not (
        _is_positive_finite(model_bytes)
        and _is_positive_finite(tpot_ms)
        and _is_positive_finite(bandwidth_gbps)
    ):
        return None

    raw = compute_mbu(model_bytes, float(tpot_ms), float(bandwidth_gbps))
    if raw is None or not math.isfinite(raw):
        return None
    return round(float(raw), 6)


def _extract_output_tokens(row: dict[str, Any]) -> int:
    val = row.get("n_output_tokens")
    if val is None:
        val = row.get("output_tokens")
    return int(val) if val is not None else 0


def filter_and_summarize_mbu_requests(
    rows: list[dict[str, Any]],
    *,
    min_output_tokens: int | None = None,
    underutilized_threshold: float = _UNDERUTILIZED_THRESHOLD,
) -> dict[str, Any]:
    """Filter per-request MBU telemetry for sustained decode and compute utilization stats."""
    default_min = int(load_hardware_config().get("min_output_tokens_for_mbu", 16))
    min_tok = default_min if min_output_tokens is None else max(0, int(min_output_tokens))

    local_mbu_rows: list[dict[str, Any]] = []
    filtered_series: list[dict[str, Any]] = []
    mbu_vals: list[float] = []

    for row in rows:
        mbu_raw = row.get("achieved_mbu")
        if mbu_raw is None:
            continue
        mbu_val = float(mbu_raw)
        if not math.isfinite(mbu_val):
            continue
        local_mbu_rows.append(row)
        out_tok = _extract_output_tokens(row)
        if out_tok < min_tok:
            continue
        mbu_vals.append(mbu_val)
        filtered_series.append(
            {
                "timestamp": row.get("timestamp"),
                "achieved_mbu": mbu_val,
                "achieved_mbu_pct": round(mbu_val * 100.0, 2),
                "n_output_tokens": out_tok,
                "tpot_ms": row.get("tpot_ms"),
                "model_name": row.get("model_name"),
                "decoding_strategy": row.get("decoding_strategy"),
                "underutilized": mbu_val < underutilized_threshold,
            }
        )

    if not mbu_vals:
        return {
            "total_with_mbu": len(local_mbu_rows),
            "filtered_count": 0,
            "min_output_tokens": min_tok,
            "underutilized_threshold": underutilized_threshold,
            "median_mbu": None,
            "p10_mbu": None,
            "p90_mbu": None,
            "underutilized_count": 0,
            "underutilized_pct": 0.0,
            "status_label": "no_data",
            "series": [],
            "mbu_values": [],
        }

    ordered = sorted(mbu_vals)
    under_count = sum(1 for v in ordered if v < underutilized_threshold)
    under_pct = (under_count / len(ordered)) * 100.0
    p10 = ordered[min(int(len(ordered) * _PERCENTILE_P10), len(ordered) - 1)]
    p90 = ordered[min(int(len(ordered) * _PERCENTILE_P90), len(ordered) - 1)]

    return {
        "total_with_mbu": len(local_mbu_rows),
        "filtered_count": len(ordered),
        "min_output_tokens": min_tok,
        "underutilized_threshold": underutilized_threshold,
        "median_mbu": round(statistics.median(ordered), 4),
        "p10_mbu": round(p10, 4),
        "p90_mbu": round(p90, 4),
        "underutilized_count": under_count,
        "underutilized_pct": round(under_pct, 2),
        "status_label": "underutilized" if under_count > 0 else "healthy",
        "series": filtered_series,
        "mbu_values": ordered,
    }
