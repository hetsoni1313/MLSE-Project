"""KV-cache growth and context-length scaling analytics and visualization."""

from __future__ import annotations

import os
import statistics
from pathlib import Path
from typing import Any

from llmops_governance.hardware import (
    compute_mbu,
    estimate_kv_bytes_from_gguf,
    estimate_kv_bytes_per_token,
    get_model_bytes,
)

_BYTES_PER_GB_DECIMAL = 1e9
_PERCENTILE_P95 = 0.95

# Reference architecture defaults for Qwen2.5-1.5B-Instruct (GQA: 28 layers, 2 KV heads, dim 128)
DEFAULT_QWEN25_15B_ARCH: dict[str, int] = {
    "n_layers": 28,
    "n_kv_heads": 2,
    "head_dim": 128,
}

DEFAULT_CONTEXT_BUCKETS: dict[str, dict[str, float | int | None]] = {
    "short": {"max_tokens": 512, "max_p95_tpot_ms": 150.0},
    "medium": {"max_tokens": 2048, "max_p95_tpot_ms": 200.0},
    "long": {"max_tokens": None, "max_p95_tpot_ms": 300.0},
}


def resolve_kv_geometry(
    model_path: str | Path | None,
    *,
    default_model_bytes: int,
    kv_bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Resolve model_bytes and KV bytes/token from GGUF metadata or Qwen2.5-1.5B fallback."""
    if model_path is not None and Path(model_path).exists():
        path = Path(model_path)
        try:
            kv_info = estimate_kv_bytes_from_gguf(path, bytes_per_elem=kv_bytes_per_elem)
            return {
                "source": "gguf_metadata",
                "model_bytes": int(kv_info["file_bytes"]),
                "n_layers": int(kv_info["n_layers"]),
                "n_kv_heads": int(kv_info["n_kv_heads"]),
                "head_dim": int(kv_info["head_dim"]),
                "kv_bytes_per_elem": kv_bytes_per_elem,
                "kv_bytes_per_token": int(kv_info["kv_bytes_per_token"]),
            }
        except ValueError:
            model_bytes = get_model_bytes(path)
    else:
        model_bytes = default_model_bytes

    n_layers = DEFAULT_QWEN25_15B_ARCH["n_layers"]
    n_kv_heads = DEFAULT_QWEN25_15B_ARCH["n_kv_heads"]
    head_dim = DEFAULT_QWEN25_15B_ARCH["head_dim"]
    return {
        "source": "qwen25_15b_reference",
        "model_bytes": model_bytes,
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_bytes_per_elem": kv_bytes_per_elem,
        "kv_bytes_per_token": estimate_kv_bytes_per_token(
            n_layers, n_kv_heads, head_dim, bytes_per_elem=kv_bytes_per_elem
        ),
    }


def predict_tpot_with_kv_ms(
    model_bytes: int | float,
    kv_bytes_per_token: int | float,
    context_len: int | float,
    bandwidth_gbps: float,
) -> float:
    """Predict decode TPOT (ms) when reading weights + full KV cache per generated token."""
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")
    total_bytes = float(model_bytes) + float(kv_bytes_per_token) * max(0.0, float(context_len))
    return (total_bytes / (bandwidth_gbps * _BYTES_PER_GB_DECIMAL)) * 1000.0


def compute_kv_crossover_length(
    model_bytes: int | float,
    kv_bytes_per_token: int | float,
) -> float | None:
    """Return context length L* where KV cache read bytes equal model weight bytes."""
    if kv_bytes_per_token <= 0 or model_bytes <= 0:
        return None
    return float(model_bytes) / float(kv_bytes_per_token)


def build_prompt_of_length(target_tokens: int) -> str:
    """Build deterministic customer-support prompt targeting approximately `target_tokens` tokens.

    Uses short common English tokens separated by single spaces (~1 token per word in
    SentencePiece/BPE tokenizers) so live llama.cpp prompt length matches closely and stays
    deterministic across runs.
    """
    question = "Classify customer banking intent using one Banking77 snake_case label only."
    filler_unit = (
        "Customer reported card payment declined at terminal yesterday and asks account check"
    )
    filler_words = filler_unit.split()
    header_words = question.split()
    needed = max(1, target_tokens - len(header_words) - 6)
    tokens: list[str] = []
    idx = 0
    while len(tokens) < needed:
        tokens.append(filler_words[idx % len(filler_words)])
        idx += 1
    body = " ".join(tokens)
    return f"Context history: {body}\nTask: {question}\nLabel:"


def summarize_context_point(
    *,
    requested_tokens: int,
    actual_prompt_tokens: list[int],
    ttft_samples_ms: list[float],
    tpot_samples_ms: list[float],
    model_bytes: int,
    kv_bytes_per_token: int,
    bandwidth_gbps: float,
) -> dict[str, Any]:
    """Aggregate TTFT, TPOT, MBU, KV size, and theoretical TPOT for one prompt length."""
    eff_prompt = (
        round(statistics.median(actual_prompt_tokens)) if actual_prompt_tokens else requested_tokens
    )
    kv_bytes_total = int(kv_bytes_per_token) * int(eff_prompt)
    total_read_bytes = int(model_bytes) + kv_bytes_total
    pred_tpot = predict_tpot_with_kv_ms(model_bytes, kv_bytes_per_token, eff_prompt, bandwidth_gbps)

    med_ttft = statistics.median(ttft_samples_ms) if ttft_samples_ms else None
    p95_ttft = (
        sorted(ttft_samples_ms)[
            min(int(len(ttft_samples_ms) * _PERCENTILE_P95), len(ttft_samples_ms) - 1)
        ]
        if ttft_samples_ms
        else None
    )
    med_tpot = statistics.median(tpot_samples_ms) if tpot_samples_ms else None
    p95_tpot = (
        sorted(tpot_samples_ms)[
            min(int(len(tpot_samples_ms) * _PERCENTILE_P95), len(tpot_samples_ms) - 1)
        ]
        if tpot_samples_ms
        else None
    )
    mbu_with_kv = compute_mbu(total_read_bytes, med_tpot, bandwidth_gbps)

    return {
        "requested_prompt_tokens": int(requested_tokens),
        "effective_prompt_tokens": int(eff_prompt),
        "repeats": len(tpot_samples_ms) or len(ttft_samples_ms),
        "kv_cache_bytes": kv_bytes_total,
        "kv_cache_mb": round(kv_bytes_total / (1024 * 1024), 3),
        "kv_share_of_read_pct": round((kv_bytes_total / max(total_read_bytes, 1)) * 100.0, 2),
        "predicted_tpot_ms": round(pred_tpot, 4),
        "median_ttft_ms": round(med_ttft, 3) if med_ttft is not None else None,
        "p95_ttft_ms": round(p95_ttft, 3) if p95_ttft is not None else None,
        "median_tpot_ms": round(med_tpot, 4) if med_tpot is not None else None,
        "p95_tpot_ms": round(p95_tpot, 4) if p95_tpot is not None else None,
        "mbu_including_kv": round(mbu_with_kv, 4) if mbu_with_kv is not None else None,
    }


def fit_tpot_linear_scaling(
    points: list[dict[str, Any]],
    *,
    kv_bytes_per_token: int | float,
    bandwidth_gbps: float,
) -> dict[str, Any]:
    """Fit `TPOT = a + b * context_len` and compare slope to KV memory-bandwidth theory."""
    valid = [p for p in points if p.get("median_tpot_ms") is not None]
    theo_slope = (
        (float(kv_bytes_per_token) / (bandwidth_gbps * _BYTES_PER_GB_DECIMAL)) * 1000.0
        if bandwidth_gbps > 0
        else 0.0
    )
    if len(valid) < 2:  # noqa: PLR2004
        return {
            "intercept_ms": None,
            "slope_ms_per_token": None,
            "slope_ms_per_1k_tokens": None,
            "theoretical_slope_ms_per_token": round(theo_slope, 8),
            "theoretical_slope_ms_per_1k_tokens": round(theo_slope * 1000.0, 4),
            "r_squared": None,
            "p_value": None,
        }

    from scipy import stats  # noqa: PLC0415

    xs = [float(p["effective_prompt_tokens"]) for p in valid]
    ys = [float(p["median_tpot_ms"]) for p in valid]
    reg = stats.linregress(xs, ys)
    slope = float(reg.slope)
    intercept = float(reg.intercept)
    r2 = float(reg.rvalue**2)
    return {
        "intercept_ms": round(intercept, 4),
        "slope_ms_per_token": round(slope, 8),
        "slope_ms_per_1k_tokens": round(slope * 1000.0, 4),
        "theoretical_slope_ms_per_token": round(theo_slope, 8),
        "theoretical_slope_ms_per_1k_tokens": round(theo_slope * 1000.0, 4),
        "r_squared": round(r2, 4),
        "p_value": round(float(reg.pvalue), 6),
    }


def classify_prompt_bucket(
    n_prompt_tokens: int | float | None,
    buckets: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, float | None]:
    """Assign a request's prompt length to its configured SLO bucket `(name, max_p95_tpot_ms)`."""
    cfg = buckets or DEFAULT_CONTEXT_BUCKETS
    tok = max(0, int(n_prompt_tokens)) if n_prompt_tokens is not None else 0

    ordered = sorted(
        cfg.items(),
        key=lambda kv: (
            float("inf") if kv[1].get("max_tokens") is None else int(kv[1]["max_tokens"])
        ),
    )
    for name, spec in ordered:
        limit = spec.get("max_tokens")
        if limit is None or tok <= int(limit):
            thresh = spec.get("max_p95_tpot_ms")
            return name, float(thresh) if thresh is not None else None
    last_name, last_spec = ordered[-1]
    thresh = last_spec.get("max_p95_tpot_ms")
    return last_name, float(thresh) if thresh is not None else None


def compute_scaling_by_prompt_length(
    rows: list[dict[str, Any]],
    *,
    buckets: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Prepare per-request scatter points and per-bucket p50/p95 stats for dashboard charts."""
    scatter: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, list[float]]] = {}

    for row in rows:
        prompt_tok = row.get("n_prompt_tokens")
        if prompt_tok is None:
            prompt_tok = row.get("input_tokens")
        if prompt_tok is None:
            continue
        tok_int = int(prompt_tok)
        ttft = row.get("ttft_ms")
        tpot = row.get("tpot_ms")
        bucket_name, _ = classify_prompt_bucket(tok_int, buckets)
        backend = str(row.get("backend") or row.get("route") or "unknown")

        if ttft is not None or tpot is not None:
            scatter.append(
                {
                    "n_prompt_tokens": tok_int,
                    "bucket": bucket_name,
                    "backend": backend,
                    "ttft_ms": float(ttft) if ttft is not None else None,
                    "tpot_ms": float(tpot) if tpot is not None else None,
                }
            )
        bucket_acc = grouped.setdefault(bucket_name, {"ttft": [], "tpot": []})
        if ttft is not None:
            bucket_acc["ttft"].append(float(ttft))
        if tpot is not None:
            bucket_acc["tpot"].append(float(tpot))

    bucket_rows: list[dict[str, Any]] = []
    for bucket_name, vals in grouped.items():
        ttfts = sorted(vals["ttft"])
        tpots = sorted(vals["tpot"])
        bucket_rows.append(
            {
                "bucket": bucket_name,
                "samples": max(len(ttfts), len(tpots)),
                "p50_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else None,
                "p95_ttft_ms": (
                    round(ttfts[min(int(len(ttfts) * _PERCENTILE_P95), len(ttfts) - 1)], 2)
                    if ttfts
                    else None
                ),
                "p50_tpot_ms": round(statistics.median(tpots), 2) if tpots else None,
                "p95_tpot_ms": (
                    round(tpots[min(int(len(tpots) * _PERCENTILE_P95), len(tpots) - 1)], 2)
                    if tpots
                    else None
                ),
            }
        )
    return {"scatter": scatter, "buckets": bucket_rows}


def plot_context_scaling_chart(
    points: list[dict[str, Any]],
    fit: dict[str, Any],
    crossover_len: float | None,
    out_path: str | Path,
    *,
    is_dry_run: bool = False,
) -> Path:
    """Save 2-panel chart comparing TPOT & TTFT growth against prompt context length."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")  # noqa: S108
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    xs = [p["effective_prompt_tokens"] for p in points]
    meas_tpot = [p["median_tpot_ms"] for p in points if p["median_tpot_ms"] is not None]
    xs_tpot = [p["effective_prompt_tokens"] for p in points if p["median_tpot_ms"] is not None]
    pred_tpot = [p["predicted_tpot_ms"] for p in points]
    meas_ttft = [p["median_ttft_ms"] for p in points if p["median_ttft_ms"] is not None]
    xs_ttft = [p["effective_prompt_tokens"] for p in points if p["median_ttft_ms"] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axes[0].plot(xs, pred_tpot, "--", color="#E45756", label="Theory: (W + KV*L)/BW")
    if xs_tpot and meas_tpot:
        axes[0].plot(xs_tpot, meas_tpot, "o-", color="#4C78A8", label="Measured Median TPOT")
    if fit.get("slope_ms_per_token") is not None and xs_tpot:
        a = float(fit["intercept_ms"])
        b = float(fit["slope_ms_per_token"])
        fit_y = [a + b * x for x in xs_tpot]
        axes[0].plot(
            xs_tpot,
            fit_y,
            ":",
            color="#54A24B",
            label=f"OLS fit (+{fit['slope_ms_per_1k_tokens']:.2f} ms/1k tok)",
        )
    axes[0].set_xlabel("Prompt Length (tokens)")
    axes[0].set_ylabel("Decode TPOT (ms)")
    axes[0].set_title("Decode TPOT vs Context Length (Bandwidth Growth)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    if xs_ttft and meas_ttft:
        axes[1].plot(xs_ttft, meas_ttft, "s-", color="#F58518", label="Median Prefill TTFT")
    axes[1].set_xlabel("Prompt Length (tokens)")
    axes[1].set_ylabel("Prefill TTFT (ms)")
    axes[1].set_title("Prefill TTFT vs Context Length")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    banner = "DRY-RUN PIPELINE VALIDATION" if is_dry_run else "Measured llama.cpp Context Scaling"
    crossover_txt = f" | KV==Weights L*={int(crossover_len):,} tok" if crossover_len else ""
    fig.suptitle(f"{banner}{crossover_txt}", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target
