"""Pure analytics for separated TTFT, TPOT, and stacked latency-budget breakdown."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(int(len(sorted_vals) * pct), len(sorted_vals) - 1)
    return float(sorted_vals[idx])


def compute_backend_ttft_tpot_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate p50/p95 TTFT, TPOT, and total latency separately per backend."""
    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"ttft": [], "tpot": [], "total": [], "all": []}
    )
    for row in rows:
        backend = str(row.get("backend") or row.get("route") or "unknown")
        grouped[backend]["all"].append(1.0)
        ttft = row.get("ttft_ms")
        if ttft is not None and float(ttft) >= 0:
            grouped[backend]["ttft"].append(float(ttft))
        tpot = row.get("tpot_ms")
        if tpot is not None and float(tpot) >= 0:
            grouped[backend]["tpot"].append(float(tpot))
        tot = row.get("total_ms") if row.get("total_ms") is not None else row.get("latency_ms")
        if tot is not None and float(tot) >= 0:
            grouped[backend]["total"].append(float(tot))

    summary: list[dict[str, Any]] = []
    for backend in sorted(grouped):
        ttfts = sorted(grouped[backend]["ttft"])
        tpots = sorted(grouped[backend]["tpot"])
        totals = sorted(grouped[backend]["total"])
        summary.append(
            {
                "backend": backend,
                "count": len(grouped[backend]["all"]),
                "ttft_samples": len(ttfts),
                "tpot_samples": len(tpots),
                "p50_ttft_ms": _percentile(ttfts, 0.50),
                "p95_ttft_ms": _percentile(ttfts, 0.95),
                "p50_tpot_ms": _percentile(tpots, 0.50),
                "p95_tpot_ms": _percentile(tpots, 0.95),
                "p50_total_ms": _percentile(totals, 0.50),
                "p95_total_ms": _percentile(totals, 0.95),
            }
        )
    return summary


def compute_latency_budget_breakdown(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decompose `total ≈ TTFT + (n_tokens - 1) * TPOT` per backend (median values)."""
    by_backend: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for row in rows:
        ttft = row.get("ttft_ms")
        tpot = row.get("tpot_ms")
        out_toks = row.get("output_tokens")
        if out_toks is None:
            out_toks = row.get("n_output_tokens")
        tot = row.get("total_ms") if row.get("total_ms") is not None else row.get("latency_ms")
        if ttft is None or tot is None or out_toks is None:
            continue
        prefill_ms = max(float(ttft), 0.0)
        decode_ms = (
            max(int(out_toks) - 1, 0) * float(tpot)
            if tpot is not None and int(out_toks) > 1
            else 0.0
        )
        overhead_ms = max(float(tot) - (prefill_ms + decode_ms), 0.0)
        backend = str(row.get("backend") or row.get("route") or "unknown")
        by_backend[backend].append((prefill_ms, decode_ms, overhead_ms))

    budget: list[dict[str, Any]] = []
    for backend in sorted(by_backend):
        items = by_backend[backend]
        prefills = sorted(x[0] for x in items)
        decodes = sorted(x[1] for x in items)
        overheads = sorted(x[2] for x in items)
        p50_pre = _percentile(prefills, 0.50) or 0.0
        p50_dec = _percentile(decodes, 0.50) or 0.0
        p50_ovh = _percentile(overheads, 0.50) or 0.0
        budget.append(
            {
                "backend": backend,
                "prefill_ttft_ms": round(p50_pre, 3),
                "decode_tokens_tpot_ms": round(p50_dec, 3),
                "overhead_ms": round(p50_ovh, 3),
                "reconstructed_total_ms": round(p50_pre + p50_dec + p50_ovh, 3),
                "samples": len(items),
            }
        )
    return budget
