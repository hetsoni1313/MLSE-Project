"""Roofline & bandwidth efficiency analytics for quantized GGUF decode."""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmops_governance.hardware import (
    compute_achieved_bandwidth_gbps,
    compute_mbu,
    compute_predicted_tpot_ms,
    get_model_bytes,
)

_BYTES_PER_GB_DECIMAL = 1e9
_PERCENTILE_P95 = 0.95
_SIGNIFICANT_GAP_PCT = 10.0

# Approximate reference sizes (bytes) for Qwen2.5-1.5B-Instruct variants, used only in dry-run mode
DEFAULT_VARIANT_BYTES_ESTIMATES: dict[str, int] = {
    "F16": 3_090_000_000,
    "Q8_0": 1_650_000_000,
    "Q4_K_M": 986_000_000,
    "Q4_0": 935_000_000,
}


@dataclass
class VariantRooflineMetrics:
    """Computed roofline metrics for a single quantization variant."""

    variant: str
    model_path: str
    model_bytes: int
    predicted_tpot_ms: float | None
    mean_tpot_ms: float | None
    median_tpot_ms: float | None
    p95_tpot_ms: float | None
    std_tpot_ms: float | None
    achieved_bandwidth_gbps: float | None
    mbu: float | None
    predicted_speedup: float | None = None
    measured_speedup: float | None = None
    speedup_gap_pct: float | None = None
    repeats: int = 0
    warmup: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to JSON-compatible dict."""
        return {
            "variant": self.variant,
            "model_path": self.model_path,
            "model_bytes": self.model_bytes,
            "model_gb": round(self.model_bytes / _BYTES_PER_GB_DECIMAL, 4),
            "predicted_tpot_ms": _round_opt(self.predicted_tpot_ms, 4),
            "mean_tpot_ms": _round_opt(self.mean_tpot_ms, 4),
            "median_tpot_ms": _round_opt(self.median_tpot_ms, 4),
            "p95_tpot_ms": _round_opt(self.p95_tpot_ms, 4),
            "std_tpot_ms": _round_opt(self.std_tpot_ms, 4),
            "achieved_bandwidth_gbps": _round_opt(self.achieved_bandwidth_gbps, 3),
            "mbu": _round_opt(self.mbu, 4),
            "predicted_speedup": _round_opt(self.predicted_speedup, 3),
            "measured_speedup": _round_opt(self.measured_speedup, 3),
            "speedup_gap_pct": _round_opt(self.speedup_gap_pct, 2),
            "repeats": self.repeats,
            "warmup": self.warmup,
        }


def _round_opt(val: float | None, digits: int) -> float | None:
    return round(val, digits) if val is not None else None


def resolve_model_spec(spec: str, model_dir: str | Path | None = None) -> tuple[str, Path]:
    """Resolve a model path or quantization label (e.g. `F16`, `Q8_0`, `Q4_K_M`) to a GGUF file."""
    candidate = Path(spec).expanduser()
    if candidate.exists() and candidate.is_file():
        return _infer_variant_label(candidate.stem), candidate

    default_dir = os.getenv("MODEL_CACHE_DIR") or os.path.expanduser(
        "~/.cache/llmops-governance/models"
    )
    cache_dir = Path(model_dir or default_dir)
    norm = spec.strip().lower()
    if cache_dir.exists():
        for gguf in sorted(cache_dir.glob("*.gguf")):
            stem_lower = gguf.stem.lower()
            if norm in stem_lower or (norm == "f16" and "q" not in stem_lower.split("-")[-1]):
                return spec.upper(), gguf

    expected = cache_dir / f"qwen2.5-1.5b-instruct-{norm}.gguf"
    return spec.upper(), expected


def _infer_variant_label(stem: str) -> str:
    lower = stem.lower()
    for tag in ("q4_k_m", "q4_0", "q5_k_m", "q8_0", "f16", "fp16"):
        if tag in lower:
            return "F16" if tag == "fp16" else tag.upper()
    return stem


def compute_tpot_summary(samples_ms: list[float]) -> dict[str, float | None]:
    """Compute mean, median, p95, and sample std of measured TPOT samples."""
    valid = [float(x) for x in samples_ms if x is not None and x > 0]
    if not valid:
        return {"mean": None, "median": None, "p95": None, "std": None}
    sorted_vals = sorted(valid)
    p95_idx = min(int(len(sorted_vals) * _PERCENTILE_P95), len(sorted_vals) - 1)
    return {
        "mean": statistics.mean(sorted_vals),
        "median": statistics.median(sorted_vals),
        "p95": sorted_vals[p95_idx],
        "std": statistics.stdev(sorted_vals) if len(sorted_vals) > 1 else 0.0,
    }


def build_variant_metrics(
    *,
    variant: str,
    model_path: str | Path,
    tpot_samples_ms: list[float],
    bandwidth_gbps: float,
    model_bytes: int | None = None,
    warmup: int = 0,
) -> VariantRooflineMetrics:
    """Compute roofline telemetry for a single variant from measured TPOT samples."""
    actual_bytes = model_bytes if model_bytes is not None else get_model_bytes(model_path)
    stats = compute_tpot_summary(tpot_samples_ms)
    median_tpot = stats["median"]
    predicted_tpot = compute_predicted_tpot_ms(actual_bytes, bandwidth_gbps)
    achieved_bw = compute_achieved_bandwidth_gbps(actual_bytes, median_tpot)
    mbu = compute_mbu(actual_bytes, median_tpot, bandwidth_gbps)

    return VariantRooflineMetrics(
        variant=variant,
        model_path=str(model_path),
        model_bytes=actual_bytes,
        predicted_tpot_ms=predicted_tpot,
        mean_tpot_ms=stats["mean"],
        median_tpot_ms=median_tpot,
        p95_tpot_ms=stats["p95"],
        std_tpot_ms=stats["std"],
        achieved_bandwidth_gbps=achieved_bw,
        mbu=mbu,
        repeats=len(tpot_samples_ms),
        warmup=warmup,
    )


def compute_speedups_and_verdict(
    variants: list[VariantRooflineMetrics],
    baseline_name: str | None = None,
) -> tuple[list[VariantRooflineMetrics], str, str]:
    """Compute predicted vs measured speedups vs baseline and emit verdict."""
    if not variants:
        return variants, "No variants benchmarked.", ""

    baseline = _select_baseline(variants, baseline_name)
    base_bytes = baseline.model_bytes
    base_tpot = baseline.median_tpot_ms

    for item in variants:
        if item.model_bytes > 0:
            item.predicted_speedup = base_bytes / item.model_bytes
        if base_tpot and item.median_tpot_ms and item.median_tpot_ms > 0:
            item.measured_speedup = base_tpot / item.median_tpot_ms
        if item.predicted_speedup and item.measured_speedup:
            item.speedup_gap_pct = (
                (item.predicted_speedup - item.measured_speedup) / item.predicted_speedup
            ) * 100.0

    # Pick primary quantized target for verdict (prefer Q4_K_M if available, else last variant)
    target = next((v for v in variants if v.variant.upper() == "Q4_K_M"), variants[-1])
    pred_sp = target.predicted_speedup or 0.0
    meas_sp = target.measured_speedup or 0.0
    gap = target.speedup_gap_pct or 0.0

    verdict = (
        f"{target.variant} predicted speedup {pred_sp:.2f}x vs measured {meas_sp:.2f}x "
        f"(vs {baseline.variant}, gap {gap:+.1f}%)"
    )
    explanation = _explain_speedup_gap(target, baseline, gap)
    return variants, verdict, explanation


def _select_baseline(
    variants: list[VariantRooflineMetrics],
    baseline_name: str | None,
) -> VariantRooflineMetrics:
    if baseline_name:
        target = baseline_name.strip().upper()
        for v in variants:
            if v.variant.upper() == target:
                return v
    for default_name in ("F16", "Q8_0"):
        for v in variants:
            if v.variant.upper() == default_name:
                return v
    return variants[0]


def _explain_speedup_gap(
    target: VariantRooflineMetrics,
    baseline: VariantRooflineMetrics,
    gap_pct: float,
) -> str:
    if target.variant == baseline.variant:
        return "Target equals baseline; speedup is 1.00x by definition."
    if abs(gap_pct) <= _SIGNIFICANT_GAP_PCT:
        return (
            f"Measured speedup tracks pure weight-byte reduction within {abs(gap_pct):.1f}%, "
            "confirming decode latency is primarily memory-bandwidth-bound at batch size 1."
        )
    if gap_pct > _SIGNIFICANT_GAP_PCT:
        return (
            f"Measured speedup falls {gap_pct:.1f}% short of byte-size scaling because quantized "
            "block unpacking/dequantization adds integer/SIMD ALU instructions per weight block, "
            "fixed kernel launch/sampling overheads do not shrink with weights at batch size 1, "
            "and CPU/Metal cache-line effects attenuate linear bandwidth scaling."
        )
    return (
        f"Measured speedup exceeds weight-ratio prediction by {abs(gap_pct):.1f}%, likely because "
        f"{target.variant} fits better inside SoC/L2/SLC caches or reduces DRAM page thrashing "
        f"compared to {baseline.variant}."
    )


def render_markdown_table(variants: list[VariantRooflineMetrics]) -> str:
    """Format roofline metrics as a GitHub-flavored Markdown table."""
    lines = [
        "| Variant | Model (GB) | Pred TPOT (ms) | Median TPOT (ms) | Mean±Std (ms) | "
        "p95 TPOT (ms) | Achieved BW (GB/s) | MBU | Pred Speedup | Meas Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in variants:
        gb = v.model_bytes / _BYTES_PER_GB_DECIMAL
        pred_t = f"{v.predicted_tpot_ms:.2f}" if v.predicted_tpot_ms is not None else "N/A"
        med_t = f"{v.median_tpot_ms:.2f}" if v.median_tpot_ms is not None else "N/A"
        mean_std = (
            f"{v.mean_tpot_ms:.2f} ± {(v.std_tpot_ms or 0.0):.2f}"
            if v.mean_tpot_ms is not None
            else "N/A"
        )
        p95_t = f"{v.p95_tpot_ms:.2f}" if v.p95_tpot_ms is not None else "N/A"
        bw = f"{v.achieved_bandwidth_gbps:.2f}" if v.achieved_bandwidth_gbps is not None else "N/A"
        mbu_str = f"{v.mbu * 100:.1f}%" if v.mbu is not None else "N/A"
        p_sp = f"{v.predicted_speedup:.2f}x" if v.predicted_speedup is not None else "N/A"
        m_sp = f"{v.measured_speedup:.2f}x" if v.measured_speedup is not None else "N/A"
        lines.append(
            f"| {v.variant} | {gb:.3f} | {pred_t} | {med_t} | {mean_std} | "
            f"{p95_t} | {bw} | {mbu_str} | {p_sp} | {m_sp} |"
        )
    return "\n".join(lines)


def plot_roofline_chart(
    variants: list[VariantRooflineMetrics],
    bandwidth_gbps: float,
    output_path: str | Path,
    *,
    is_dry_run: bool = False,
) -> Path:
    """Plot measured TPOT vs model_bytes against ideal `bytes / bandwidth` roofline."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")  # noqa: S108
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    valid = [v for v in variants if v.median_tpot_ms is not None and v.model_bytes > 0]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)

    if valid:
        x_gb = [v.model_bytes / _BYTES_PER_GB_DECIMAL for v in valid]
        y_ms = [v.median_tpot_ms or 0.0 for v in valid]
        y_err = [v.std_tpot_ms or 0.0 for v in valid]

        max_gb = max(x_gb) * 1.15
        line_x = [0.0, max_gb]
        # Ideal TPOT(ms) = (gb * 1e9) / (bandwidth_gbps * 1e9) * 1000 = gb / bandwidth_gbps * 1000
        line_y = [(g / bandwidth_gbps) * 1000.0 for g in line_x]

        ax.plot(
            line_x,
            line_y,
            "--",
            color="#2b6cb0",
            linewidth=2.0,
            label=f"Ideal Roofline ({bandwidth_gbps:.1f} GB/s)",
        )
        ax.errorbar(
            x_gb,
            y_ms,
            yerr=y_err,
            fmt="o",
            color="#dd6b20",
            ecolor="#a0aec0",
            elinewidth=1.5,
            capsize=4,
            markersize=8,
            label="Measured Median TPOT (±1 std)",
        )
        for v, gx, gy in zip(valid, x_gb, y_ms, strict=True):
            mbu_pct = f" ({v.mbu * 100:.0f}% MBU)" if v.mbu is not None else ""
            ax.annotate(
                f"{v.variant}{mbu_pct}",
                (gx, gy),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=9,
            )

    title = "Decode Roofline: TPOT vs Model Weight Bytes"
    if is_dry_run:
        title += " [DRY-RUN MOCK TRANSPORT]"
    ax.set_title(title)
    ax.set_xlabel("Model Weight Size (GB, ≈ bytes read/token)")
    ax.set_ylabel("TPOT (ms / output token)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def load_latest_roofline_report(
    results_dir: str | Path,
    *,
    include_dry_run: bool = False,
) -> dict[str, Any] | None:
    """Load the newest roofline report JSON from `results_dir`.

    Never silently returns dry-run results unless `include_dry_run=True`.
    """
    base = Path(results_dir)
    if not base.exists():
        return None
    candidates = sorted(base.glob("roofline_*.json"), reverse=True)
    for path in candidates:
        try:
            with path.open() as fh:
                payload: dict[str, Any] = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("is_dry_run") and not include_dry_run:
            continue
        payload["_source_path"] = str(path)
        return payload
    return None
