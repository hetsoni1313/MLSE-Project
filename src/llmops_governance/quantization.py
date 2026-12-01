"""Statistical evaluation and tradeoff metrics for quantized GGUF models."""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
from evaluation.metrics import compute_accuracy, compute_invalid_rate, compute_macro_f1
from scipy import stats

from llmops_governance.core.constants import BANKING77_LABEL_SET
from llmops_governance.hardware import compute_mbu

_BYTES_PER_GB_DECIMAL = 1e9
_EXACT_MCNEMAR_LIMIT = 25
_Z_95 = 1.959963984540054


def wilson_confidence_interval(
    correct: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p_hat = correct / total
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)) if confidence != 0.95 else _Z_95  # noqa: PLR2004
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))) / denom
    return max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4))


def bootstrap_accuracy_ci(
    correct_flags: list[bool],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap CI for accuracy."""
    if not correct_flags:
        return 0.0, 0.0
    arr = np.asarray(correct_flags, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return round(float(low), 4), round(float(high), 4)


def bootstrap_accuracy_delta_ci(
    baseline_correct: list[bool],
    candidate_correct: list[bool],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for accuracy delta (candidate - baseline)."""
    if not baseline_correct or len(baseline_correct) != len(candidate_correct):
        return 0.0, 0.0
    a = np.asarray(baseline_correct, dtype=np.float64)
    b = np.asarray(candidate_correct, dtype=np.float64)
    diffs = b - a
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return round(float(low), 4), round(float(high), 4)


def mcnemar_test(
    flags_a: list[bool],
    flags_b: list[bool],
) -> dict[str, Any]:
    """Run paired McNemar significance test comparing two models on identical examples.

    Uses exact two-sided binomial test when discordant pairs `b + c <= 25`,
    and Edwards' continuity-corrected chi-squared test otherwise.
    """
    if len(flags_a) != len(flags_b):
        raise ValueError("Paired lists must have equal length for McNemar test")

    n01 = sum(1 for a, b in zip(flags_a, flags_b, strict=True) if (not a) and b)
    n10 = sum(1 for a, b in zip(flags_a, flags_b, strict=True) if a and (not b))
    discordant = n01 + n10

    if discordant == 0:
        return {
            "n01_a_wrong_b_right": 0,
            "n10_a_right_b_wrong": 0,
            "discordant_pairs": 0,
            "method": "exact_binomial",
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_at_0_05": False,
        }

    if discordant <= _EXACT_MCNEMAR_LIMIT:
        res = stats.binomtest(k=min(n01, n10), n=discordant, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
        return {
            "n01_a_wrong_b_right": n01,
            "n10_a_right_b_wrong": n10,
            "discordant_pairs": discordant,
            "method": "exact_binomial",
            "statistic": float(min(n01, n10)),
            "p_value": round(p_val, 6),
            "significant_at_0_05": p_val < 0.05,  # noqa: PLR2004
        }

    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / discordant
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {
        "n01_a_wrong_b_right": n01,
        "n10_a_right_b_wrong": n10,
        "discordant_pairs": discordant,
        "method": "chi2_continuity_corrected",
        "statistic": round(chi2, 4),
        "p_value": round(p_val, 6),
        "significant_at_0_05": p_val < 0.05,  # noqa: PLR2004
    }


def evaluate_variant_predictions(
    *,
    variant: str,
    model_path: str,
    model_bytes: int,
    records: list[dict[str, Any]],
    bandwidth_gbps: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute accuracy, F1, CIs, TPOT, MBU, tok/s, and efficiency ratios for one variant."""
    preds = [str(r["prediction"]) for r in records]
    gt = [str(r["ground_truth"]) for r in records]
    flags = [p == g for p, g in zip(preds, gt, strict=True)]
    n = len(flags)
    k = sum(flags)

    acc = compute_accuracy(preds, gt)
    macro_f1 = compute_macro_f1(preds, gt)
    invalid_rate = compute_invalid_rate(preds, BANKING77_LABEL_SET)
    wilson_lo, wilson_hi = wilson_confidence_interval(k, n)
    boot_lo, boot_hi = bootstrap_accuracy_ci(flags, seed=seed)

    tpots = [float(r["tpot_ms"]) for r in records if r.get("tpot_ms") is not None]
    totals = [float(r["total_ms"]) for r in records if r.get("total_ms") is not None]
    tps_vals = [
        float(r["tokens_per_second"]) for r in records if r.get("tokens_per_second") is not None
    ]

    median_tpot = statistics.median(tpots) if tpots else None
    mean_latency = statistics.mean(totals) if totals else None
    mean_tps = statistics.mean(tps_vals) if tps_vals else None
    mbu = compute_mbu(model_bytes, median_tpot, bandwidth_gbps)

    model_gb = model_bytes / _BYTES_PER_GB_DECIMAL
    acc_per_gb = (acc / model_gb) if model_gb > 0 else None
    acc_per_ms = (acc / median_tpot) if (median_tpot and median_tpot > 0) else None

    return {
        "variant": variant,
        "status": "completed",
        "model_path": model_path,
        "model_bytes": model_bytes,
        "model_gb": round(model_gb, 4),
        "n_samples": n,
        "correct_count": k,
        "accuracy": round(acc, 4),
        "wilson_ci_95": [wilson_lo, wilson_hi],
        "bootstrap_ci_95": [boot_lo, boot_hi],
        "macro_f1": round(macro_f1, 4),
        "invalid_rate": round(invalid_rate, 4),
        "median_tpot_ms": round(median_tpot, 3) if median_tpot is not None else None,
        "mean_latency_ms": round(mean_latency, 2) if mean_latency is not None else None,
        "tokens_per_second": round(mean_tps, 2) if mean_tps is not None else None,
        "mbu": round(mbu, 4) if mbu is not None else None,
        "accuracy_per_gb": round(acc_per_gb, 4) if acc_per_gb is not None else None,
        "accuracy_per_ms": round(acc_per_ms, 4) if acc_per_ms is not None else None,
        "_correct_flags": flags,
    }


def compute_pairwise_and_headline(
    variant_summaries: list[dict[str, Any]],
    baseline_name: str = "F16",
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Compute pairwise McNemar tests + single headline tradeoff statement."""
    completed = [v for v in variant_summaries if v.get("status") == "completed"]
    pairwise: dict[str, Any] = {}

    for i in range(len(completed)):
        for j in range(i + 1, len(completed)):
            a, b = completed[i], completed[j]
            flags_a = a["_correct_flags"]
            flags_b = b["_correct_flags"]
            pair_key = f"{a['variant']}_vs_{b['variant']}"
            delta_lo, delta_hi = bootstrap_accuracy_delta_ci(flags_a, flags_b, seed=seed)
            pairwise[pair_key] = {
                **mcnemar_test(flags_a, flags_b),
                "accuracy_delta": round(b["accuracy"] - a["accuracy"], 4),
                "delta_ci_95": [delta_lo, delta_hi],
            }

    baseline = next(
        (v for v in completed if v["variant"].upper() == baseline_name.upper()),
        completed[0] if completed else None,
    )
    target = next(
        (v for v in completed if v["variant"].upper() == "Q4_K_M"),
        completed[-1] if completed else None,
    )

    if baseline and target and baseline is not target:
        size_ratio = baseline["model_bytes"] / max(target["model_bytes"], 1)
        speed_ratio = (
            baseline["median_tpot_ms"] / target["median_tpot_ms"]
            if (baseline.get("median_tpot_ms") and target.get("median_tpot_ms"))
            else None
        )
        delta_pp = (target["accuracy"] - baseline["accuracy"]) * 100.0
        d_lo, d_hi = bootstrap_accuracy_delta_ci(
            baseline["_correct_flags"], target["_correct_flags"], seed=seed
        )
        mc = mcnemar_test(baseline["_correct_flags"], target["_correct_flags"])
        speed_txt = f"{speed_ratio:.2f}x faster" if speed_ratio else "speed N/A"
        headline = (
            f"{target['variant']} (vs {baseline['variant']}): {size_ratio:.2f}x smaller, "
            f"{speed_txt}, accuracy delta {delta_pp:+.2f} pp "
            f"(95% CI [{d_lo * 100:+.2f}, {d_hi * 100:+.2f}] pp, McNemar p={mc['p_value']:.4f})"
        )
    elif completed:
        only = completed[0]
        headline = (
            f"{only['variant']}: accuracy {only['accuracy'] * 100:.2f}% "
            f"(95% CI [{only['wilson_ci_95'][0] * 100:.1f}%, "
            f"{only['wilson_ci_95'][1] * 100:.1f}%]); comparison baseline missing."
        )
    else:
        headline = "No quantization variants completed."

    # Strip internal `_correct_flags` before JSON serialization
    cleaned = [{k: val for k, val in v.items() if k != "_correct_flags"} for v in variant_summaries]
    return cleaned, pairwise, headline


def render_quantization_markdown_table(variants: list[dict[str, Any]]) -> str:
    """Render quantization tradeoff summary table in GitHub-flavored Markdown."""
    lines = [
        "| Variant | Size (GB) | Accuracy | 95% CI (Wilson) | Macro-F1 | Invalid | "
        "TPOT (ms) | MBU | Tok/s | Acc/GB | Acc/ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in variants:
        if v.get("status") != "completed":
            lines.append(f"| {v['variant']} | — | MISSING | — | — | — | — | — | — | — | — |")
            continue
        ci = v["wilson_ci_95"]
        tpot_s = f"{v['median_tpot_ms']:.2f}" if v.get("median_tpot_ms") is not None else "N/A"
        mbu_s = f"{v['mbu'] * 100:.1f}%" if v.get("mbu") is not None else "N/A"
        tps_s = f"{v['tokens_per_second']:.1f}" if v.get("tokens_per_second") is not None else "N/A"
        apg_s = f"{v['accuracy_per_gb']:.3f}" if v.get("accuracy_per_gb") is not None else "N/A"
        apm_s = f"{v['accuracy_per_ms']:.4f}" if v.get("accuracy_per_ms") is not None else "N/A"
        lines.append(
            f"| {v['variant']} | {v['model_gb']:.3f} | {v['accuracy'] * 100:.2f}% | "
            f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%] | {v['macro_f1']:.4f} | "
            f"{v['invalid_rate'] * 100:.1f}% | {tpot_s} | {mbu_s} | {tps_s} | "
            f"{apg_s} | {apm_s} |"
        )
    return "\n".join(lines)
