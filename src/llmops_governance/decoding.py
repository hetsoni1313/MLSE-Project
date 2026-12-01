"""Decoding strategy analytics and accuracy-vs-diversity benchmarking helpers."""

from __future__ import annotations

import math
import os
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.metrics import compute_accuracy, compute_invalid_rate

from llmops_governance.core.constants import BANKING77_LABEL_SET


@dataclass
class DecodingCondition:
    """Single decoding configuration sweep point."""

    name: str
    strategy: str  # greedy | top_k | top_p
    temperature: float
    top_k: int
    top_p: float
    seeds: list[int]


def default_decoding_sweep(seeds: list[int] | None = None) -> list[DecodingCondition]:
    """Return standard Banking77 sweep covering greedy, top_k, top_p, and temperature."""
    stoch_seeds = seeds if seeds and len(seeds) >= 3 else [42, 43, 44]  # noqa: PLR2004
    return [
        DecodingCondition("greedy_t0.0", "greedy", 0.0, 1, 1.0, stoch_seeds),
        DecodingCondition("top_k_5_t0.5", "top_k", 0.5, 5, 1.0, stoch_seeds),
        DecodingCondition("top_k_20_t0.5", "top_k", 0.5, 20, 1.0, stoch_seeds),
        DecodingCondition("top_k_40_t0.5", "top_k", 0.5, 40, 1.0, stoch_seeds),
        DecodingCondition("top_p_0.80_t0.5", "top_p", 0.5, 0, 0.80, stoch_seeds),
        DecodingCondition("top_p_0.95_t0.5", "top_p", 0.5, 0, 0.95, stoch_seeds),
        DecodingCondition("temp_0.2_top_p1.0", "top_p", 0.2, 0, 1.0, stoch_seeds),
        DecodingCondition("temp_0.7_top_p1.0", "top_p", 0.7, 0, 1.0, stoch_seeds),
        DecodingCondition("temp_1.0_top_p1.0", "top_p", 1.0, 0, 1.0, stoch_seeds),
    ]


def compute_shannon_entropy(labels: list[str]) -> float:
    """Compute Shannon entropy H = -sum(p * log2(p)) in bits for a prompt's seed outputs."""
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def summarize_condition_runs(
    condition: DecodingCondition,
    runs_by_seed: dict[int, list[dict[str, Any]]],
    ground_truth: list[str],
) -> dict[str, Any]:
    """Compute across-seed accuracy mean±std, invalid rate, diversity, and latency."""
    seed_accuracies: list[float] = []
    seed_invalid_rates: list[float] = []
    all_latencies: list[float] = []
    all_tpots: list[float] = []

    ordered_seeds = sorted(runs_by_seed)
    n_prompts = len(ground_truth)

    for seed in ordered_seeds:
        rows = runs_by_seed[seed]
        preds = [str(r.get("prediction", "")) for r in rows]
        seed_accuracies.append(compute_accuracy(preds, ground_truth))
        seed_invalid_rates.append(compute_invalid_rate(preds, BANKING77_LABEL_SET))
        for r in rows:
            if r.get("total_ms") is not None:
                all_latencies.append(float(r["total_ms"]))
            if r.get("tpot_ms") is not None:
                all_tpots.append(float(r["tpot_ms"]))

    # Diversity metrics computed across seeds per prompt
    distinct_counts: list[int] = []
    entropies: list[float] = []
    for idx in range(n_prompts):
        per_prompt_preds = [
            str(runs_by_seed[s][idx].get("prediction", ""))
            for s in ordered_seeds
            if idx < len(runs_by_seed[s])
        ]
        if per_prompt_preds:
            distinct_counts.append(len(set(per_prompt_preds)))
            entropies.append(compute_shannon_entropy(per_prompt_preds))

    acc_mean = statistics.mean(seed_accuracies) if seed_accuracies else 0.0
    acc_std = statistics.stdev(seed_accuracies) if len(seed_accuracies) > 1 else 0.0

    return {
        "name": condition.name,
        "strategy": condition.strategy,
        "temperature": condition.temperature,
        "top_k": condition.top_k,
        "top_p": condition.top_p,
        "seeds": ordered_seeds,
        "n_prompts": n_prompts,
        "accuracy_mean": round(acc_mean, 4),
        "accuracy_std": round(acc_std, 4),
        "invalid_label_rate": round(
            statistics.mean(seed_invalid_rates) if seed_invalid_rates else 0.0, 4
        ),
        "mean_distinct_outputs_per_prompt": round(
            statistics.mean(distinct_counts) if distinct_counts else 0.0, 4
        ),
        "mean_answer_entropy_bits": round(statistics.mean(entropies) if entropies else 0.0, 4),
        "mean_latency_ms": round(statistics.mean(all_latencies) if all_latencies else 0.0, 2),
        "mean_tpot_ms": round(statistics.mean(all_tpots), 3) if all_tpots else None,
    }


def render_decoding_markdown_table(summaries: list[dict[str, Any]]) -> str:
    """Render decoding strategy benchmark results as a Markdown table."""
    lines = [
        "| Condition | Strategy | Temp | top_k | top_p | Accuracy (mean±std) | "
        "Invalid Rate | Distinct/Prompt | Entropy (bits) | Mean Lat (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        acc_str = f"{s['accuracy_mean'] * 100:.1f}% ± {s['accuracy_std'] * 100:.1f}%"
        inv_str = f"{s['invalid_label_rate'] * 100:.1f}%"
        lines.append(
            f"| {s['name']} | {s['strategy']} | {s['temperature']:.2f} | {s['top_k']} | "
            f"{s['top_p']:.2f} | {acc_str} | {inv_str} | "
            f"{s['mean_distinct_outputs_per_prompt']:.2f} | "
            f"{s['mean_answer_entropy_bits']:.3f} | {s['mean_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def plot_accuracy_vs_diversity(
    summaries: list[dict[str, Any]],
    output_path: str | Path,
    *,
    is_dry_run: bool = False,
) -> Path:
    """Plot Accuracy (mean ± std) vs Output Diversity (Shannon entropy in bits)."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")  # noqa: S108
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    if summaries:
        x = [s["mean_answer_entropy_bits"] for s in summaries]
        y = [s["accuracy_mean"] * 100.0 for s in summaries]
        yerr = [s["accuracy_std"] * 100.0 for s in summaries]
        ax.errorbar(x, y, yerr=yerr, fmt="o", color="#2b6cb0", ecolor="#a0aec0", capsize=4)
        for s, gx, gy in zip(summaries, x, y, strict=True):
            ax.annotate(
                s["name"],
                (gx, gy),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )

    title = "Banking77 Decoding Strategies: Accuracy vs Diversity"
    if is_dry_run:
        title += " [DRY-RUN MOCK]"
    ax.set_title(title)
    ax.set_xlabel("Mean Answer Entropy Across Seeds (bits)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(left=-0.05)
    ax.set_ylim(bottom=0, top=105)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
