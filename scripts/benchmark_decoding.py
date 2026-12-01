#!/usr/bin/env python3
"""Benchmark decoding strategies (greedy, top_k, top_p, temperatures) on Banking77."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from llmops_governance.core.constants import BANKING77_LABELS  # noqa: E402
from llmops_governance.decoding import (  # noqa: E402
    DecodingCondition,
    default_decoding_sweep,
    plot_accuracy_vs_diversity,
    render_decoding_markdown_table,
    summarize_condition_runs,
)
from llmops_governance.hardware import build_result_envelope, collect_hardware_info  # noqa: E402
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport  # noqa: E402
from llmops_governance.utils.validation import normalize_label  # noqa: E402


def _load_dataset(path: Path, limit: int) -> list[dict[str, str]]:
    target = path if path.exists() else _ROOT / "tests" / "fixtures" / "golden_sample.json"
    with target.open() as fh:
        data = json.load(fh)
    rows = data.get("samples", data) if isinstance(data, dict) else data
    return [{"text": r["text"], "label": r["label"]} for r in rows[:limit]]


def _make_dry_run_transport(dataset: list[dict[str, str]]) -> MockLlamaTransport:
    """Stochastic seed-sensitive mock simulating higher noise as temperature/k/p increase."""
    lookup = {d["text"]: d["label"] for d in dataset}

    def _factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
        msgs = body.get("messages") or []
        user_msg = msgs[-1]["content"] if msgs else ""
        gt = lookup.get(user_msg, "change_pin")
        temp = float(body.get("temperature", 0.0))
        top_k = int(body.get("top_k", 1))
        top_p = float(body.get("top_p", 1.0))
        seed = int(body.get("seed", 42))

        if temp == 0.0:
            return [gt], 28

        # Deterministic per-(prompt, seed, temp, k, p) noise probability
        noise_p = min(0.55, temp * 0.25 + (top_k / 200.0) + (max(top_p - 0.5, 0.0) * 0.15))
        key = f"{user_msg}|{seed}|{temp}|{top_k}|{top_p}"
        h_int = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        rng = random.Random(h_int)  # noqa: S311
        if rng.random() < noise_p:
            if rng.random() < 0.15:  # noqa: PLR2004
                return ["INVALID_LABEL_OUTPUT"], 28
            return [rng.choice(BANKING77_LABELS)], 28
        return [gt], 28

    return MockLlamaTransport(_factory, ttft_delay_s=0.004, tpot_delay_s=0.002)


async def _server_healthy(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{url}/health")
            return resp.status_code == 200  # noqa: PLR2004
    except Exception:
        return False


async def run_decoding_benchmark(args: argparse.Namespace) -> int:
    """Run all decoding conditions across seeds and save report + chart."""
    dataset = _load_dataset(Path(args.dataset), args.limit)
    ground_truth = [normalize_label(d["label"]) for d in dataset]
    seeds = [42 + i for i in range(max(args.seeds, 3))]
    conditions = default_decoding_sweep(seeds)

    if not args.dry_run and not await _server_healthy(args.server_url):
        sys.stderr.write(
            f"BLOCKED: llama-server not reachable at {args.server_url}.\n"
            "Start llama-server with a Banking77 GGUF model or pass --dry-run.\n"
        )
        return 2

    transport = _make_dry_run_transport(dataset) if args.dry_run else None
    client = LlamaStreamClient(server_url=args.server_url, transport=transport)

    summaries: list[dict[str, Any]] = []
    try:
        for cond in conditions:
            runs_by_seed = await _run_single_condition(client, cond, dataset)
            summaries.append(summarize_condition_runs(cond, runs_by_seed, ground_truth))
    finally:
        await client.close()

    table_md = render_decoding_markdown_table(summaries)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    default_out = (
        f"results/decoding_dryrun_{ts}.json" if args.dry_run else f"results/decoding_{ts}.json"
    )
    out_path = _ROOT / (args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    default_chart = (
        "docs/img/decoding_accuracy_vs_diversity_dryrun.png"
        if args.dry_run
        else "docs/img/decoding_accuracy_vs_diversity.png"
    )
    chart_path = plot_accuracy_vs_diversity(
        summaries,
        _ROOT / (args.chart_out or default_chart),
        is_dry_run=args.dry_run,
    )
    chart_rel = (
        str(chart_path.relative_to(_ROOT)) if chart_path.is_relative_to(_ROOT) else str(chart_path)
    )

    best = max(summaries, key=lambda x: x["accuracy_mean"])
    envelope = build_result_envelope(
        benchmark="decoding_strategies",
        model_file=args.model_name,
        is_dry_run=args.dry_run,
        hardware=collect_hardware_info(),
        results={
            "sample_count": len(dataset),
            "seeds": seeds,
            "best_accuracy_condition": best["name"],
            "greedy_wins": best["strategy"] == "greedy",
            "chart_path": chart_rel,
            "markdown_table": table_md,
            "conditions": summaries,
        },
    )
    with out_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    sys.stdout.write(
        f"\n{table_md}\n\nBest condition: {best['name']} "
        f"(greedy_wins={best['strategy'] == 'greedy'})\n"
        f"Saved JSON: {out_path}\nSaved Chart: {chart_path}\n"
    )
    return 0


async def _run_single_condition(
    client: LlamaStreamClient,
    cond: DecodingCondition,
    dataset: list[dict[str, str]],
) -> dict[int, list[dict[str, Any]]]:
    runs_by_seed: dict[int, list[dict[str, Any]]] = {}
    for seed in cond.seeds:
        params = client.build_strategy_params(
            strategy=cond.strategy,
            temperature=cond.temperature,
            top_k=cond.top_k,
            top_p=cond.top_p,
            seed=seed,
            max_tokens=20,
            stop=["\n"],
        )
        rows: list[dict[str, Any]] = []
        for item in dataset:
            res = await client.stream_chat(
                [{"role": "user", "content": item["text"]}],
                strategy_params=params,
            )
            rows.append(
                {
                    "prediction": normalize_label(res.text),
                    "total_ms": res.total_ms,
                    "tpot_ms": res.tpot_ms,
                    "error": res.error,
                }
            )
        runs_by_seed[seed] = rows
    return runs_by_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark decoding strategies on Banking77")
    parser.add_argument("--dataset", default="data/splits/golden_test.json")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--server-url",
        default=os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8081"),
    )
    parser.add_argument("--model-name", default="qwen2.5-1.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--out", default="")
    parser.add_argument("--chart-out", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    return asyncio.run(run_decoding_benchmark(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
