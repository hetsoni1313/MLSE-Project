#!/usr/bin/env python3
"""Controlled decode roofline benchmark across quantized GGUF models.

Runs forced fixed-length generation (`ignore_eos=True`) using the shared
`LlamaStreamClient`, computes TTFT/TPOT statistics after discarding warmups,
derives MBU + predicted-vs-measured speedups, and generates `docs/img/roofline.png`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from llmops_governance.hardware import (  # noqa: E402
    build_result_envelope,
    collect_hardware_info,
    get_peak_bandwidth_gbps,
)
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport  # noqa: E402
from llmops_governance.roofline import (  # noqa: E402
    DEFAULT_VARIANT_BYTES_ESTIMATES,
    VariantRooflineMetrics,
    build_variant_metrics,
    compute_speedups_and_verdict,
    plot_roofline_chart,
    render_markdown_table,
    resolve_model_spec,
)


def _build_fixed_prompt(prompt_len: int) -> str:
    """Create a deterministic short prompt roughly matching `prompt_len` tokens."""
    seed_words = [
        "banking",
        "customer",
        "card",
        "transfer",
        "balance",
        "account",
        "pin",
        "refund",
    ]
    # ~1.3 tokens/word in Qwen tokenizer; repeat cleanly to approximate requested prompt length
    n_words = max(4, int(prompt_len * 0.75))
    body = " ".join(seed_words[i % len(seed_words)] for i in range(n_words))
    return f"Classify intent: {body}\nAnswer:"


def _make_dry_run_transport(model_bytes: int, bandwidth_gbps: float) -> MockLlamaTransport:
    """Synthetic transport simulating memory-bound timing + modest dequant overhead."""
    ideal_tpot_s = (model_bytes / (bandwidth_gbps * 1e9)) * 1.35

    def _factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
        n_pred = int(body.get("n_predict") or body.get("max_tokens") or 128)
        return [f"t{i}" for i in range(n_pred)], 32

    return MockLlamaTransport(
        response_factory=_factory,
        ttft_delay_s=0.012,
        tpot_delay_s=min(max(ideal_tpot_s, 0.0005), 0.025),
    )


async def _wait_for_server(url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"{url}/health")
                if resp.status_code == 200:  # noqa: PLR2004
                    return True
            except httpx.HTTPError:
                await asyncio.sleep(0.5)
                continue
            await asyncio.sleep(0.5)
    return False


async def _benchmark_single_variant(
    *,
    variant: str,
    model_path: Path,
    server_url: str,
    n_predict: int,
    prompt: str,
    repeats: int,
    warmup: int,
    bandwidth_gbps: float,
    dry_run: bool,
    threads: int,
    n_gpu_layers: int,
) -> tuple[VariantRooflineMetrics, list[dict[str, Any]]]:
    model_bytes = (
        DEFAULT_VARIANT_BYTES_ESTIMATES.get(variant.upper(), 1_000_000_000)
        if dry_run and not model_path.exists()
        else None
    )
    proc: subprocess.Popen[bytes] | None = None
    transport = None

    if dry_run:
        est_bytes = model_bytes or model_path.stat().st_size
        transport = _make_dry_run_transport(est_bytes, bandwidth_gbps)
    elif (
        shutil.which("llama-server") and model_path.exists() and not server_url_is_fixed(server_url)
    ):
        llama_bin = shutil.which("llama-server") or "llama-server"
        proc = subprocess.Popen(  # noqa: S603
            [
                llama_bin,
                "--model",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                server_url.rsplit(":", 1)[-1],
                "--threads",
                str(threads),
                "--n-gpu-layers",
                str(n_gpu_layers),
                "--ctx-size",
                "512",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ready = await _wait_for_server(server_url)
        if not ready:
            proc.terminate()
            raise RuntimeError(f"Timed out waiting for llama-server on {server_url}")

    client = LlamaStreamClient(
        server_url=server_url,
        timeout_ms=120000,
        model_name=variant,
        transport=transport,
    )
    strategy_params = client.build_strategy_params(
        strategy="greedy",
        max_tokens=n_predict,
        ignore_eos=True,
        seed=42,
    )

    raw_runs: list[dict[str, Any]] = []
    tpot_samples: list[float] = []
    try:
        total_iters = warmup + repeats
        for idx in range(total_iters):
            res = await client.stream_completion(prompt, strategy_params=strategy_params)
            if res.error:
                raise RuntimeError(f"Roofline request failed for {variant}: {res.error}")
            is_warmup = idx < warmup
            raw_runs.append(
                {
                    "iter": idx,
                    "is_warmup": is_warmup,
                    "ttft_ms": res.ttft_ms,
                    "tpot_ms": res.tpot_ms,
                    "total_ms": res.total_ms,
                    "n_output_tokens": res.n_output_tokens,
                    "n_prompt_tokens": res.n_prompt_tokens,
                }
            )
            if not is_warmup and res.tpot_ms is not None:
                tpot_samples.append(res.tpot_ms)
    finally:
        await client.close()
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)

    metrics = build_variant_metrics(
        variant=variant,
        model_path=model_path,
        tpot_samples_ms=tpot_samples,
        bandwidth_gbps=bandwidth_gbps,
        model_bytes=model_bytes,
        warmup=warmup,
    )
    return metrics, raw_runs


def server_url_is_fixed(_server_url: str) -> bool:
    """Return True if an external already-running server URL was requested via env."""
    return os.getenv("ROOFLINE_EXTERNAL_SERVER", "false").lower() == "true"


async def run_roofline(args: argparse.Namespace) -> int:
    """Execute roofline benchmark across all specified model variants."""
    bandwidth_gbps = get_peak_bandwidth_gbps(
        source=args.bandwidth_source,
        override_gbps=args.bandwidth_gbps,
    )
    resolved = [resolve_model_spec(m, args.model_dir) for m in args.models]

    if not args.dry_run:
        missing = [str(p) for _, p in resolved if not p.exists()]
        has_llama = shutil.which("llama-server") is not None
        if missing or (not has_llama and not server_url_is_fixed(args.server_url)):
            sys.stderr.write(
                "BLOCKED: Missing local GGUF model(s) or `llama-server` binary.\n"
                f"  Missing GGUF files: {missing}\n"
                f"  llama-server in PATH: {has_llama}\n"
                "  Run with --dry-run to validate the roofline pipeline with mock SSE streams,\n"
                "  or install llama.cpp (`brew install llama.cpp`) and place GGUFs in\n"
                "  ~/.cache/llmops-governance/models/ (see docs/limitations.md).\n"
            )
            return 2

    prompt = _build_fixed_prompt(args.prompt_len)
    variant_metrics: list[VariantRooflineMetrics] = []
    raw_by_variant: dict[str, list[dict[str, Any]]] = {}

    for variant, model_path in resolved:
        metrics, runs = await _benchmark_single_variant(
            variant=variant,
            model_path=model_path,
            server_url=args.server_url,
            n_predict=args.n_predict,
            prompt=prompt,
            repeats=args.repeats,
            warmup=args.warmup,
            bandwidth_gbps=bandwidth_gbps,
            dry_run=args.dry_run,
            threads=args.threads,
            n_gpu_layers=args.n_gpu_layers,
        )
        variant_metrics.append(metrics)
        raw_by_variant[variant] = runs

    variant_metrics, verdict, explanation = compute_speedups_and_verdict(
        variant_metrics,
        baseline_name=args.baseline,
    )
    table_md = render_markdown_table(variant_metrics)

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    default_out = (
        f"results/roofline_dryrun_{ts}.json" if args.dry_run else f"results/roofline_{ts}.json"
    )
    out_path = _ROOT / (args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    default_chart = "docs/img/roofline_dryrun.png" if args.dry_run else "docs/img/roofline.png"
    chart_path = plot_roofline_chart(
        variant_metrics,
        bandwidth_gbps=bandwidth_gbps,
        output_path=_ROOT / (args.chart_out or default_chart),
        is_dry_run=args.dry_run,
    )

    hw_info = collect_hardware_info(
        threads=args.threads,
        n_gpu_layers=args.n_gpu_layers,
        bandwidth_source=args.bandwidth_source,
        bandwidth_gbps=bandwidth_gbps,
    )
    chart_rel = (
        str(chart_path.relative_to(_ROOT)) if chart_path.is_relative_to(_ROOT) else str(chart_path)
    )
    envelope = build_result_envelope(
        benchmark="roofline",
        model_file=[str(p) for _, p in resolved],
        is_dry_run=args.dry_run,
        hardware=hw_info,
        results={
            "n_predict": args.n_predict,
            "prompt_len_target": args.prompt_len,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "bandwidth_gbps": bandwidth_gbps,
            "baseline": args.baseline,
            "verdict": verdict,
            "explanation": explanation,
            "markdown_table": table_md,
            "chart_path": chart_rel,
            "variants": [v.to_dict() for v in variant_metrics],
            "raw_runs": raw_by_variant,
        },
    )
    with out_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    sys.stdout.write(f"\n{table_md}\n\nVerdict: {verdict}\nExplanation: {explanation}\n")
    sys.stdout.write(f"Saved JSON: {out_path}\nSaved Chart: {chart_path}\n")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roofline bandwidth benchmark for llama.cpp GGUFs")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["F16", "Q8_0", "Q4_K_M"],
        help="GGUF paths or quantization names (default: F16 Q8_0 Q4_K_M)",
    )
    parser.add_argument("--n-predict", type=int, default=128, help="Forced output tokens")
    parser.add_argument("--prompt-len", type=int, default=32, help="Approximate short prompt len")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per model")
    parser.add_argument("--warmup", type=int, default=2, help="Discarded warmup runs")
    parser.add_argument("--bandwidth-gbps", type=float, default=None, help="Override BW in GB/s")
    parser.add_argument(
        "--bandwidth-source",
        type=str,
        default=None,
        choices=["configured_peak", "measured_stream"],
        help="Select configured peak or measured STREAM bandwidth",
    )
    parser.add_argument("--baseline", type=str, default="F16", help="Baseline variant for speedup")
    parser.add_argument("--model-dir", type=str, default=None, help="GGUF cache directory")
    parser.add_argument(
        "--server-url",
        type=str,
        default=os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8081"),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--out", type=str, default="", help="Output JSON file path")
    parser.add_argument("--chart-out", type=str, default="", help="Output PNG chart path")
    parser.add_argument("--dry-run", action="store_true", help="Run with mock SSE transport")
    return parser.parse_args()


def main() -> int:
    return asyncio.run(run_roofline(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
