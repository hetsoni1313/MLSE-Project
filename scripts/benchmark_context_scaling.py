#!/usr/bin/env python3
"""Measure KV-cache bandwidth scaling of TTFT and TPOT across prompt lengths."""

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

from llmops_governance.context_scaling import (  # noqa: E402
    build_prompt_of_length,
    compute_kv_crossover_length,
    fit_tpot_linear_scaling,
    plot_context_scaling_chart,
    predict_tpot_with_kv_ms,
    resolve_kv_geometry,
    summarize_context_point,
)
from llmops_governance.hardware import (  # noqa: E402
    build_result_envelope,
    collect_hardware_info,
    get_peak_bandwidth_gbps,
)
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport  # noqa: E402
from llmops_governance.roofline import DEFAULT_VARIANT_BYTES_ESTIMATES, resolve_model_spec  # noqa: E402


async def _wait_health(url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get(f"{url}/health")).status_code == 200:  # noqa: PLR2004
                    return True
            except httpx.HTTPError:
                await asyncio.sleep(0.5)
                continue
            await asyncio.sleep(0.5)
    return False


def _make_dry_run_transport(
    model_bytes: int,
    kv_bytes_per_token: int,
    bandwidth_gbps: float,
    output_tokens: int,
) -> MockLlamaTransport:
    chunks = ["card_arrival" if i == 0 else "_pad" for i in range(max(2, min(output_tokens, 8)))]

    def _factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
        msg = (body.get("messages") or [{}])[-1].get("content", "")
        est_tokens = max(64, len(msg.split()) + 12)
        return chunks, est_tokens

    base_tpot_s = (
        predict_tpot_with_kv_ms(model_bytes, kv_bytes_per_token, 128, bandwidth_gbps) / 1000.0
    )
    return MockLlamaTransport(
        response_factory=_factory,
        ttft_delay_s=0.008,
        tpot_delay_s=min(max(base_tpot_s * 1.35, 0.002), 0.030),
    )


async def _measure_length(
    client: LlamaStreamClient,
    *,
    prompt_len: int,
    max_tokens: int,
    repeats: int,
    warmup: int,
    seed: int,
    model_bytes: int,
    kv_bytes_per_token: int,
    bandwidth_gbps: float,
    dry_run: bool,
) -> dict[str, Any]:
    prompt = build_prompt_of_length(prompt_len)
    params = client.build_strategy_params(
        strategy="greedy", seed=seed, max_tokens=max_tokens, stop=[]
    )
    actual_prompts: list[int] = []
    ttfts: list[float] = []
    tpots: list[float] = []

    for run_idx in range(warmup + repeats):
        if dry_run:
            pred_ms = predict_tpot_with_kv_ms(
                model_bytes, kv_bytes_per_token, prompt_len, bandwidth_gbps
            )
            # In dry-run, adjust transport delay smoothly to reflect KV traffic per length
            dry_scale = min(max((pred_ms / 1000.0) * 1.35, 0.002), 0.050)
            assert isinstance(client._transport, MockLlamaTransport)  # noqa: SLF001
            client._transport._tpot_delay_s = dry_scale  # noqa: SLF001
            client._transport._ttft_delay_s = min(0.004 + (prompt_len / 4096.0) * 0.045, 0.060)  # noqa: SLF001

        res = await client.stream_chat(
            [{"role": "user", "content": prompt}],
            strategy_params=params,
        )
        if run_idx < warmup:
            continue
        actual_prompts.append(res.n_prompt_tokens or prompt_len)
        if res.ttft_ms is not None:
            ttfts.append(res.ttft_ms)
        if res.tpot_ms is not None:
            tpots.append(res.tpot_ms)

    return summarize_context_point(
        requested_tokens=prompt_len,
        actual_prompt_tokens=actual_prompts,
        ttft_samples_ms=ttfts,
        tpot_samples_ms=tpots,
        model_bytes=model_bytes,
        kv_bytes_per_token=kv_bytes_per_token,
        bandwidth_gbps=bandwidth_gbps,
    )


async def run_context_scaling(args: argparse.Namespace) -> int:
    """Execute KV-cache context-length scaling benchmark or honest blocked exit."""
    bw_gbps = get_peak_bandwidth_gbps(
        source=args.bandwidth_source,
        override_gbps=args.bandwidth_gbps,
    )
    variant, model_path = resolve_model_spec(args.model, args.model_dir)
    if not args.dry_run and not model_path.exists():
        sys.stderr.write(
            f"BLOCKED: Model file not found at {model_path}. "
            "See docs/limitations.md or pass --dry-run to verify the pipeline.\n"
        )
        return 2
    if (
        not args.dry_run
        and shutil.which("llama-server") is None
        and not os.getenv("CONTEXT_EXTERNAL_SERVER")
    ):
        sys.stderr.write(
            "BLOCKED: llama-server not found in PATH and CONTEXT_EXTERNAL_SERVER is unset. "
            "See docs/limitations.md or pass --dry-run.\n"
        )
        return 2

    bytes_per_elem = 2 if args.kv_type.lower() == "f16" else 1
    default_bytes = DEFAULT_VARIANT_BYTES_ESTIMATES.get(variant.upper(), 986_000_000)
    geom = resolve_kv_geometry(
        model_path if model_path.exists() else None,
        default_model_bytes=default_bytes,
        kv_bytes_per_elem=bytes_per_elem,
    )

    proc: subprocess.Popen[bytes] | None = None
    transport = None
    if args.dry_run:
        transport = _make_dry_run_transport(
            geom["model_bytes"], geom["kv_bytes_per_token"], bw_gbps, args.max_tokens
        )
    else:
        llama_bin = shutil.which("llama-server")
        if llama_bin and not os.getenv("CONTEXT_EXTERNAL_SERVER"):
            ctx_cap = max(args.lengths) + args.max_tokens + 256
            proc = subprocess.Popen(  # noqa: S603
                [
                    llama_bin,
                    "--model",
                    str(model_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    args.server_url.rsplit(":", 1)[-1],
                    "--threads",
                    str(args.threads),
                    "--n-gpu-layers",
                    str(args.n_gpu_layers),
                    "--ctx-size",
                    str(ctx_cap),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if not await _wait_health(args.server_url):
                proc.terminate()
                raise RuntimeError(f"llama-server failed to start for {model_path}")

    client = LlamaStreamClient(server_url=args.server_url, model_name=variant, transport=transport)
    points: list[dict[str, Any]] = []
    try:
        for length in args.lengths:
            pt = await _measure_length(
                client,
                prompt_len=int(length),
                max_tokens=args.max_tokens,
                repeats=args.repeats,
                warmup=args.warmup,
                seed=args.seed,
                model_bytes=geom["model_bytes"],
                kv_bytes_per_token=geom["kv_bytes_per_token"],
                bandwidth_gbps=bw_gbps,
                dry_run=args.dry_run,
            )
            points.append(pt)
    finally:
        await client.close()
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)

    fit = fit_tpot_linear_scaling(
        points, kv_bytes_per_token=geom["kv_bytes_per_token"], bandwidth_gbps=bw_gbps
    )
    crossover = compute_kv_crossover_length(geom["model_bytes"], geom["kv_bytes_per_token"])

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    default_chart = (
        "docs/img/context_scaling_dryrun.png" if args.dry_run else "docs/img/context_scaling.png"
    )
    chart_path = plot_context_scaling_chart(
        points,
        fit,
        crossover,
        _ROOT / (args.chart_out or default_chart),
        is_dry_run=args.dry_run,
    )
    chart_rel = (
        str(chart_path.relative_to(_ROOT)) if chart_path.is_relative_to(_ROOT) else str(chart_path)
    )

    default_out = (
        f"results/context_scaling_dryrun_{ts}.json"
        if args.dry_run
        else f"results/context_scaling_{ts}.json"
    )
    out_path = _ROOT / (args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    envelope = build_result_envelope(
        benchmark="kv_context_scaling",
        model_file=str(model_path),
        is_dry_run=args.dry_run,
        hardware=collect_hardware_info(
            threads=args.threads,
            n_gpu_layers=args.n_gpu_layers,
            bandwidth_source=args.bandwidth_source,
            bandwidth_gbps=bw_gbps,
        ),
        results={
            "variant": variant,
            "geometry": geom,
            "crossover_tokens": round(crossover, 1) if crossover else None,
            "linear_fit": fit,
            "chart_path": chart_rel,
            "points": points,
        },
    )
    with out_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    sys.stdout.write(
        f"\nKV Geometry ({geom['source']}): {geom['kv_bytes_per_token']:,} bytes/token | "
        f"KV == Weights crossover: {int(crossover or 0):,} tokens\n"
    )
    for pt in points:
        sys.stdout.write(
            f"  L={pt['effective_prompt_tokens']:>5} tok | KV={pt['kv_cache_mb']:>6.2f} MB "
            f"({pt['kv_share_of_read_pct']:>5.2f}%) | TTFT={pt['median_ttft_ms']} ms | "
            f"TPOT={pt['median_tpot_ms']} ms (pred {pt['predicted_tpot_ms']} ms)\n"
        )
    sys.stdout.write(
        f"Linear Fit: TPOT = {fit['intercept_ms']} + {fit['slope_ms_per_1k_tokens']} "
        f"ms / 1k tokens (R^2={fit['r_squared']})\n"
        f"Saved JSON: {out_path}\nSaved Chart: {chart_path}\n"
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure KV cache & context scaling")
    parser.add_argument("--model", default="Q4_K_M")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--kv-type", default="f16", choices=["f16", "q8_0"])
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bandwidth-gbps", type=float, default=None)
    parser.add_argument(
        "--bandwidth-source",
        default=None,
        choices=["configured_peak", "measured_stream"],
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8081")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--out", default="")
    parser.add_argument("--chart-out", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    return asyncio.run(run_context_scaling(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
