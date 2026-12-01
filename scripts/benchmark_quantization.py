#!/usr/bin/env python3
"""Evaluate F16, Q8_0, and Q4_K_M quantization tradeoffs on Banking77."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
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

from llmops_governance.core.constants import BANKING77_LABELS  # noqa: E402
from llmops_governance.hardware import (  # noqa: E402
    build_result_envelope,
    collect_hardware_info,
    get_model_bytes,
    get_peak_bandwidth_gbps,
)
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport  # noqa: E402
from llmops_governance.quantization import (  # noqa: E402
    compute_pairwise_and_headline,
    evaluate_variant_predictions,
    render_quantization_markdown_table,
)
from llmops_governance.roofline import DEFAULT_VARIANT_BYTES_ESTIMATES, resolve_model_spec  # noqa: E402
from llmops_governance.utils.validation import normalize_label  # noqa: E402


def _load_dataset(path: Path, limit: int) -> list[dict[str, str]]:
    target = path if path.exists() else _ROOT / "tests" / "fixtures" / "golden_sample.json"
    with target.open() as fh:
        data = json.load(fh)
    rows = data.get("samples", data) if isinstance(data, dict) else data
    return [{"text": r["text"], "label": r["label"]} for r in rows[:limit]]


def _maybe_quantize(
    f16_path: Path,
    variant: str,
    target_path: Path,
) -> bool:
    quant_bin = shutil.which("llama-quantize") or shutil.which("quantize")
    if not quant_bin or not f16_path.exists():
        return False
    target_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(  # noqa: S603
        [quant_bin, str(f16_path), str(target_path), variant.upper()],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and target_path.exists()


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
    variant: str,
    model_bytes: int,
    bandwidth_gbps: float,
    dataset: list[dict[str, str]],
) -> MockLlamaTransport:
    lookup = {d["text"]: normalize_label(d["label"]) for d in dataset}
    err_rate = {"F16": 0.04, "Q8_0": 0.05, "Q4_K_M": 0.08}.get(variant.upper(), 0.07)
    tpot_s = (model_bytes / (bandwidth_gbps * 1e9)) * 1.35

    def _factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
        msg = (body.get("messages") or [{}])[-1].get("content", "")
        gt = lookup.get(msg, "change_pin")
        digest = int(hashlib.sha256(f"{msg}|{variant}".encode()).hexdigest()[:8], 16)
        rng = random.Random(digest)  # noqa: S311
        label = rng.choice(BANKING77_LABELS) if rng.random() < err_rate else gt
        mid = max(1, len(label) // 2)
        return [label[:mid], label[mid:]], 32

    return MockLlamaTransport(
        response_factory=_factory,
        ttft_delay_s=0.004,
        tpot_delay_s=min(max(tpot_s, 0.001), 0.060),
    )


async def _eval_one_variant(
    *,
    variant: str,
    model_path: Path,
    dataset: list[dict[str, str]],
    bandwidth_gbps: float,
    server_url: str,
    dry_run: bool,
    seed: int,
    threads: int,
    n_gpu_layers: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    proc: subprocess.Popen[bytes] | None = None
    transport = None

    if dry_run:
        model_bytes = (
            get_model_bytes(model_path)
            if model_path.exists()
            else DEFAULT_VARIANT_BYTES_ESTIMATES.get(variant.upper(), 1_000_000_000)
        )
        transport = _make_dry_run_transport(variant, model_bytes, bandwidth_gbps, dataset)
    else:
        model_bytes = get_model_bytes(model_path)
        llama_bin = shutil.which("llama-server")
        if llama_bin and not os.getenv("QUANT_EXTERNAL_SERVER"):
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
                    "1024",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if not await _wait_health(server_url):
                proc.terminate()
                raise RuntimeError(f"llama-server failed to start for {model_path}")

    client = LlamaStreamClient(server_url=server_url, model_name=variant, transport=transport)
    params = client.build_strategy_params(strategy="greedy", seed=seed, max_tokens=24, stop=["\n"])
    records: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(dataset):
            res = await client.stream_chat(
                [{"role": "user", "content": item["text"]}],
                strategy_params=params,
            )
            gt = normalize_label(item["label"])
            pred = normalize_label(res.text)
            tps = (
                res.n_output_tokens / (res.total_ms / 1000.0)
                if res.n_output_tokens > 0 and res.total_ms > 0
                else None
            )
            records.append(
                {
                    "idx": idx,
                    "text": item["text"],
                    "ground_truth": gt,
                    "prediction": pred,
                    "correct": pred == gt,
                    "ttft_ms": res.ttft_ms,
                    "tpot_ms": res.tpot_ms,
                    "total_ms": res.total_ms,
                    "tokens_per_second": tps,
                    "error": res.error,
                }
            )
    finally:
        await client.close()
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)

    summary = evaluate_variant_predictions(
        variant=variant,
        model_path=str(model_path),
        model_bytes=model_bytes,
        records=records,
        bandwidth_gbps=bandwidth_gbps,
        seed=seed,
    )
    return summary, records


def recompute_from_predictions_file(
    raw_path: Path,
    *,
    bandwidth_gbps: float,
    baseline_name: str = "F16",
    seed: int = 42,
) -> dict[str, Any]:
    """Re-compute all CIs, McNemar tests, and headline directly from saved raw predictions."""
    with raw_path.open() as fh:
        raw_payload = json.load(fh)
    summaries: list[dict[str, Any]] = []
    for variant, entry in raw_payload["variants_predictions"].items():
        summaries.append(
            evaluate_variant_predictions(
                variant=variant,
                model_path=entry["model_path"],
                model_bytes=int(entry["model_bytes"]),
                records=entry["records"],
                bandwidth_gbps=bandwidth_gbps,
                seed=seed,
            )
        )
    cleaned, pairwise, headline = compute_pairwise_and_headline(
        summaries, baseline_name=baseline_name, seed=seed
    )
    return {
        "variants": cleaned,
        "pairwise_mcnemar": pairwise,
        "headline": headline,
        "markdown_table": render_quantization_markdown_table(cleaned),
    }


async def run_quantization_benchmark(args: argparse.Namespace) -> int:
    """Run F16/Q8_0/Q4_K_M Banking77 evaluation or recompute from raw predictions."""
    bw_gbps = get_peak_bandwidth_gbps(
        source=args.bandwidth_source,
        override_gbps=args.bandwidth_gbps,
    )

    if args.recompute_from:
        recomputed = recompute_from_predictions_file(
            Path(args.recompute_from),
            bandwidth_gbps=bw_gbps,
            baseline_name=args.baseline,
            seed=args.seed,
        )
        sys.stdout.write(
            f"\n{recomputed['markdown_table']}\n\nHeadline: {recomputed['headline']}\n"
        )
        return 0

    dataset = _load_dataset(Path(args.dataset), args.limit)
    resolved = [resolve_model_spec(m, args.model_dir) for m in args.models]
    f16_pair = next(((v, p) for v, p in resolved if v == "F16" and p.exists()), None)

    variants_out: list[dict[str, Any]] = []
    raw_predictions: dict[str, Any] = {}

    for variant, model_path in resolved:
        if not args.dry_run and not model_path.exists():
            if args.auto_quantize and f16_pair is not None and variant in ("Q8_0", "Q4_K_M"):
                _maybe_quantize(f16_pair[1], variant, model_path)
            if not model_path.exists():
                variants_out.append(
                    {
                        "variant": variant,
                        "status": "missing",
                        "model_path": str(model_path),
                        "note": (
                            f"Missing GGUF. Generate with: llama-quantize <f16.gguf> "
                            f"{model_path} {variant}"
                        ),
                    }
                )
                continue

        if (
            not args.dry_run
            and shutil.which("llama-server") is None
            and not os.getenv("QUANT_EXTERNAL_SERVER")
        ):
            variants_out.append(
                {
                    "variant": variant,
                    "status": "missing",
                    "model_path": str(model_path),
                    "note": "llama-server binary not found in PATH",
                }
            )
            continue

        summary, recs = await _eval_one_variant(
            variant=variant,
            model_path=model_path,
            dataset=dataset,
            bandwidth_gbps=bw_gbps,
            server_url=args.server_url,
            dry_run=args.dry_run,
            seed=args.seed,
            threads=args.threads,
            n_gpu_layers=args.n_gpu_layers,
        )
        variants_out.append(summary)
        raw_predictions[variant] = {
            "model_path": str(model_path),
            "model_bytes": summary["model_bytes"],
            "records": recs,
        }

    completed_count = sum(1 for v in variants_out if v.get("status") == "completed")
    if not args.dry_run and completed_count == 0:
        sys.stderr.write(
            "BLOCKED: No GGUF variants or llama-server available locally.\n"
            "See docs/limitations.md or pass --dry-run to validate the pipeline.\n"
        )
        return 2

    cleaned, pairwise, headline = compute_pairwise_and_headline(
        variants_out, baseline_name=args.baseline, seed=args.seed
    )
    table_md = render_quantization_markdown_table(cleaned)

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    default_raw = (
        f"results/quantization_predictions_dryrun_{ts}.json"
        if args.dry_run
        else f"results/quantization_predictions_{ts}.json"
    )
    raw_path = _ROOT / (args.raw_predictions_out or default_raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w") as fh:
        json.dump(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "is_dry_run": args.dry_run,
                "seed": args.seed,
                "variants_predictions": raw_predictions,
            },
            fh,
            indent=2,
        )

    default_out = (
        f"results/quantization_dryrun_{ts}.json"
        if args.dry_run
        else f"results/quantization_{ts}.json"
    )
    out_path = _ROOT / (args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_rel = str(raw_path.relative_to(_ROOT)) if raw_path.is_relative_to(_ROOT) else str(raw_path)

    envelope = build_result_envelope(
        benchmark="quantization_tradeoff",
        model_file=[str(p) for _, p in resolved],
        is_dry_run=args.dry_run,
        hardware=collect_hardware_info(
            threads=args.threads,
            n_gpu_layers=args.n_gpu_layers,
            bandwidth_source=args.bandwidth_source,
            bandwidth_gbps=bw_gbps,
        ),
        results={
            "sample_count": len(dataset),
            "decoding": "greedy",
            "seed": args.seed,
            "baseline": args.baseline,
            "headline": headline,
            "markdown_table": table_md,
            "raw_predictions_path": raw_rel,
            "variants": cleaned,
            "pairwise_mcnemar": pairwise,
        },
    )
    with out_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    sys.stdout.write(
        f"\n{table_md}\n\nHeadline: {headline}\nSaved Summary: {out_path}\nSaved Raw: {raw_path}\n"
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantization tradeoff evaluation on Banking77")
    parser.add_argument("--models", nargs="+", default=["F16", "Q8_0", "Q4_K_M"])
    parser.add_argument("--dataset", default="data/splits/golden_test.json")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline", default="F16")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--auto-quantize", action="store_true")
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
    parser.add_argument("--raw-predictions-out", default="")
    parser.add_argument("--recompute-from", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    return asyncio.run(run_quantization_benchmark(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
