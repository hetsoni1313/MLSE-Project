#!/usr/bin/env python3
"""Benchmark speculative decoding (Mode A local) & API cascade/verify (Mode B)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from llmops_governance.hardware import build_result_envelope, collect_hardware_info  # noqa: E402
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport  # noqa: E402
from llmops_governance.roofline import resolve_model_spec  # noqa: E402
from llmops_governance.speculative import (  # noqa: E402
    CascadeVerifyRunner,
    LocalSpeculativeRunner,
    SpeculativeModeResult,
    build_theory_vs_measured_table,
    make_mock_json_api_transport,
)


def _load_dataset(path: Path, limit: int) -> list[dict[str, str]]:
    target = path if path.exists() else _ROOT / "tests" / "fixtures" / "golden_sample.json"
    with target.open() as fh:
        data = json.load(fh)
    rows = data.get("samples", data) if isinstance(data, dict) else data
    return [{"text": r["text"], "label": r["label"]} for r in rows[:limit]]


def _make_mock_llama_for_dataset(
    dataset: list[dict[str, str]],
    *,
    is_speculative: bool,
) -> MockLlamaTransport:
    lookup = {item["text"]: item["label"] for item in dataset}

    def _factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
        msgs = body.get("messages") or []
        content = msgs[-1]["content"] if msgs else ""
        # Strip prefix used in runner prompts
        raw_msg = content.split(": ", 1)[1] if ": " in content else content
        label = lookup.get(raw_msg, "change_pin")
        parts = [label[:4], label[4:]] if len(label) > 4 else [label]  # noqa: PLR2004
        return parts, 28

    return MockLlamaTransport(
        response_factory=_factory,
        ttft_delay_s=0.008,
        tpot_delay_s=0.003 if is_speculative else 0.007,
        extra_timings={"draft_accepted_n": 16, "draft_n": 20} if is_speculative else None,
    )


async def run_speculative_benchmark(args: argparse.Namespace) -> int:
    """Execute Mode A and/or Mode B and write theory-vs-measured JSON report."""
    dataset = _load_dataset(Path(args.dataset), args.limit)
    _, target_path = resolve_model_spec(args.target, args.model_dir)
    _, draft_path = resolve_model_spec(args.draft, args.model_dir)

    modes: list[SpeculativeModeResult] = []
    lookup = {item["text"]: item["label"] for item in dataset}

    if args.mode in ("both", "local"):
        if args.dry_run:
            base_client = LlamaStreamClient(
                transport=_make_mock_llama_for_dataset(dataset, is_speculative=False)
            )
            spec_client = LlamaStreamClient(
                transport=_make_mock_llama_for_dataset(dataset, is_speculative=True)
            )
            res_a = await LocalSpeculativeRunner(
                baseline_client=base_client,
                speculative_client=spec_client,
                draft_tokens_k=args.draft_tokens_k,
            ).evaluate(dataset)
            await base_client.close()
            await spec_client.close()
            modes.append(res_a)
        elif (
            not draft_path.exists()
            or not target_path.exists()
            or shutil.which("llama-server") is None
        ):
            modes.append(
                SpeculativeModeResult(
                    mode_name="mode_a_local_speculative",
                    pattern_type="true_token_level_speculative",
                    status="disabled",
                    disabled_reason=(
                        "Missing target/draft GGUF files or `llama-server` binary "
                        f"(target={target_path.exists()}, draft={draft_path.exists()})"
                    ),
                    draft_tokens_k=args.draft_tokens_k,
                )
            )
        else:
            base_client = LlamaStreamClient(server_url=args.server_url)
            spec_client = LlamaStreamClient(server_url=args.spec_server_url)
            res_a = await LocalSpeculativeRunner(
                baseline_client=base_client,
                speculative_client=spec_client,
                draft_tokens_k=args.draft_tokens_k,
            ).evaluate(dataset)
            await base_client.close()
            await spec_client.close()
            modes.append(res_a)

    if args.mode in ("both", "api"):
        if args.dry_run:
            draft_client = LlamaStreamClient(
                transport=_make_mock_llama_for_dataset(dataset, is_speculative=True)
            )
            res_b = await CascadeVerifyRunner(
                draft_client=draft_client,
                api_key="sk-dryrun",
                api_transport=make_mock_json_api_transport(lookup),
                draft_tokens_k=args.draft_tokens_k,
            ).evaluate(dataset)
            await draft_client.close()
            modes.append(res_b)
        else:
            draft_client = LlamaStreamClient(server_url=args.draft_server_url)
            res_b = await CascadeVerifyRunner(
                draft_client=draft_client,
                api_key=os.getenv("OPENAI_API_KEY", ""),
                draft_tokens_k=args.draft_tokens_k,
            ).evaluate(dataset)
            await draft_client.close()
            if not draft_path.exists() and res_b.status == "completed":
                res_b.status = "disabled"
                res_b.disabled_reason = f"Draft model missing: {draft_path}"
            modes.append(res_b)

    table_md = build_theory_vs_measured_table(modes)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    default_out = (
        f"results/speculative_dryrun_{ts}.json"
        if args.dry_run
        else f"results/speculative_{ts}.json"
    )
    out_path = _ROOT / (args.out or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    envelope = build_result_envelope(
        benchmark="speculative_decoding",
        model_file={"target": str(target_path), "draft": str(draft_path)},
        is_dry_run=args.dry_run,
        hardware=collect_hardware_info(),
        results={
            "draft_tokens_k": args.draft_tokens_k,
            "sample_count": len(dataset),
            "markdown_table": table_md,
            "modes": [m.to_dict() for m in modes],
        },
    )
    with out_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    sys.stdout.write(f"\n{table_md}\n\nSaved: {out_path}\n")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Speculative decoding & cascade/verify benchmark")
    parser.add_argument("--mode", choices=["both", "local", "api"], default="both")
    parser.add_argument("--target", default="Q4_K_M", help="Target GGUF path or variant")
    parser.add_argument(
        "--draft",
        default="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        help="Draft GGUF path or name",
    )
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--dataset", default="data/splits/golden_test.json")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--draft-tokens-k", type=int, default=4)
    parser.add_argument("--server-url", default="http://127.0.0.1:8081")
    parser.add_argument("--spec-server-url", default="http://127.0.0.1:8082")
    parser.add_argument("--draft-server-url", default="http://127.0.0.1:8083")
    parser.add_argument("--out", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    return asyncio.run(run_speculative_benchmark(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
