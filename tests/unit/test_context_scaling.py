"""Unit tests for KV-cache context scaling, bucketed rollback SLOs, and CLI."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from gateway.resilience.rollback import RollbackMonitor
from gateway.routing.config import RoutingConfig
from gateway.routing.engine import RoutingEngine
from scripts.benchmark_context_scaling import run_context_scaling

from llmops_governance.config.settings import Settings
from llmops_governance.context_scaling import (
    build_prompt_of_length,
    classify_prompt_bucket,
    compute_kv_crossover_length,
    compute_scaling_by_prompt_length,
    fit_tpot_linear_scaling,
    predict_tpot_with_kv_ms,
    resolve_kv_geometry,
    summarize_context_point,
)


def test_kv_prediction_crossover_and_linear_fit() -> None:
    kv_bpt = 2 * 28 * 2 * 128 * 2  # Qwen2.5-1.5B FP16 KV: 28,672 B/tok
    model_bytes = 986_000_000
    tpot_128 = predict_tpot_with_kv_ms(model_bytes, kv_bpt, 128, 120.0)
    tpot_4096 = predict_tpot_with_kv_ms(model_bytes, kv_bpt, 4096, 120.0)
    assert tpot_4096 > tpot_128

    crossover = compute_kv_crossover_length(model_bytes, kv_bpt)
    assert crossover is not None
    assert crossover == pytest.approx(model_bytes / kv_bpt, rel=1e-6)

    pts = [
        summarize_context_point(
            requested_tokens=ctx,
            actual_prompt_tokens=[ctx],
            ttft_samples_ms=[10.0 + ctx * 0.02],
            tpot_samples_ms=[
                predict_tpot_with_kv_ms(model_bytes, kv_bpt, ctx, 100.0) for _ in range(3)
            ],
            model_bytes=model_bytes,
            kv_bytes_per_token=kv_bpt,
            bandwidth_gbps=100.0,
        )
        for ctx in (128, 512, 1024, 2048, 4096)
    ]
    fit = fit_tpot_linear_scaling(pts, kv_bytes_per_token=kv_bpt, bandwidth_gbps=100.0)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-4)
    assert fit["slope_ms_per_1k_tokens"] == pytest.approx(
        fit["theoretical_slope_ms_per_1k_tokens"], rel=1e-3
    )

    geom = resolve_kv_geometry(None, default_model_bytes=model_bytes)
    assert geom["kv_bytes_per_token"] == kv_bpt
    prompt = build_prompt_of_length(256)
    assert len(prompt.split()) >= 200


def test_bucket_classification_and_dashboard_scaling_aggregation() -> None:
    assert classify_prompt_bucket(128)[0] == "short"
    assert classify_prompt_bucket(1024)[0] == "medium"
    assert classify_prompt_bucket(3000)[0] == "long"

    agg = compute_scaling_by_prompt_length(
        [
            {"n_prompt_tokens": 100, "backend": "local", "ttft_ms": 20.0, "tpot_ms": 10.0},
            {"input_tokens": 1500, "backend": "local", "ttft_ms": 80.0, "tpot_ms": 15.0},
            {"n_prompt_tokens": 3000, "backend": "local", "ttft_ms": 180.0, "tpot_ms": 22.0},
        ]
    )
    assert len(agg["scatter"]) == 3
    buckets = {b["bucket"]: b for b in agg["buckets"]}
    assert buckets["short"]["p50_tpot_ms"] == 10.0
    assert buckets["long"]["p50_ttft_ms"] == 180.0


@pytest.mark.asyncio
async def test_context_aware_rollback_respects_long_context_slo() -> None:
    Settings.from_yaml()  # ensure thresholds.yaml loads cleanly
    buckets = {
        "short": {"max_tokens": 512, "max_p95_tpot_ms": 150.0},
        "medium": {"max_tokens": 2048, "max_p95_tpot_ms": 200.0},
        "long": {"max_tokens": None, "max_p95_tpot_ms": 300.0},
    }

    # Long prompts at 220 ms TPOT must NOT roll back under 300 ms long bucket SLO
    engine_ok = RoutingEngine(
        RoutingConfig(mode="weighted", baseline_percentage=50, local_percentage=50)
    )
    db_ok = MagicMock()
    session_ok = AsyncMock()
    ctx_ok = AsyncMock()
    ctx_ok.__aenter__.return_value = session_ok
    ctx_ok.__aexit__.return_value = None
    db_ok.get_session.return_value = ctx_ok
    long_rows = [
        SimpleNamespace(
            error=None, latency_ms=1000.0, ttft_ms=100.0, tpot_ms=220.0, n_prompt_tokens=3000
        )
        for _ in range(12)
    ]
    with (
        patch("gateway.resilience.rollback.RequestLogRepository") as repo_cls,
        patch("gateway.resilience.rollback.RollbackRepository"),
    ):
        repo = AsyncMock()
        repo.get_recent_by_route.return_value = long_rows
        repo.get_recent_with_ground_truth.return_value = []
        repo_cls.return_value = repo
        mon_ok = RollbackMonitor(engine_ok, db_ok, max_p95_tpot_ms=150.0, context_buckets=buckets)
        await mon_ok._evaluate()
        assert not engine_ok.is_rolled_back

    # Short prompts at 180 ms TPOT MUST trigger p95_tpot_short rollback
    engine_bad = RoutingEngine(
        RoutingConfig(mode="weighted", baseline_percentage=50, local_percentage=50)
    )
    short_rows = [
        SimpleNamespace(
            error=None, latency_ms=1000.0, ttft_ms=50.0, tpot_ms=180.0, n_prompt_tokens=100
        )
        for _ in range(12)
    ]
    with (
        patch("gateway.resilience.rollback.RequestLogRepository") as repo_cls,
        patch("gateway.resilience.rollback.RollbackRepository") as rb_cls,
        patch("gateway.resilience.rollback.AsyncSession", new=type(session_ok)),
    ):
        repo = AsyncMock()
        repo.get_recent_by_route.return_value = short_rows
        repo_cls.return_value = repo
        rb_repo = AsyncMock()
        rb_cls.return_value = rb_repo
        mon_bad = RollbackMonitor(engine_bad, db_ok, max_p95_tpot_ms=150.0, context_buckets=buckets)
        await mon_bad._evaluate()
        assert engine_bad.is_rolled_back
        assert rb_repo.save.call_args[0][0]["trigger_type"] == "p95_tpot_short"


@pytest.mark.asyncio
async def test_context_scaling_cli_dry_run_and_missing(tmp_path: Path) -> None:
    out_json = tmp_path / "ctx.json"
    out_png = tmp_path / "ctx.png"
    rc = await run_context_scaling(
        Namespace(
            model="Q4_K_M",
            model_dir=str(tmp_path),
            kv_type="f16",
            lengths=[128, 512, 1024],
            max_tokens=4,
            repeats=2,
            warmup=1,
            seed=42,
            bandwidth_gbps=120.0,
            bandwidth_source=None,
            server_url="http://127.0.0.1:8081",
            threads=4,
            n_gpu_layers=0,
            out=str(out_json),
            chart_out=str(out_png),
            dry_run=True,
        )
    )
    assert rc == 0
    assert out_json.exists()
    assert out_png.exists()

    rc_missing = await run_context_scaling(
        Namespace(
            model="Q4_K_M",
            model_dir=str(tmp_path / "absent"),
            kv_type="f16",
            lengths=[128],
            max_tokens=4,
            repeats=1,
            warmup=0,
            seed=42,
            bandwidth_gbps=120.0,
            bandwidth_source=None,
            server_url="http://127.0.0.1:8081",
            threads=4,
            n_gpu_layers=0,
            out=str(tmp_path / "miss.json"),
            chart_out=str(tmp_path / "miss.png"),
            dry_run=False,
        )
    )
    assert rc_missing == 2
