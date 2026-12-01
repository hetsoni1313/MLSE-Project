"""Unit and integration tests for per-request MBU logging, migration, and analytics."""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from gateway.main import create_app
from httpx import ASGITransport, AsyncClient
from scripts.migrate_request_logs import migrate_database

from llmops_governance.config.settings import get_settings
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport
from llmops_governance.mbu_analytics import (
    compute_safe_request_mbu,
    filter_and_summarize_mbu_requests,
)


def test_compute_safe_request_mbu_edge_cases() -> None:
    model_b = 1_000_000_000
    # Valid local decode: 1 GB / (0.010 s * 100 GB/s) = 1.0 (Wait: 1e9 / (0.01 * 100e9) = 1.0)
    valid = compute_safe_request_mbu(
        backend="local", model_bytes=model_b, tpot_ms=20.0, bandwidth_gbps=100.0
    )
    assert valid == pytest.approx(0.5, rel=1e-4)

    # Edge cases that MUST yield None (never inf or NaN)
    assert (
        compute_safe_request_mbu(
            backend="local", model_bytes=model_b, tpot_ms=0.0, bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="local", model_bytes=model_b, tpot_ms=-5.0, bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="local", model_bytes=model_b, tpot_ms=None, bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="local", model_bytes=model_b, tpot_ms=float("nan"), bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="local", model_bytes=model_b, tpot_ms=float("inf"), bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="baseline_api", model_bytes=model_b, tpot_ms=20.0, bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="mock_baseline", model_bytes=model_b, tpot_ms=20.0, bandwidth_gbps=100.0
        )
        is None
    )
    assert (
        compute_safe_request_mbu(
            backend="local",
            model_bytes=model_b,
            tpot_ms=20.0,
            bandwidth_gbps=100.0,
            error="timeout",
        )
        is None
    )


def test_filter_and_summarize_mbu_requests() -> None:
    rows = [
        {
            "timestamp": "2026-12-01T10:00:00Z",
            "achieved_mbu": 0.12,
            "n_output_tokens": 3,  # noisy short Banking77 output -> filtered out by default 16
            "tpot_ms": 80.0,
        },
        {
            "timestamp": "2026-12-01T10:01:00Z",
            "achieved_mbu": 0.25,
            "n_output_tokens": 24,  # < 30% -> underutilized
            "tpot_ms": 40.0,
        },
        {
            "timestamp": "2026-12-01T10:02:00Z",
            "achieved_mbu": 0.60,
            "n_output_tokens": 32,
            "tpot_ms": 16.0,
        },
        {
            "timestamp": "2026-12-01T10:03:00Z",
            "achieved_mbu": None,
            "n_output_tokens": 20,
            "tpot_ms": None,
        },
    ]
    res = filter_and_summarize_mbu_requests(rows)
    assert res["total_with_mbu"] == 3
    assert res["filtered_count"] == 2
    assert res["min_output_tokens"] == 16
    assert res["median_mbu"] == pytest.approx(0.425, rel=1e-3)
    assert res["underutilized_count"] == 1
    assert res["underutilized_pct"] == pytest.approx(50.0, rel=1e-3)
    assert res["status_label"] == "underutilized"


@pytest.mark.asyncio
async def test_migrate_legacy_benchmark_run_db_preserves_rows(tmp_path: Path) -> None:
    src_db = Path("data/benchmark_run.db")
    assert src_db.exists()
    db_copy = tmp_path / "benchmark_copy.db"
    shutil.copy2(src_db, db_copy)

    conn_before = sqlite3.connect(db_copy)
    before_count = conn_before.execute("SELECT COUNT(*) FROM request_logs").fetchone()[0]
    conn_before.close()

    res = await migrate_database(f"sqlite:///{db_copy}")
    assert res["existing_rows_preserved"] == before_count
    assert {
        "n_prompt_tokens",
        "n_output_tokens",
        "model_bytes",
        "bandwidth_gbps",
        "achieved_mbu",
    }.issubset(
        set(res["added_columns"])  # type: ignore[arg-type]
    )

    # Idempotent second run adds no columns and loses no rows
    res2 = await migrate_database(f"sqlite:///{db_copy}")
    assert res2["added_columns"] == []
    assert res2["existing_rows_preserved"] == before_count

    conn_after = sqlite3.connect(db_copy)
    sample = conn_after.execute(
        "SELECT latency_ms, achieved_mbu, model_bytes, bandwidth_gbps FROM request_logs LIMIT 1"
    ).fetchone()
    conn_after.close()
    assert sample is not None
    assert sample[0] > 0
    assert sample[1:] == (None, None, None)


@pytest.mark.asyncio
async def test_gateway_logs_local_mbu_and_api_null_mbu(tmp_path: Path) -> None:
    db_path = tmp_path / "mbu_gw.db"
    env_vars = {"DATABASE_URL": f"sqlite+aiosqlite:///{db_path}", "ADMIN_API_KEY": "secret"}
    with patch.dict(os.environ, env_vars):
        get_settings.cache_clear()
        app = create_app()
        async with app.router.lifespan_context(app):
            app.state.bandwidth_gbps = 100.0
            mock_transport = MockLlamaTransport(
                response_factory=lambda _b, _p: (["change", "_pin"], 25),
                ttft_delay_s=0.005,
                tpot_delay_s=0.020,
            )
            local_backend = app.state.local_backend
            local_backend._model_bytes = 1_000_000_000
            await local_backend._stream_client.close()
            local_backend._stream_client = LlamaStreamClient(
                server_url="http://localhost:8081",
                transport=mock_transport,
            )

            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                # 1. Baseline API route -> achieved_mbu MUST be None
                r_base = await client.post("/classify", json={"message": "Change PIN"})
                assert r_base.status_code == 200
                assert r_base.json()["achieved_mbu"] is None

                # 2. Switch 100% local -> achieved_mbu MUST be finite float
                upd = await client.put(
                    "/admin/config",
                    json={
                        "routing_mode": "weighted",
                        "baseline_percentage": 0,
                        "local_percentage": 100,
                    },
                    headers={"X-API-Key": "secret"},
                )
                assert upd.status_code == 200
                r_loc = await client.post("/classify", json={"message": "Change my PIN please"})
                assert r_loc.status_code == 200
                loc_data = r_loc.json()
                assert loc_data["model_bytes"] == 1_000_000_000
                assert loc_data["bandwidth_gbps"] == 100.0
                assert loc_data["n_output_tokens"] == 2
                assert loc_data["achieved_mbu"] is not None
                assert 0.0 < loc_data["achieved_mbu"] < 1.5
        get_settings.cache_clear()

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT route, n_output_tokens, model_bytes, bandwidth_gbps, achieved_mbu "
        "FROM request_logs ORDER BY id ASC"
    ).fetchall()
    conn.close()
    assert len(rows) == 2
    assert rows[0][0] == "baseline"
    assert rows[0][4] is None
    assert rows[1][0] == "local"
    assert rows[1][1] == 2
    assert rows[1][2] == 1_000_000_000
    assert rows[1][3] == 100.0
    assert rows[1][4] is not None
