"""Unit & migration tests for Task 2 separated TTFT vs TPOT instrumentation."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from gateway.backends.baseline import BaselineAPIBackend
from gateway.backends.local import LocalModelBackend
from gateway.resilience.rollback import RollbackMonitor
from gateway.routing.config import RoutingConfig
from gateway.routing.engine import RoutingEngine

from llmops_governance.llama_client import MockLlamaTransport
from llmops_governance.metrics.collector import MetricsCollector
from llmops_governance.metrics.database import DatabaseManager
from llmops_governance.metrics.latency_budget import (
    compute_backend_ttft_tpot_summary,
    compute_latency_budget_breakdown,
)


class TestLocalStreamingTTFTAndTPOT:
    @pytest.mark.asyncio
    async def test_local_multi_token_stream(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: (["change", "_", "pin"], 25),
            ttft_delay_s=0.008,
            tpot_delay_s=0.003,
        )
        backend = LocalModelBackend(transport=transport, model_name="qwen2.5-q4")
        res = await backend.predict("How do I change my PIN?")
        await backend.close()

        assert res.error is None
        assert res.backend == "local"
        assert res.prediction == "change_pin"
        assert res.valid_output is True
        assert res.input_tokens == 25
        assert res.output_tokens == 3
        assert res.ttft_ms is not None
        assert res.tpot_ms is not None
        assert res.total_ms == res.latency_ms

    @pytest.mark.asyncio
    async def test_local_one_token_and_zero_token_edge_cases(self) -> None:
        one_tok = LocalModelBackend(
            transport=MockLlamaTransport(
                response_factory=lambda _b, _p: (["exchange_rate"], 10),
                ttft_delay_s=0.005,
            )
        )
        r1 = await one_tok.predict("exchange rate?")
        await one_tok.close()
        assert r1.output_tokens == 1
        assert r1.ttft_ms is not None
        assert r1.tpot_ms is None

        zero_tok = LocalModelBackend(
            transport=MockLlamaTransport(
                response_factory=lambda _b, _p: ([], 10),
                ttft_delay_s=0.002,
            )
        )
        r0 = await zero_tok.predict("empty?")
        await zero_tok.close()
        assert r0.output_tokens == 0
        assert r0.ttft_ms is None
        assert r0.tpot_ms is None
        assert r0.valid_output is False


class TestBaselineStreamingTTFTAndTPOT:
    @pytest.mark.asyncio
    async def test_baseline_streaming_multi_and_one_token(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: (["lost", "_or_", "stolen_card"], 120),
            ttft_delay_s=0.010,
            tpot_delay_s=0.004,
        )
        api = BaselineAPIBackend(api_key="sk-test-fake", model="gpt-4o-mini", transport=transport)
        res = await api.predict("My card was stolen")
        await api.close()

        assert res.error is None
        assert res.backend == "baseline_api"
        assert res.prediction == "lost_or_stolen_card"
        assert res.valid_output is True
        assert res.input_tokens == 120
        assert res.output_tokens == 3
        assert res.ttft_ms is not None
        assert res.tpot_ms is not None

        one_tok_api = BaselineAPIBackend(
            api_key="sk-test-fake",
            transport=MockLlamaTransport(
                response_factory=lambda _b, _p: (["age_limit"], 50),
                ttft_delay_s=0.004,
            ),
        )
        r1 = await one_tok_api.predict("age limit?")
        await one_tok_api.close()
        assert r1.output_tokens == 1
        assert r1.ttft_ms is not None
        assert r1.tpot_ms is None

    @pytest.mark.asyncio
    async def test_baseline_streaming_error_and_timeout(self) -> None:
        api_err = BaselineAPIBackend(
            api_key="sk-test-fake",
            transport=MockLlamaTransport(status_code=429),
        )
        r_err = await api_err.predict("hi")
        await api_err.close()
        assert r_err.error == "HTTP 429"
        assert r_err.ttft_ms is None
        assert r_err.tpot_ms is None
        assert r_err.backend == "baseline_api"

        class _Timeout(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                raise httpx.ReadTimeout("timed out", request=request)

        api_to = BaselineAPIBackend(api_key="sk-test-fake", transport=_Timeout())
        r_to = await api_to.predict("hi")
        await api_to.close()
        assert r_to.error == "Baseline API timeout"
        assert r_to.ttft_ms is None
        assert r_to.tpot_ms is None


class TestSchemaMigrationAndAnalytics:
    @pytest.mark.asyncio
    async def test_legacy_sqlite_migrates_ttft_tpot_columns(self, tmp_path: Path) -> None:
        db_file = tmp_path / "legacy.db"
        conn = sqlite3.connect(db_file)
        conn.execute(
            """
            CREATE TABLE request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                request_id VARCHAR(64),
                route VARCHAR(32),
                model_name VARCHAR(128),
                input_text TEXT DEFAULT '',
                predicted_label VARCHAR(128) DEFAULT '',
                valid_output BOOLEAN DEFAULT 1,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                latency_ms FLOAT DEFAULT 0.0,
                estimated_cost FLOAT DEFAULT 0.0,
                fallback_used BOOLEAN DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO request_logs (request_id, route, model_name, latency_ms) "
            "VALUES ('old-1', 'baseline', 'mock', 55.0)"
        )
        conn.commit()
        conn.close()

        manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file}")
        await manager.initialize()
        # Verify idempotence on second initialize
        await manager.initialize()
        await manager.close()

        conn2 = sqlite3.connect(db_file)
        cols = {row[1] for row in conn2.execute("PRAGMA table_info(request_logs)").fetchall()}
        assert {"ttft_ms", "tpot_ms", "total_ms", "backend"}.issubset(cols)
        legacy_row = conn2.execute(
            "SELECT request_id, latency_ms, ttft_ms, tpot_ms, backend FROM request_logs"
        ).fetchone()
        conn2.close()
        assert legacy_row == ("old-1", 55.0, None, None, None)

    def test_collector_and_latency_budget_breakdown(self) -> None:
        collector = MetricsCollector()
        collector.record_request("local", 120.0, ttft_ms=40.0, tpot_ms=20.0, backend="local")
        collector.record_request(
            "baseline", 200.0, ttft_ms=100.0, tpot_ms=25.0, backend="baseline_api"
        )
        summary = collector.get_summary()
        assert summary.p50_ttft_ms is not None
        assert summary.p50_tpot_ms is not None
        assert "local" in summary.by_backend
        assert "baseline_api" in summary.by_backend

        rows = [
            {
                "backend": "local",
                "ttft_ms": 40.0,
                "tpot_ms": 20.0,
                "output_tokens": 5,
                "total_ms": 122.0,
                "latency_ms": 122.0,
            }
        ]
        per_backend = compute_backend_ttft_tpot_summary(rows)
        assert per_backend[0]["backend"] == "local"
        assert per_backend[0]["p50_ttft_ms"] == 40.0
        assert per_backend[0]["p50_tpot_ms"] == 20.0

        budget = compute_latency_budget_breakdown(rows)
        assert budget[0]["prefill_ttft_ms"] == 40.0
        assert budget[0]["decode_tokens_tpot_ms"] == 80.0
        assert math.isclose(budget[0]["overhead_ms"], 2.0, rel_tol=1e-6)


class TestRollbackTTFTAndTPOT:
    @pytest.mark.asyncio
    async def test_rollback_triggers_on_ttft_and_tpot_slos(self) -> None:
        for trigger_field, kwargs, expected_trigger in [
            ("ttft_ms", {"max_p95_ttft_ms": 500.0, "max_p95_tpot_ms": 200.0}, "p95_ttft"),
            ("tpot_ms", {"max_p95_ttft_ms": 2000.0, "max_p95_tpot_ms": 50.0}, "p95_tpot"),
        ]:
            engine = RoutingEngine(
                RoutingConfig(mode="weighted", baseline_percentage=50, local_percentage=50)
            )
            db = MagicMock()
            session = AsyncMock()
            ctx = AsyncMock()
            ctx.__aenter__.return_value = session
            ctx.__aexit__.return_value = None
            db.get_session.return_value = ctx

            rows = [
                MagicMock(
                    error=None,
                    latency_ms=1000.0,
                    ttft_ms=900.0 if trigger_field == "ttft_ms" else 100.0,
                    tpot_ms=120.0 if trigger_field == "tpot_ms" else 10.0,
                )
                for _ in range(15)
            ]
            with (
                patch("gateway.resilience.rollback.RequestLogRepository") as mock_repo_cls,
                patch("gateway.resilience.rollback.RollbackRepository") as mock_rb_cls,
                patch(
                    "gateway.resilience.rollback.AsyncSession",
                    new=type(session),
                ),
            ):
                repo = AsyncMock()
                repo.get_recent_by_route.return_value = rows
                mock_repo_cls.return_value = repo
                rb_repo = AsyncMock()
                mock_rb_cls.return_value = rb_repo
                monitor = RollbackMonitor(engine, db, max_p95_latency_ms=5000.0, **kwargs)
                await monitor._evaluate()
                assert engine.is_rolled_back
                assert monitor._last_rollback_event_id is not None
                rb_repo.save.assert_awaited_once()
                assert rb_repo.save.call_args[0][0]["trigger_type"] == expected_trigger
