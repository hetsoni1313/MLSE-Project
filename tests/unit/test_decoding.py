"""Unit tests for Task 4 decoding strategies, parameter passing, and DB logging."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sqlite3
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from gateway.backends.local import LocalModelBackend
from gateway.main import create_app

from llmops_governance.config.settings import DecodingSettings, Settings
from llmops_governance.decoding import (
    DecodingCondition,
    compute_shannon_entropy,
    plot_accuracy_vs_diversity,
    summarize_condition_runs,
)
from llmops_governance.llama_client import MockLlamaTransport


class TestDecodingConfigAndPassing:
    def test_model_yaml_decoding_defaults(self) -> None:
        raw = yaml.safe_load(Path("configs/model.yaml").read_text())
        assert "decoding" in raw
        assert raw["decoding"]["strategy"] == "greedy"
        assert raw["decoding"]["temperature"] == 0.0
        assert raw["decoding"]["top_k"] == 40
        assert raw["decoding"]["top_p"] == 0.95
        assert raw["decoding"]["seed"] == 42

        settings = Settings.from_yaml()
        assert settings.model.decoding.strategy == "greedy"
        params = settings.model.decoding.to_llama_params()
        assert params["temperature"] == 0.0
        assert params["top_k"] == 1
        assert params["top_p"] == 1.0
        assert params["seed"] == 42

    def test_decoding_settings_top_k_and_top_p(self) -> None:
        tk = DecodingSettings(strategy="top_k", temperature=0.6, top_k=15, top_p=0.95, seed=99)
        p_tk = tk.to_llama_params()
        assert p_tk["temperature"] == 0.6
        assert p_tk["top_k"] == 15
        assert p_tk["top_p"] == 1.0
        assert p_tk["seed"] == 99

        tp = DecodingSettings(strategy="top_p", temperature=0.8, top_k=40, top_p=0.85, seed=7)
        p_tp = tp.to_llama_params()
        assert p_tp["temperature"] == 0.8
        assert p_tp["top_k"] == 0
        assert p_tp["top_p"] == 0.85
        assert p_tp["seed"] == 7

    @pytest.mark.asyncio
    async def test_local_backend_passes_explicit_decoding_params(self) -> None:
        transport = MockLlamaTransport(
            response_factory=lambda _b, _p: (["change_pin"], 20),
            ttft_delay_s=0.002,
            tpot_delay_s=0.001,
        )
        cfg = DecodingSettings(strategy="top_p", temperature=0.7, top_p=0.9, seed=123)
        backend = LocalModelBackend(
            transport=transport,
            decoding_params=cfg.to_llama_params(max_tokens=25),
        )
        res = await backend.predict("change pin")
        await backend.close()

        sent = transport.recorded_payloads[0]
        assert sent["temperature"] == 0.7
        assert sent["top_k"] == 0
        assert sent["top_p"] == 0.9
        assert sent["seed"] == 123
        assert res.decoding_strategy == "top_p"
        assert res.decoding_params["seed"] == 123

    def test_gateway_logs_decoding_strategy_to_db(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from llmops_governance.config.settings import get_settings

        db_file = tmp_path / "gw_dec.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
        monkeypatch.setenv("ADMIN_API_KEY", "test-key")
        get_settings.cache_clear()
        try:
            app = create_app()
            with TestClient(app) as client:
                resp = client.post("/classify", json={"message": "How do I change my PIN?"})
                assert resp.status_code == 200
                data = resp.json()
                assert data["decoding_strategy"] == "greedy"
                assert data["decoding_params"]["temperature"] == 0.0
        finally:
            get_settings.cache_clear()

        conn = sqlite3.connect(db_file)
        try:
            row = conn.execute(
                "SELECT decoding_strategy, decoding_params FROM request_logs LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
        assert row is not None
        assert row[0] == "greedy"
        assert json.loads(row[1])["strategy"] == "greedy"


class TestDecodingBenchmarkMetrics:
    def test_entropy_and_summarize_condition_runs(self, tmp_path: Path) -> None:
        assert compute_shannon_entropy(["a", "a", "a"]) == 0.0
        assert math.isclose(compute_shannon_entropy(["a", "b"]), 1.0, rel_tol=1e-6)

        cond = DecodingCondition("top_k_10", "top_k", 0.5, 10, 1.0, [1, 2, 3])
        gt = ["change_pin", "exchange_rate"]
        runs = {
            1: [
                {"prediction": "change_pin", "total_ms": 10.0, "tpot_ms": 2.0},
                {"prediction": "exchange_rate", "total_ms": 10.0, "tpot_ms": 2.0},
            ],
            2: [
                {"prediction": "change_pin", "total_ms": 12.0, "tpot_ms": 3.0},
                {"prediction": "BAD_LABEL", "total_ms": 12.0, "tpot_ms": 3.0},
            ],
            3: [
                {"prediction": "change_pin", "total_ms": 14.0, "tpot_ms": 4.0},
                {"prediction": "age_limit", "total_ms": 14.0, "tpot_ms": 4.0},
            ],
        }
        summary = summarize_condition_runs(cond, runs, gt)
        assert math.isclose(summary["accuracy_mean"], (1.0 + 0.5 + 0.5) / 3, abs_tol=1e-4)
        assert summary["accuracy_std"] > 0
        assert math.isclose(summary["invalid_label_rate"], (0.0 + 0.5 + 0.0) / 3, abs_tol=1e-4)
        assert summary["mean_distinct_outputs_per_prompt"] == 2.0
        assert summary["mean_answer_entropy_bits"] > 0

        chart = plot_accuracy_vs_diversity([summary], tmp_path / "dec.png")
        assert chart.exists()

    def test_benchmark_decoding_dry_run_and_blocked(self, tmp_path: Path) -> None:
        from scripts.benchmark_decoding import run_decoding_benchmark

        out_json = tmp_path / "dec_dry.json"
        out_png = tmp_path / "dec_dry.png"
        args = argparse.Namespace(
            dataset="tests/fixtures/golden_sample.json",
            limit=5,
            seeds=3,
            server_url="http://127.0.0.1:8081",
            model_name="test-q4.gguf",
            out=str(out_json),
            chart_out=str(out_png),
            dry_run=True,
        )
        rc = asyncio.run(run_decoding_benchmark(args))
        assert rc == 0
        payload = json.loads(out_json.read_text())
        assert payload["is_dry_run"] is True
        assert payload["greedy_wins"] is True
        assert len(payload["conditions"]) == 9

        # Without dry-run and unreachable server, exits cleanly with code 2
        args.dry_run = False
        args.server_url = "http://127.0.0.1:59999"
        rc_blocked = asyncio.run(run_decoding_benchmark(args))
        assert rc_blocked == 2
