"""Unit tests for roofline analytics, MBU, speedup math, and chart rendering."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

from llmops_governance.hardware import compute_mbu
from llmops_governance.roofline import (
    build_variant_metrics,
    compute_speedups_and_verdict,
    compute_tpot_summary,
    load_latest_roofline_report,
    plot_roofline_chart,
    render_markdown_table,
)


class TestRooflineMath:
    def test_synthetic_mbu_and_speedup(self) -> None:
        bandwidth_gbps = 100.0
        # Ideal TPOT at 100 GB/s: F16 (3 GB)=30ms, Q8_0 (1.5 GB)=15ms, Q4_K_M (0.75 GB)=7.5ms
        f16 = build_variant_metrics(
            variant="F16",
            model_path="f16.gguf",
            model_bytes=3_000_000_000,
            tpot_samples_ms=[30.0, 30.0, 30.0],
            bandwidth_gbps=bandwidth_gbps,
        )
        q8 = build_variant_metrics(
            variant="Q8_0",
            model_path="q8.gguf",
            model_bytes=1_500_000_000,
            tpot_samples_ms=[15.0, 15.0, 15.0],
            bandwidth_gbps=bandwidth_gbps,
        )
        q4 = build_variant_metrics(
            variant="Q4_K_M",
            model_path="q4.gguf",
            model_bytes=750_000_000,
            tpot_samples_ms=[12.0, 12.0, 12.0],  # Slower than ideal 7.5ms due to dequant overhead
            bandwidth_gbps=bandwidth_gbps,
        )

        assert f16.mbu is not None
        assert math.isclose(f16.mbu, 1.0, rel_tol=1e-6)
        assert q4.mbu is not None
        assert math.isclose(q4.mbu, compute_mbu(750_000_000, 12.0, 100.0) or 0.0, rel_tol=1e-6)
        assert math.isclose(q4.mbu, 0.625, rel_tol=1e-6)

        ranked, verdict, explanation = compute_speedups_and_verdict(
            [f16, q8, q4],
            baseline_name="F16",
        )
        assert ranked[1].predicted_speedup == 2.0
        assert ranked[1].measured_speedup == 2.0
        assert ranked[2].predicted_speedup == 4.0
        assert ranked[2].measured_speedup == 2.5
        assert ranked[2].speedup_gap_pct is not None
        assert math.isclose(ranked[2].speedup_gap_pct, 37.5, rel_tol=1e-6)
        assert "Q4_K_M predicted speedup 4.00x vs measured 2.50x" in verdict
        assert "dequantization" in explanation.lower()

    def test_tpot_summary_stats_and_empty(self) -> None:
        empty = compute_tpot_summary([])
        assert empty["mean"] is None
        assert empty["median"] is None

        stats = compute_tpot_summary([10.0, 12.0, 14.0, 16.0, 18.0])
        assert stats["mean"] == 14.0
        assert stats["median"] == 14.0
        assert stats["p95"] == 18.0
        assert stats["std"] is not None
        assert stats["std"] > 0

    def test_markdown_table_and_chart(self, tmp_path: Path) -> None:
        q8 = build_variant_metrics(
            variant="Q8_0",
            model_path="q8.gguf",
            model_bytes=1_650_000_000,
            tpot_samples_ms=[20.0, 21.0, 22.0],
            bandwidth_gbps=120.0,
        )
        q4 = build_variant_metrics(
            variant="Q4_K_M",
            model_path="q4.gguf",
            model_bytes=986_000_000,
            tpot_samples_ms=[13.0, 13.5, 14.0],
            bandwidth_gbps=120.0,
        )
        variants, _, _ = compute_speedups_and_verdict([q8, q4], baseline_name="Q8_0")
        table = render_markdown_table(variants)
        assert "| Q8_0 |" in table
        assert "| Q4_K_M |" in table

        chart = plot_roofline_chart(variants, 120.0, tmp_path / "roofline.png")
        assert chart.exists()
        assert chart.stat().st_size > 1024

    def test_load_latest_roofline_filters_dry_run(self, tmp_path: Path) -> None:
        dry_file = tmp_path / "roofline_dryrun_20261201.json"
        dry_file.write_text(json.dumps({"is_dry_run": True, "variants": [{"variant": "Q4"}]}))
        assert load_latest_roofline_report(tmp_path, include_dry_run=False) is None
        loaded_dry = load_latest_roofline_report(tmp_path, include_dry_run=True)
        assert loaded_dry is not None
        assert loaded_dry["is_dry_run"] is True

        real_file = tmp_path / "roofline_20261201.json"
        real_file.write_text(json.dumps({"is_dry_run": False, "variants": [{"variant": "F16"}]}))
        loaded_real = load_latest_roofline_report(tmp_path, include_dry_run=False)
        assert loaded_real is not None
        assert loaded_real["is_dry_run"] is False

    def test_benchmark_roofline_dry_run_and_missing_models(self, tmp_path: Path) -> None:
        from scripts.benchmark_roofline import run_roofline

        out_json = tmp_path / "roofline_out.json"
        out_png = tmp_path / "roofline.png"
        args = argparse.Namespace(
            models=["Q8_0", "Q4_K_M"],
            n_predict=8,
            prompt_len=16,
            repeats=2,
            warmup=1,
            bandwidth_gbps=120.0,
            bandwidth_source=None,
            baseline="Q8_0",
            model_dir=str(tmp_path),
            server_url="http://127.0.0.1:8081",
            threads=4,
            n_gpu_layers=0,
            out=str(out_json),
            chart_out=str(out_png),
            dry_run=True,
        )
        rc = asyncio.run(run_roofline(args))
        assert rc == 0
        assert out_json.exists()
        assert out_png.exists()
        data = json.loads(out_json.read_text())
        assert data["is_dry_run"] is True
        assert len(data["variants"]) == 2

        # Without dry-run and missing GGUFs, script exits cleanly with status 2
        args.dry_run = False
        rc_blocked = asyncio.run(run_roofline(args))
        assert rc_blocked == 2
