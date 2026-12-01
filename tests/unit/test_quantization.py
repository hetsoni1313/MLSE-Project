"""Unit tests for quantization statistical tradeoffs and recomputation."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
from scripts.benchmark_quantization import (
    recompute_from_predictions_file,
    run_quantization_benchmark,
)

from llmops_governance.quantization import (
    bootstrap_accuracy_ci,
    bootstrap_accuracy_delta_ci,
    compute_pairwise_and_headline,
    evaluate_variant_predictions,
    mcnemar_test,
    render_quantization_markdown_table,
    wilson_confidence_interval,
)


def test_wilson_confidence_interval_bounds() -> None:
    lo, hi = wilson_confidence_interval(90, 100)
    assert 0.80 < lo < 0.90 < hi < 0.96
    assert wilson_confidence_interval(0, 0) == (0.0, 0.0)


def test_bootstrap_accuracy_ci_and_delta_ci() -> None:
    flags_a = [True] * 18 + [False] * 2
    flags_b = [True] * 14 + [False] * 6
    lo, hi = bootstrap_accuracy_ci(flags_a, n_resamples=500, seed=42)
    assert 0.70 <= lo <= 0.90 <= hi <= 1.0

    d_lo, d_hi = bootstrap_accuracy_delta_ci(flags_a, flags_b, n_resamples=500, seed=42)
    assert d_lo <= -0.20 <= d_hi
    assert bootstrap_accuracy_ci([]) == (0.0, 0.0)
    assert bootstrap_accuracy_delta_ci([True], [True, False]) == (0.0, 0.0)


def test_mcnemar_test_zero_exact_and_chi2_branches() -> None:
    same = mcnemar_test([True, False, True], [True, False, True])
    assert same["discordant_pairs"] == 0
    assert same["p_value"] == 1.0
    assert same["significant_at_0_05"] is False

    # Small discordant count (<= 25) uses exact binomial
    a_small = [True] * 20 + [False] * 2
    b_small = [True] * 10 + [False] * 10 + [True] * 2
    res_small = mcnemar_test(a_small, b_small)
    assert res_small["method"] == "exact_binomial"
    assert res_small["discordant_pairs"] == 12
    assert res_small["p_value"] < 0.05

    # Large discordant count (> 25) uses continuity-corrected chi2
    a_large = [True] * 35 + [False] * 5
    b_large = [False] * 35 + [True] * 5
    res_large = mcnemar_test(a_large, b_large)
    assert res_large["method"] == "chi2_continuity_corrected"
    assert res_large["discordant_pairs"] == 40
    assert res_large["significant_at_0_05"] is True

    with pytest.raises(ValueError, match="equal length"):
        mcnemar_test([True], [True, False])


def test_evaluate_variant_pairwise_and_headline() -> None:
    recs_f16 = [
        {
            "ground_truth": "change_pin",
            "prediction": "change_pin",
            "tpot_ms": 20.0,
            "total_ms": 100.0,
            "tokens_per_second": 50.0,
        },
        {
            "ground_truth": "card_arrival",
            "prediction": "card_arrival",
            "tpot_ms": 20.0,
            "total_ms": 100.0,
            "tokens_per_second": 50.0,
        },
        {
            "ground_truth": "lost_or_stolen_card",
            "prediction": "lost_or_stolen_card",
            "tpot_ms": 20.0,
            "total_ms": 100.0,
            "tokens_per_second": 50.0,
        },
    ]
    recs_q4 = [
        {
            "ground_truth": "change_pin",
            "prediction": "change_pin",
            "tpot_ms": 10.0,
            "total_ms": 50.0,
            "tokens_per_second": 100.0,
        },
        {
            "ground_truth": "card_arrival",
            "prediction": "card_arrival",
            "tpot_ms": 10.0,
            "total_ms": 50.0,
            "tokens_per_second": 100.0,
        },
        {
            "ground_truth": "lost_or_stolen_card",
            "prediction": "pin_blocked",
            "tpot_ms": 10.0,
            "total_ms": 50.0,
            "tokens_per_second": 100.0,
        },
    ]
    s_f16 = evaluate_variant_predictions(
        variant="F16",
        model_path="f16.gguf",
        model_bytes=3_000_000_000,
        records=recs_f16,
        bandwidth_gbps=100.0,
    )
    s_q4 = evaluate_variant_predictions(
        variant="Q4_K_M",
        model_path="q4.gguf",
        model_bytes=1_000_000_000,
        records=recs_q4,
        bandwidth_gbps=100.0,
    )
    assert s_f16["accuracy_per_gb"] == pytest.approx(1.0 / 3.0, rel=1e-3)
    assert s_q4["accuracy_per_ms"] == pytest.approx((2 / 3) / 10.0, rel=1e-3)

    cleaned, pairwise, headline = compute_pairwise_and_headline([s_f16, s_q4])
    assert "F16_vs_Q4_K_M" in pairwise
    assert "3.00x smaller" in headline
    assert "2.00x faster" in headline
    assert all("_correct_flags" not in item for item in cleaned)

    md = render_quantization_markdown_table([*cleaned, {"variant": "Q8_0", "status": "missing"}])
    assert "Q8_0 | — | MISSING" in md


@pytest.mark.asyncio
async def test_quantization_cli_dry_run_recompute_and_missing(tmp_path: Path) -> None:
    out_summary = tmp_path / "summary.json"
    out_raw = tmp_path / "raw.json"
    rc = await run_quantization_benchmark(
        Namespace(
            models=["F16", "Q4_K_M"],
            dataset="tests/fixtures/golden_sample.json",
            limit=12,
            seed=42,
            baseline="F16",
            model_dir=str(tmp_path),
            auto_quantize=False,
            bandwidth_gbps=100.0,
            bandwidth_source=None,
            server_url="http://127.0.0.1:8081",
            threads=4,
            n_gpu_layers=0,
            out=str(out_summary),
            raw_predictions_out=str(out_raw),
            recompute_from="",
            dry_run=True,
        )
    )
    assert rc == 0
    assert out_summary.exists()
    assert out_raw.exists()
    payload = json.loads(out_summary.read_text())
    assert payload["is_dry_run"] is True
    assert "Q4_K_M (vs F16)" in payload["headline"]

    recomputed = recompute_from_predictions_file(out_raw, bandwidth_gbps=100.0, seed=42)
    assert recomputed["headline"] == payload["headline"]

    rc_missing = await run_quantization_benchmark(
        Namespace(
            models=["F16", "Q4_K_M"],
            dataset="tests/fixtures/golden_sample.json",
            limit=5,
            seed=42,
            baseline="F16",
            model_dir=str(tmp_path / "nonexistent"),
            auto_quantize=False,
            bandwidth_gbps=100.0,
            bandwidth_source=None,
            server_url="http://127.0.0.1:8081",
            threads=4,
            n_gpu_layers=0,
            out=str(tmp_path / "miss.json"),
            raw_predictions_out=str(tmp_path / "miss_raw.json"),
            recompute_from="",
            dry_run=False,
        )
    )
    assert rc_missing == 2
