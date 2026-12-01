# ML-Systems Observability Upgrade Summary

This report summarizes the completed upgrade of `MLSE-Project` from a cost/latency routing dashboard into an ML-systems observability platform grounded in memory-bandwidth decode theory, separated TTFT/TPOT telemetry, statistical rigor, and honest artifact provenance.

## Task Status Audit (Honest Accounting)

| Task | Scope | Status | Verification & Artifacts |
|---|---|---|---|
| **Task 0 — Shared Foundation** | `configs/hardware.yaml`, `src/llmops_governance/hardware.py`, `src/llmops_governance/llama_client.py`, `scripts/measure_bandwidth.py`, `.env.example`, `.gitignore` hygiene | **PASS** | Real host STREAM benchmark run on Apple M4 (`results/hardware_bandwidth_20261201_091535.json`); 24 unit tests (`test_hardware.py`, `test_llama_client.py`). |
| **Task 1 — Memory-Bandwidth Decode & Roofline** | `src/llmops_governance/roofline.py`, `scripts/benchmark_roofline.py`, side-by-side MBU panel on `dashboard/pages/cost_intelligence.py`, `README.md` (`Measure Your Machine`) | **PARTIAL** | Roofline math, GGUF metadata parser, chart/JSON exporters, and `--dry-run` (`results/roofline_dryrun_20261201_091959.json`, `docs/img/roofline_dryrun.png`) PASS; live GGUF sweep awaiting local models + `llama-server` (`docs/BLOCKERS.md`). |
| **Task 2 — Separated TTFT & TPOT Metrics** | Streaming SSE timing across `gateway/backends/*`, `RequestLog` auto-migration (`ttft_ms`, `tpot_ms`, `total_ms`, `backend`), separated TTFT/TPOT `RollbackMonitor` SLOs + `configs/thresholds.yaml`, `latency_budget.py`, Streamlit TTFT/TPOT & stacked budget UI | **PASS** | Gateway integration & unit tests (`tests/unit/test_ttft_tpot.py`, `tests/integration/test_gateway.py`); 0-token/1-token/error edge cases verified. |
| **Task 3 — Speculative Decoding (Mode A) & Cascade Verify (Mode B)** | `configs/model.yaml` (`speculative`), `src/llmops_governance/speculative.py`, `scripts/benchmark_speculative.py`, `docs/speculative.md` | **PARTIAL** | Analytical acceptance/speedup `(1 - alpha^(k+1)) / (1 - alpha)` formulas, Mode A/B runners, and `--dry-run` (`results/speculative_dryrun_20261201_093051.json`) PASS (`test_speculative.py`); live draft/target GGUF & API key runs deferred (`docs/BLOCKERS.md`). |
| **Task 4 — Explicit Decoding Config & Strategy Sweep** | `configs/model.yaml` (`decoding` default `greedy`, `temperature: 0.0`), `RequestLog` logging (`decoding_strategy`, `decoding_params`), graceful `RequestLogger.stop()` drain, `src/llmops_governance/decoding.py`, `scripts/benchmark_decoding.py`, `docs/methodology.md` | **PARTIAL** | Config validation, gateway DB logging, Shannon entropy/distinct-output analytics, and `--dry-run` (`results/decoding_dryrun_20261201_093624.json`, `docs/img/decoding_accuracy_vs_diversity_dryrun.png`) PASS (`test_decoding.py`); live `llama-server` sweep awaiting local model. |
| **Task 5 — Quantization Tradeoff on Banking77** | `src/llmops_governance/quantization.py` (Wilson 95% CI, bootstrap CIs, McNemar exact binomial / chi2, `accuracy_per_gb`, `accuracy_per_ms`, headline formatter), `scripts/benchmark_quantization.py` (`--auto-quantize`, `--recompute-from`), `notebooks/quantization_tradeoff.ipynb`, `docs/methodology.md` | **PARTIAL** | Statistical math, `--recompute-from`, missing-variant exit `2`, and `--dry-run` (`results/quantization_dryrun_20261201_094346.json`, `results/quantization_predictions_dryrun_20261201_094346.json`) PASS (`test_quantization.py`); live `F16`/`Q8_0`/`Q4_K_M` runs awaiting GGUFs + `llama.cpp`. |
| **Task 6 — KV-Cache Growth & Context Scaling** | `src/llmops_governance/context_scaling.py`, `scripts/benchmark_context_scaling.py`, `n_prompt_tokens` schema/API/UI wiring, TPOT/TTFT vs prompt-length dashboard charts, context-aware `RollbackMonitor` buckets (`configs/thresholds.yaml`), bandwidth vs capacity documentation | **PARTIAL** | KV math, linear fit, context-aware rollback SLOs, dashboard panels, and `--dry-run` (`results/context_scaling_dryrun_20261201_095128.json`, `docs/img/context_scaling_dryrun.png`) PASS (`test_context_scaling.py`); live `llama-server` sweep awaiting GGUFs. |
| **Task 7 — Per-Request MBU Logging & Migration** | `src/llmops_governance/mbu_analytics.py`, `RequestLog` columns (`n_output_tokens`, `model_bytes` `BIGINT`, `bandwidth_gbps`, `achieved_mbu`), `gateway/backends/local.py` & `classify.py` wiring, `scripts/migrate_request_logs.py`, dashboard MBU time-series / histogram / `< 30%` `"underutilized"` filter (`min_output_tokens: 16`) | **PASS** | Safe finite MBU computation, live gateway local vs API DB logging (`tests/unit/test_mbu_logging.py`), idempotent migration verified on a copy of legacy `data/benchmark_run.db` (350 rows preserved with `NULL`s), and Streamlit telemetry rendering PASS. |

## Measured Hardware Baseline (Real Run on Host)

Measured directly via `python scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --warmup 2 --update-config` ([`results/hardware_bandwidth_20261201_091535.json`](results/hardware_bandwidth_20261201_091535.json)):
- **Host:** Apple M4 (10 logical cores, 16.0 GiB unified LPDDR5X memory, `Darwin 27.0.0`, `arm64`, Python 3.13.5)
- **Configured Theoretical Peak (`configs/hardware.yaml`):** `120.0 GB/s`
- **Measured NumPy STREAM Copy Median:** `84.678 GB/s` (max `87.734 GB/s`; samples `[87.734, 83.285, 72.644, 87.397, 84.678, 81.359, 87.675]`)
- **Measured NumPy STREAM Triad Median:** `51.752 GB/s` (max `52.224 GB/s`)

No LLM inference metrics from `--dry-run` artifacts are presented as real measurements anywhere in docs or dashboard panels; [`dashboard/pages/cost_intelligence.py`](dashboard/pages/cost_intelligence.py) loads `include_dry_run=False` so `--dry-run` JSONs never leak into live dashboard charts.

## Known External Blockers

See [`docs/BLOCKERS.md`](docs/BLOCKERS.md) for full details and ready-to-run commands:
1. No `.gguf` model files under `~/.cache/llmops-governance/models/` (`F16`, `Q8_0`, `Q4_K_M`, draft).
2. `llama-server` and `llama-quantize` are not installed in `PATH` (`brew install llama.cpp`).
3. `OPENAI_API_KEY` is unset (`.env` absent; gateway uses `MockBaselineBackend`).
4. `gh auth status` is unauthenticated, so branch pushes succeeded via HTTPS git credentials and PR bodies are saved under `docs/plans/`.
