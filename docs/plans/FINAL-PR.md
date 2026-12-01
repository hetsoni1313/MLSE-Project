# Pull Request: ML-systems observability upgrade (`develop` -> `main`)

**Title:** `ML-systems observability upgrade`  
**Base Branch:** `main`  
**Head Branch:** `develop`  
**Merge Policy:** Leave unmerged for review. *(Created as Markdown PR artifact per `docs/BLOCKERS.md` because `gh auth status` is unauthenticated; `develop` and all `feat/task-*` branches are pushed to `origin`.)*

---

## Summary
Upgrades the Intelligent LLMOps Platform (`MLSE-Project`) across Tasks 0–7 into an ML-systems observability suite grounded in memory-bandwidth-bound LLM inference theory:

- **Task 0 — Shared Foundation (`feat/task-0-shared-foundation`):** Added `configs/hardware.yaml`, GGUF binary header & KV-cache geometry parser (`src/llmops_governance/hardware.py`), shared async SSE `LlamaStreamClient` (`src/llmops_governance/llama_client.py`), `.env.example`, `.gitignore` result hygiene, and `scripts/measure_bandwidth.py` (measured real Apple M4 STREAM Copy median `84.678 GB/s`, Triad median `51.752 GB/s` in `results/hardware_bandwidth_20261201_091535.json`).
- **Task 1 — Decode Roofline & MBU (`feat/task-1-roofline-benchmark`):** Added `src/llmops_governance/roofline.py`, `scripts/benchmark_roofline.py`, side-by-side `"Hardware Efficiency (Decode MBU)"` panel in `dashboard/pages/cost_intelligence.py` (`include_dry_run=False`), and `"Measure Your Machine"` in `README.md`.
- **Task 2 — Separated TTFT vs TPOT (`feat/task-2-ttft-tpot-metrics`):** Added real streaming TTFT/TPOT timing across all gateway backends, idempotent DB migrations (`ttft_ms`, `tpot_ms`, `total_ms`, `backend`), separated TTFT/TPOT rollback SLOs in `configs/thresholds.yaml` + `RollbackMonitor`, stacked `"Latency Budget Breakdown"` chart in `dashboard/pages/latency_throughput.py`.
- **Task 3 — Speculative Decoding & API Cascade (`feat/task-3-speculative-decoding`):** Added `speculative` settings in `configs/model.yaml`, analytical acceptance speedup math + Mode A (local draft-verify) & Mode B (local-draft -> API cascade) runners in `src/llmops_governance/speculative.py`, `scripts/benchmark_speculative.py`, and `docs/speculative.md`.
- **Task 4 — Explicit Decoding Config & Sweep (`feat/task-4-decoding-strategies`):** Added `decoding` config (`greedy`, `temperature: 0.0` default) forwarding explicit params to `llama.cpp`, per-request `decoding_strategy`/`decoding_params` DB logging, graceful `RequestLogger.stop()` drain, `src/llmops_governance/decoding.py`, and `scripts/benchmark_decoding.py`.
- **Task 5 — Quantization Tradeoff & Statistics (`feat/task-5-quantization-tradeoff`):** Added `src/llmops_governance/quantization.py` (Wilson 95% CI, bootstrap CIs, McNemar exact/chi2 test, `accuracy_per_gb`, `accuracy_per_ms`), `scripts/benchmark_quantization.py` (`--auto-quantize`, `--recompute-from`), and `notebooks/quantization_tradeoff.ipynb`.
- **Task 6 — KV-Cache Context Scaling (`feat/task-6-kv-context-scaling`):** Added `src/llmops_governance/context_scaling.py` (KV bytes/token, `TPOT = a + b*L` OLS fit, crossover `L*`, 2-panel plots), `scripts/benchmark_context_scaling.py`, `n_prompt_tokens` DB/UI logging, context-aware `RollbackMonitor` SLO buckets (`short <= 512`, `medium <= 2048`, `long > 2048`), and bandwidth vs capacity analysis in `docs/methodology.md`.
- **Task 7 — Per-Request MBU & Migration (`feat/task-7-per-request-mbu`):** Added `src/llmops_governance/mbu_analytics.py`, `RequestLog` columns (`n_output_tokens`, `model_bytes` `BIGINT`, `bandwidth_gbps`, `achieved_mbu`), gateway `classify.py` wiring, standalone migration CLI `scripts/migrate_request_logs.py`, and Streamlit MBU time-series, histogram, and `< 30%` `"underutilized"` panel with `min_output_tokens=16` filter.

## Test Results & Validation
See `docs/UPGRADE_SUMMARY.md` for full per-task audit and real vs `--dry-run`/blocked breakdown (`docs/BLOCKERS.md`). All automated checks run cleanly on `develop` prior to opening this PR:
- `ruff check src/ gateway/ evaluation/ tests/ scripts/measure_bandwidth.py scripts/benchmark_*.py scripts/migrate_request_logs.py` -> PASS (0 errors)
- `ruff format --check ...` -> PASS
- `pytest tests/ --cov=src/llmops_governance` -> 184 passed, >=87% coverage
- `bash scripts/validate_project.sh` -> PASS
- `python scripts/migrate_request_logs.py` verified idempotently on a copy of legacy `data/benchmark_run.db` (350 existing rows preserved)
