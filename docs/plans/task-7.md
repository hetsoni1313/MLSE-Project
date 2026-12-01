# Task 7 Plan: Per-Request MBU Logging, Legacy DB Migration & Dashboard Telemetry

## Objective
Compute and log per-request Memory Bandwidth Utilization (`achieved_mbu`) plus hardware provenance (`model_bytes`, `bandwidth_gbps`, `n_prompt_tokens`, `n_output_tokens`) on every local request in `request_logs`, migrate existing SQLite/PostgreSQL schemas cleanly without losing legacy rows, and expose MBU time-series, histogram, and `< 30%` underutilization summaries in the Streamlit dashboard with configurable short-output filtering (`min_output_tokens`, default `16`).

## Files to Touch
- `src/llmops_governance/mbu_analytics.py` (new): safe finite `compute_safe_request_mbu()` (NULL for API/error/zero-TPOT/non-positive bytes), `resolve_local_model_bytes()`, and dashboard `filter_and_summarize_mbu_requests()`.
- `src/llmops_governance/metrics/{models,database}.py`: add `n_output_tokens`, `model_bytes` (`BIGINT`), `bandwidth_gbps`, `achieved_mbu` columns + idempotent migrations.
- `src/llmops_governance/schemas/{metrics,requests}.py`: expose new MBU/token fields on `RequestLogRecord` and `ClassifyResponse`.
- `gateway/backends/{__init__,local}.py`, `gateway/main.py`, `gateway/api/classify.py`: attach `model_bytes` and host `bandwidth_gbps`, compute `achieved_mbu` for local inference cleanly, and log to DB.
- `scripts/migrate_request_logs.py` (new): standalone idempotent schema migration CLI (verified on a copy of `data/benchmark_run.db`).
- `dashboard/services/db_service.py` & `dashboard/pages/latency_throughput.py`: add MBU time-series, histogram, underutilized `< 30%` summary card, and `min_output_tokens` filter (`default: 16`) with short-output noise note.
- `README.md`: document short-output MBU noise and filtering threshold.
- `tests/unit/test_mbu_logging.py` (new): unit + integration + legacy-migration tests.
