# PR: Task 7 — Per-Request MBU Logging, Legacy DB Migration & Dashboard Telemetry (`feat/task-7-per-request-mbu` -> `develop`)

## Summary
- Added `src/llmops_governance/mbu_analytics.py` (`compute_safe_request_mbu`, `resolve_local_model_bytes`, `filter_and_summarize_mbu_requests`), guaranteeing finite MBU (`None` rather than `inf`/`NaN` on API/mock/error/`tpot_ms <= 0` or missing model bytes).
- Extended `RequestLog` (+ `n_output_tokens`, `model_bytes` `BIGINT`, `bandwidth_gbps`, `achieved_mbu`), `RequestLogRecord`, `ClassifyResponse`, `DatabaseManager` auto-migration, `LocalModelBackend`, `gateway/main.py`, and `gateway/api/classify.py`.
- Added standalone idempotent migration CLI `scripts/migrate_request_logs.py` (tested on a copy of legacy `data/benchmark_run.db`).
- Upgraded `dashboard/services/db_service.py` and `dashboard/pages/latency_throughput.py` with per-request MBU time-series, histogram, median MBU, `< 30%` MBU `"underutilized"` flagging, interactive `min_output_tokens` slider (default `16`), and short-output noise explanation.
- Added comprehensive tests in `tests/unit/test_mbu_logging.py`.

## How to Run
```bash
# Migrate an existing SQLite/PostgreSQL database without losing legacy rows
python scripts/migrate_request_logs.py --database-url sqlite:///./data/benchmark_run.db
```
