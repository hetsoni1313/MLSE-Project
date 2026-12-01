# PR: Task 2 — Separate TTFT & TPOT Instrumentation (`feat/task-2-ttft-tpot-metrics` -> `develop`)

## Summary
- Separated end-to-end latency into streaming `ttft_ms` (first non-empty delta chunk), `tpot_ms = (total_ms - ttft_ms) / max(n_output_tokens - 1, 1)`, and `total_ms` across `LocalModelBackend` (shared `LlamaStreamClient`), `BaselineAPIBackend` (OpenAI SSE streaming), and `MockBaselineBackend`, tagged by `backend`.
- Handled edge cases cleanly: 0-token output (`ttft_ms=None, tpot_ms=None`), 1-token output (`tpot_ms=None`), HTTP errors, and timeouts.
- Preserved backward-compatible `latency_ms` across `ClassifyResponse`, `RequestLog`, `MetricsCollector`, `GET /metrics`, and `RollbackMonitor`.
- Migrated `configs/thresholds.yaml` (`max_p95_ttft_ms`, `max_p95_tpot_ms`) and `RollbackMonitor`, documented in `docs/DECISIONS.md` (D06), plus fixed `Settings.from_yaml()` nested threshold lookup.
- Added idempotent DB column migration in `DatabaseManager.initialize()`.
- Upgraded `dashboard/pages/latency_throughput.py` with separate p50/p95 TTFT & TPOT per backend plus stacked **Latency Budget Breakdown (`total ≈ TTFT + (n_tokens - 1) × TPOT`)** via `src/llmops_governance/metrics/latency_budget.py`.
- Documented why short Banking77 responses make per-request TPOT noisy vs Task 1 controlled roofline measurements in `docs/methodology.md`.

## How to Run
```bash
venv/bin/pytest tests/unit/test_ttft_tpot.py tests/integration/test_gateway.py -v
venv/bin/python -m streamlit run dashboard/app.py --server.port 8501
```

## Verification Results
- All 162 unit/routing/resilience/integration tests pass.
- `ruff check` and `ruff format --check` pass with 0 issues.
- Tested legacy SQLite DB migration preserving existing rows with `NULL` for new columns.

## Limitations
- Live OpenAI API streaming requires `OPENAI_API_KEY` and live local llama.cpp streaming requires `llama-server` + GGUF model (`docs/BLOCKERS.md`); both streaming parsers are thoroughly exercised via mocked SSE transports.
