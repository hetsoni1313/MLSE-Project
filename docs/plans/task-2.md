# Task 2 Plan: Separate TTFT & TPOT Instrumentation

## Objective
Split single end-to-end latency (`latency_ms`) into streaming-measured `ttft_ms`, `tpot_ms = (total_ms - ttft_ms) / max(n_output_tokens - 1, 1)`, and `total_ms` across both local `llama.cpp` and commercial API backends, tagged by `backend`, while preserving backward-compatible `latency_ms`.

## Files to Touch
- `configs/thresholds.yaml` & `src/llmops_governance/config/settings.py`: add `max_p95_ttft_ms` and `max_p95_tpot_ms` while retaining `max_p95_latency_ms`.
- `gateway/backends/__init__.py`, `local.py`, `baseline.py`, `fault_injection.py`:
  - `LocalModelBackend` streams via shared `LlamaStreamClient`.
  - `BaselineAPIBackend` streams OpenAI SSE `/chat/completions` (`stream=True`) to timestamp first token; `MockBaselineBackend` sets tagged synthetic timings.
  - Handle 0-token (`ttft_ms=None, tpot_ms=None`), 1-token (`tpot_ms=None`), errors/timeouts (`ttft_ms=None, tpot_ms=None`).
- `src/llmops_governance/schemas/{requests,metrics}.py`: add `ttft_ms`, `tpot_ms`, `total_ms`, `backend`, `input_tokens`/`output_tokens` while keeping `latency_ms`.
- `src/llmops_governance/metrics/{models,database,repository,collector}.py`:
  - Add columns (`ttft_ms`, `tpot_ms`, `total_ms`, `backend`) + idempotent `ALTER TABLE` schema migration helper in `DatabaseManager.initialize()`.
  - Track per-backend p50/p95 of TTFT & TPOT in `MetricsCollector` and `RequestLogRepository`.
- `gateway/api/{classify,metrics_api}.py`, `gateway/resilience/{fallback,rollback}.py`, `gateway/main.py`:
  - Propagate `ttft_ms`, `tpot_ms`, `total_ms`, `backend`.
  - Add `max_p95_ttft_ms` and `max_p95_tpot_ms` rollback evaluation alongside `max_p95_latency_ms`.
- `dashboard/services/db_service.py` & `dashboard/pages/latency_throughput.py`:
  - Show p50/p95 of TTFT and TPOT separately per backend, plus a **"Latency Budget" stacked bar chart** (`total ≈ TTFT + (n_tokens-1) * TPOT`).
- `docs/DECISIONS.md` & `docs/methodology.md`: document rollback threshold migration & noisy short-output Banking77 TPOT note.
- Tests: `tests/unit/test_ttft_tpot.py` (stream edge cases, DB schema migration, collector/rollback TTFT+TPOT tests).

## Acceptance Criteria
1. Streaming TTFT/TPOT handles multi-token, 1-token (`tpot_ms=None`), 0-token (`ttft_ms=None, tpot_ms=None`), and errors/timeouts.
2. Both `local` and `baseline` backends log `ttft_ms`, `tpot_ms`, `total_ms`, `backend`, and backward-compatible `latency_ms`.
3. Existing SQLite/DB schemas migrate cleanly without data loss.
4. Dashboard displays separate TTFT/TPOT p50/p95 per backend and stacked latency budget view.
5. Rollback thresholds support TTFT and TPOT with migration documented in `docs/DECISIONS.md`.
6. All lint and tests pass.
