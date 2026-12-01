# Implementation Decisions

## 1. Python Compatibility
Developed and tested on Python 3.13.5 (Apple Silicon ARM64), with `pyproject.toml` supporting Python `>= 3.11` for portability.

## 2. Dual Database Support (SQLite & PostgreSQL)
PostgreSQL (`asyncpg`) is configured for multi-container Docker Compose deployments, while local development and tests use zero-setup SQLite (`aiosqlite`) via `DatabaseManager`.

## 3. Mock Baseline Fallback
When `OPENAI_API_KEY` is unset, `MockBaselineBackend` provides deterministic keyword-based predictions so the gateway, routing policies, and CI run offline without fabricating live API metrics.

## 4. Async-First Architecture
FastAPI, `httpx` SSE streaming, SQLAlchemy 2.0 async sessions, and background `asyncio.Queue` request logging (`RequestLogger`) ensure DB writes never block inference latency. On shutdown, `RequestLogger.stop()` enqueues a sentinel to drain queued records cleanly before closing the engine.

## 5. Runtime Validation & Deterministic Routing
Request/response payloads and settings use Pydantic v2 (`Settings.from_yaml()` reads nested YAML configs cleanly). Sticky routing maps SHA-256 hashes of `user_id` into `[0, 100)` buckets for reproducible traffic splits without shared state.

## 6. Resilience & Rollback Safety Guards
- Circuit breaker state machine (`CLOSED` -> `OPEN` -> `HALF_OPEN`) isolates local server outages.
- Instant failover to the commercial API prevents client 5xx errors during local failures.
- Automatic rollback is guarded by sample minimums (`min_labelled_samples`) and requires explicit admin recovery (`POST /admin/reset-rollback`).

## 7. Fault Injection Isolation
Fault injection wraps only the local backend and is disabled unless `FAULT_INJECTION_ENABLED=true`.

## 8. Cost & Break-Even Modeling
Commercial API cost uses exact token counts weighted by `configs/pricing.yaml` rates (`$0.15/1M` input, `$0.60/1M` output default); local cost models amortized hardware hourly cost over throughput (`Q*` break-even calculation in `evaluation/cost.py`).

## 9. Model Artifacts Outside Git
Large `.gguf` weights, `.env`, raw experiment dumps, and local SQLite `.db` files are excluded in `.gitignore`, with models resolved under `~/.cache/llmops-governance/models/` (`MODEL_CACHE_DIR`).

## 10. Hardware Memory-Bandwidth Baseline (Apple M4)
`configs/hardware.yaml` specifies the Apple M4 LPDDR5X peak (`120.0 GB/s`) alongside measured NumPy STREAM bandwidth (`84.678 GB/s` Copy median, `51.752 GB/s` Triad median), with selectable `bandwidth_source` (`configured_peak` vs `measured_stream`) for MBU calculations.

## 11. Separated TTFT / TPOT & Context-Aware Rollback SLOs
Streaming SSE timing separates prefill latency (`ttft_ms`) from decode latency (`tpot_ms`), logging both alongside `backend` and `n_prompt_tokens`. Because decode TPOT rises linearly with KV-cache length `L` (`(W + KV * L) / BW`), `RollbackMonitor` evaluates TPOT against configured `context_buckets` in `configs/thresholds.yaml` (`short <= 512: 150 ms`, `medium <= 2048: 200 ms`, `long > 2048: 300 ms`) when sufficient bucket samples exist, preventing false rollbacks on long-context requests while keeping flat `max_p95_latency_ms` fallback intact.

## 12. Deterministic Greedy Default for Classification
`configs/model.yaml` sets `decoding.strategy: greedy` (`temperature: 0.0`, `seed: 42`) and forwards explicit parameters to `llama.cpp`, logging `decoding_strategy` and `decoding_params` per request for reproducible intent classification across 77 canonical Banking77 labels.

## 13. Backward-Compatible Schema Evolution & Provenance
New telemetry columns (`n_prompt_tokens`, `n_output_tokens`, `ttft_ms`, `tpot_ms`, `total_ms`, `model_bytes`, `bandwidth_gbps`, `achieved_mbu`, `backend`, `decoding_strategy`, `decoding_params`) are nullable and applied idempotently via `DatabaseManager` and `scripts/migrate_request_logs.py`, preserving legacy rows with `NULL`s. Saved JSON benchmarks under `results/` record timestamp, git SHA, hardware metadata, model path, and `is_dry_run` status.
