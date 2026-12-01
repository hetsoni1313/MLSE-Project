# Engineering Decisions Log

Decisions recorded autonomously while upgrading `MLSE-Project` into an ML-systems observability platform.

## D01 — Target Hardware & Memory Bandwidth Baseline (Apple Silicon M4)
- **Context:** Development/benchmark machine is a MacBook Air M4 (Apple Silicon ARM64, 16 GB unified memory, macOS). No pre-existing `configs/hardware.yaml` existed.
- **Decision:** Add `configs/hardware.yaml` defaulting `peak_bandwidth_gbps: 120.0` (Apple M4 standard unified-memory bandwidth spec: 120 GB/s) and `bandwidth_source: "configured_peak"` (`"configured_peak"` vs `"measured_stream"`). Document explicitly that theoretical LPDDR5X peak (120 GB/s) exceeds achievable single-process Python/NumPy STREAM copy bandwidth, and allow `--bandwidth-source` / `--bandwidth-gbps` override across scripts.
- **Reversibility:** Config-only in `configs/hardware.yaml`.

## D02 — Existing `configs/model.yaml` vs Qwen2.5 Alignment
- **Context:** `configs/model.yaml` originally listed `Meta-Llama-3-8B-Instruct.Q4_K_M.gguf`, while `training/config.yaml`, `scripts/start_server.sh`, `compose.yaml`, and `serving/model_loader.py` target fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` (`qwen2.5-1.5b-instruct-q4_k_m.gguf`).
- **Decision:** Keep existing top-level keys compatible with `ModelSettings`, update default serving filename documentation/fallbacks cleanly where non-breaking, and preserve default `greedy` (`temperature: 0.0`) decoding semantics (`top_k: 40`, `top_p: 0.95`, `seed: 42` stored under `decoding:` while `strategy: greedy` triggers deterministic `temperature=0.0` / `top_k=1` / `top_p=1.0` when sent to llama.cpp).
- **Reversibility:** Config/code default, overrideable via `configs/model.yaml` or CLI args.

## D03 — Missing Local Models / `llama.cpp` / API Keys / `gh` Auth Handling
- **Context:** At upgrade start:
  1. Neither `llama-server` nor `llama-quantize` was installed, and no `.gguf` files existed under `~/.cache/llmops-governance/models/` (user indicated existing fine-tuned GGUFs reside externally).
  2. No `OPENAI_API_KEY` was set (`MockBaselineBackend` is used).
  3. `gh auth status` was not authenticated (though `git push origin` works via credential helper).
- **Decision:** Implement full real code paths for `llama.cpp` SSE streaming, GGUF metadata parsing, quantization/speculative/context benchmarks, plus clearly labeled `--dry-run` / in-process mock SSE server support so every pipeline and edge case is end-to-end verified in code and CI. Never present `--dry-run` outputs as real model measurements; record exact gaps and rerun commands in `docs/BLOCKERS.md`. Use git push + `docs/plans/<task-id>-PR.md` when `gh` is unauthenticated.

## D04 — Results Directory & `.gitignore` Hygiene
- **Context:** Prompt requires saving raw outputs under `results/` while keeping `.gitignore` covering `.env`, `*.gguf`, and large results.
- **Decision:** Track compact benchmark summary JSONs, charts (`docs/img/*.png`), and verified run outputs in `results/` while ignoring large raw dumps (`results/**/*_raw*.jsonl`, `results/**/*predictions_full*.json`, `results/*.csv`, `*.gguf`, `.env`) in `.gitignore`. Always include `timestamp`, `hardware`, `model_file`, `git_sha`, and `is_dry_run` in every file saved under `results/`.

## D05 — Backward-Compatible Gateway & Database Evolution (Tasks 2, 6, 7)
- **Context:** Existing SQLite DBs (`data/benchmark_run.db`, `data/demo_resilience.db`) already contain rows under the legacy `request_logs` schema, and existing tests expect `latency_ms` in `ClassifyResponse` and `MetricsSummary`.
- **Decision:** Keep `latency_ms` intact (`latency_ms == total_ms`) everywhere alongside new nullable columns (`ttft_ms`, `tpot_ms`, `total_ms`, `backend`, plus Task 7 MBU fields). Provide automatic idempotent column migration in `DatabaseManager` and an explicit CLI migration helper script (`scripts/migrate_request_logs.py`), leaving legacy rows with `NULL` for new columns.

## D06 — Rollback Threshold Migration from Single `max_p95_latency_ms` to TTFT + TPOT SLOs (Task 2)
- **Context:** Total request latency mixes prefill (`ttft_ms`) and decode (`tpot_ms`), hiding whether regressions stem from prompt-processing saturation or memory-bandwidth decode degradation.
- **Decision:** Migrate `configs/thresholds.yaml` (`thresholds.rollback`) and `RollbackMonitor` to check `max_p95_ttft_ms` (default `3000 ms`, `trigger="p95_ttft"`) and `max_p95_tpot_ms` (default `150 ms`, `trigger="p95_tpot"`) when numeric samples >= 10 exist, while keeping `max_p95_latency_ms` (`5000 ms`, `trigger="p95_latency"`) active so legacy callers, un-migrated logs, and existing tests continue working without breakage. Also fixes `Settings.from_yaml()` to correctly read `thresholds.rollback` from nested YAML.

## D07 — Context-Aware TPOT Rollback Buckets (Task 6)
- **Context:** Decode TPOT grows linearly with prompt length `L` as the KV cache is streamed from unified memory (`bytes_read = W + KV_per_token * L`). A flat `150 ms` TPOT SLO calibrated for short Banking77 prompts would trigger false-positive rollbacks on long-context workloads even when decode efficiency is healthy.
- **Decision:** Add `thresholds.rollback.context_buckets` in `configs/thresholds.yaml` (`short <= 512: 150 ms`, `medium <= 2048: 200 ms`, `long > 2048: 300 ms`). `RollbackMonitor` checks per-bucket p95 TPOT (`trigger="p95_tpot_<bucket>"`) whenever a bucket has >= 10 samples, keeping default short-context thresholds unchanged and falling back to flat `max_p95_tpot_ms` only when no bucket has >= 10 samples or `context_buckets` is omitted.
