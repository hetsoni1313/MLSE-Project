# Task 6 Plan: KV Cache Growth & Context-Length Scaling

## Objective
Measure and model how decode TPOT and prefill TTFT scale with prompt context length (`128..4096` tokens) due to per-token KV-cache reads during autoregressive decoding, distinguish memory-bandwidth bottlenecks from memory-capacity bottlenecks, wire `n_prompt_tokens` through logging and dashboard analytics, and make `RollbackMonitor` TPOT SLOs context-aware.

## Files to Touch
- `src/llmops_governance/context_scaling.py` (new): GGUF KV-byte sizing, analytical TPOT predictor `(model_bytes + kv_bytes * context_len) / bandwidth`, KV-crossover context length `L*`, linear fit `TPOT = a + b * context_len`, prompt-length bucket classifier (`short`/`medium`/`long`), dashboard scaling aggregation, and matplotlib plot.
- `scripts/benchmark_context_scaling.py` (new): sweeps `--lengths 128 256 512 1024 2048 4096` with warmup discarded + `>= 5` timed repeats at fixed output length, saves envelope JSON under `results/` + `docs/img/context_scaling*.png`, supports `--dry-run` and honest exit `2` when `llama-server`/model absent.
- `configs/thresholds.yaml` & `src/llmops_governance/config/settings.py`: add `thresholds.rollback.context_buckets` (`short`, `medium`, `long`) preserving default `150 ms` short-context threshold.
- `gateway/resilience/rollback.py` & `gateway/main.py`: evaluate bucketed `p95_tpot` SLOs when context buckets are configured and sufficient samples exist, falling back cleanly to `max_p95_tpot_ms`.
- `src/llmops_governance/metrics/{models,database}.py`, `src/llmops_governance/schemas/requests.py`, `gateway/api/classify.py`: log & expose `n_prompt_tokens` (mapped cleanly with `input_tokens`) with idempotent DB migration.
- `dashboard/services/db_service.py` & `dashboard/pages/latency_throughput.py`: plot TTFT and TPOT scaling vs prompt length.
- `docs/methodology.md` & `docs/DECISIONS.md`: document KV scaling math and bandwidth vs capacity bottleneck analysis.
- `tests/unit/test_context_scaling.py` (new): unit tests covering KV byte math, regression fit, crossover, bucketed rollback SLOs, prompt-length aggregation, and CLI dry-run/missing modes.
