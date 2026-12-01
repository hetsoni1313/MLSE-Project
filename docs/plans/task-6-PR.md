# PR: Task 6 — KV Cache Growth & Context-Length Scaling (`feat/task-6-kv-context-scaling` -> `develop`)

## Summary
- Implemented `src/llmops_governance/context_scaling.py` computing per-token KV cache bytes from GGUF metadata (or Qwen2.5-1.5B reference fallback), theoretical TPOT growth `(model_bytes + kv_bytes * context_len) / bandwidth`, KV-vs-weights crossover length `L*`, linear scaling fit `TPOT = a + b * context_len`, prompt-length bucketing (`short`/`medium`/`long`), and 2-panel context-scaling plots.
- Added `scripts/benchmark_context_scaling.py` sweeping prompt lengths `128..4096` with warmup discarded and `>= 5` timed repeats (`--dry-run` + honest missing-artifact exit `2`).
- Added `n_prompt_tokens` telemetry across `RequestLog` (+ DB migration), `ClassifyResponse`, `gateway/api/classify.py`, and `DashboardDB`.
- Upgraded `dashboard/pages/latency_throughput.py` with TTFT & TPOT vs prompt-length scaling charts and bucket summary table.
- Made `RollbackMonitor` and `configs/thresholds.yaml` context-aware (`context_buckets` short/medium/long, preserving default `150 ms` short-context threshold).
- Documented bandwidth bottleneck vs capacity bottleneck analysis in `docs/methodology.md` and `docs/DECISIONS.md` (`D07`).

## How to Run
```bash
# Live sweep against llama-server
python scripts/benchmark_context_scaling.py --model Q4_K_M --lengths 128 256 512 1024 2048 4096 --repeats 5

# Dry-run pipeline verification
python scripts/benchmark_context_scaling.py --lengths 128 256 512 1024 2048 4096 --repeats 5 --dry-run
```

## Status & Limitations
- Local GGUF files and `llama-server` are absent in the workspace (`docs/BLOCKERS.md`); `--dry-run` verified the sweep, linear scaling fit, chart (`docs/img/context_scaling_dryrun.png`), and unit tests cleanly.
