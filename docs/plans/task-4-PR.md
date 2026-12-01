# PR: Task 4 — Decoding Strategy Config, Per-Request Logging & Benchmark (`feat/task-4-decoding-strategies` -> `develop`)

## Summary
- Added `decoding` config section to `configs/model.yaml` (`strategy: greedy`, `temperature: 0.0`, `top_k: 40`, `top_p: 0.95`, `seed: 42`) and `DecodingSettings` (`to_llama_params()`) to `Settings`, forwarding explicit decoding parameters directly to `llama.cpp`.
- Added `decoding_strategy` and `decoding_params` columns to `RequestLog` (+ automatic DB migration in `DatabaseManager`), `ClassifyResponse`, and `RequestLogRecord`.
- Updated `gateway/main.py`, `gateway/api/classify.py`, and `gateway/backends/{local,baseline}.py` so every request logs its decoding strategy and exact parameters.
- Implemented `src/llmops_governance/decoding.py` and `scripts/benchmark_decoding.py` sweeping greedy, `top_k`, `top_p`, and temperatures across >= 3 seeds; computing accuracy (mean ± std), invalid-label rate, distinct outputs per prompt, Shannon entropy (bits), latency impact, and `docs/img/decoding_accuracy_vs_diversity*.png`.
- Documented `"Decoding Strategy Analysis"` in `docs/methodology.md`.
- Added tests in `tests/unit/test_decoding.py`.

## How to Run
```bash
# Live run against llama-server
python scripts/benchmark_decoding.py --dataset data/splits/golden_test.json --limit 50 --seeds 3

# Dry-run pipeline verification
python scripts/benchmark_decoding.py --limit 20 --seeds 3 --dry-run
```

## Status & Limitations
- Live decoding sweep is blocked locally until `llama-server` + GGUF model are available (`docs/BLOCKERS.md`); `--dry-run` verified pipeline + chart (`results/decoding_dryrun_*.json`, `docs/img/decoding_accuracy_vs_diversity_dryrun.png`) and all unit/integration tests pass.
