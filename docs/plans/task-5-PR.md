# PR: Task 5 — Quantization Tradeoff Evaluation on Banking77 (`feat/task-5-quantization-tradeoff` -> `develop`)

## Summary
- Implemented `src/llmops_governance/quantization.py` computing per-variant accuracy, macro-F1, invalid-label rate, Wilson & bootstrap 95% confidence intervals, paired bootstrap accuracy-delta CIs, paired McNemar significance tests (exact binomial for discordant `<= 25`, Edwards continuity-corrected chi2 otherwise), decode TPOT/MBU/tok/s, `accuracy_per_gb`, `accuracy_per_ms`, and a single headline summary.
- Added `scripts/benchmark_quantization.py` evaluating `F16`, `Q8_0`, and `Q4_K_M` on identical Banking77 prompts under greedy decoding (`seed=42`), supporting `--auto-quantize` via `llama-quantize`, raw per-example prediction saving, `--recompute-from` offline statistical recomputation, honest missing-variant exit `2`, and `--dry-run`.
- Created `notebooks/quantization_tradeoff.ipynb` and documented `"Quantization Tradeoff"` + `llama-quantize` usage in `docs/methodology.md`.
- Added unit tests in `tests/unit/test_quantization.py`.

## How to Run
```bash
# Live evaluation (once F16/Q8_0/Q4_K_M GGUFs + llama-server are available)
python scripts/benchmark_quantization.py --models F16 Q8_0 Q4_K_M --dataset data/splits/golden_test.json --limit 200

# Offline recomputation from saved raw predictions
python scripts/benchmark_quantization.py --recompute-from results/quantization_predictions_<ts>.json

# Dry-run pipeline verification
python scripts/benchmark_quantization.py --limit 30 --dry-run
```

## Status & Limitations
- Local `F16`, `Q8_0`, and `Q4_K_M` `.gguf` files and `llama-quantize`/`llama-server` binaries are not installed locally (`docs/BLOCKERS.md`); missing variants return exit code `2` cleanly in live mode, and pipeline/statistical verification succeeded under `--dry-run`.
