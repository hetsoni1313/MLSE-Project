# Task 5 Plan: Quantization Tradeoff on Banking77

## Objective
Evaluate `F16`, `Q8_0`, and `Q4_K_M` quantizations on the same Banking77 golden test split with identical greedy decoding and seed (`42`), reporting accuracy, macro-F1, invalid rate, 95% confidence intervals (Wilson & paired bootstrap), paired McNemar significance tests, file size, TPOT, MBU, tokens/sec, accuracy-per-GB, accuracy-per-ms, and a single headline tradeoff summary.

## Files to Touch
- `src/llmops_governance/quantization.py` (new): Wilson CI, bootstrap CIs, McNemar test (exact binomial <= 25 Discordant pairs else continuity-corrected $\chi^2$), per-variant efficiency metrics (`accuracy_per_gb`, `accuracy_per_ms`), pairwise headline formatter.
- `scripts/benchmark_quantization.py` (new): evaluates F16, Q8_0, Q4_K_M (with optional `--auto-quantize` via `llama-quantize`, `--recompute-from`, and `--dry-run`), saves summary JSON + raw per-example predictions under `results/`.
- `notebooks/quantization_tradeoff.ipynb` (new): reproducible analysis notebook reading saved `results/quantization_*.json`.
- `docs/methodology.md`: add `"Quantization Tradeoff"` section with commands, stats methodology, and honest missing-artifact / dry-run status.
- `tests/unit/test_quantization.py` (new): tests Wilson CI, bootstrap CIs, McNemar test, headline formatting, and raw-prediction recomputation.

## Acceptance Criteria
1. Evaluates variants on fixed Banking77 test split with greedy decoding (`seed=42`).
2. Computes Wilson + bootstrap 95% CIs and paired McNemar p-values across variants, plus `accuracy_per_gb` and `accuracy_per_ms`.
3. Emits single headline tradeoff statement (`"Q4_K_M: X.XXx smaller, Y.YYx faster, accuracy delta..."`) and saves raw predictions for recomputation.
4. Handles missing quantized variants honestly (`llama-quantize` documentation / missing-variant marking / `--dry-run`).
5. All lint & unit tests pass cleanly.
