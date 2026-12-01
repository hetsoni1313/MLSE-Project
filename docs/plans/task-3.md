# Task 3 Plan: Speculative Decoding & API Cascade/Verify Modes

## Objective
Implement and honestly compare:
- **Mode A (True Local Speculative Decoding)**: llama.cpp draft+target parallel verification measuring token acceptance rate `alpha`, tokens/sec with and without speculative decoding, Banking77 accuracy, and speedup vs theory `(1 - alpha^(k+1)) / (1 - alpha)`.
- **Mode B (Cascade / Verify Approximation with API)**: small local draft model proposes a label and commercial API verifies/confirms via compact verification prompt / logprobs, explicitly labeled as a *cascade / verify* pattern (not token-level parallel verification).

## Files to Touch
- `configs/model.yaml` & `src/llmops_governance/config/settings.py`: add `speculative` configuration section (`enabled`, `draft_tokens_k`, `verifier`, `draft_model`).
- `src/llmops_governance/speculative.py` (new): theory formulas, `LocalSpeculativeRunner`, `CascadeVerifyRunner`, graceful disable checks, and theory-vs-measured table builder.
- `scripts/benchmark_speculative.py` (new): CLI benchmark running Mode A, Mode B, verifier-only baseline comparison, and `--dry-run` pipeline verification.
- `docs/speculative.md` (new): theory derivation, `(1 - alpha^(k+1)) / (1 - alpha)` table, Mode A vs Mode B architectural boundary, and current measurements/blockers.
- `tests/unit/test_speculative.py` (new): theory math, mocked Mode A & Mode B tests, graceful disable tests, config parsing, and dry-run end-to-end test.

## Acceptance Criteria
1. Config keys `speculative: {enabled, draft_tokens_k, verifier}` parse cleanly with backward-compatible defaults (`enabled: false`).
2. Mode A & Mode B implemented cleanly, or gracefully disabled with clear reason when draft GGUF / `llama-server` / API key is missing.
3. `docs/speculative.md` documents theory `(1 - alpha^(k+1)) / (1 - alpha)` and theory-vs-measured comparison.
4. Reports acceptance rate, tokens/sec with/without, cost per 1k requests, and Banking77 accuracy vs verifier-only.
5. Comprehensive unit tests pass cleanly with mocked draft/verifier.
