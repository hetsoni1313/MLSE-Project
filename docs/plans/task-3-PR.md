# PR: Task 3 — Speculative Decoding & API Cascade/Verify (`feat/task-3-speculative-decoding` -> `develop`)

## Summary
- Added `speculative` section to `configs/model.yaml` (`enabled: false`, `draft_tokens_k: 4`, `verifier: local|api`, `draft_model`) and `SpeculativeSettings` to `Settings`.
- Implemented `src/llmops_governance/speculative.py`:
  - `expected_accepted_tokens(alpha, k)` = `(1 - alpha^(k+1)) / (1 - alpha)` and `theoretical_speculative_speedup(...)`
  - **Mode A (`LocalSpeculativeRunner`)**: true token-level speculative decoding via llama.cpp draft+target with graceful disable if draft/target GGUF or `llama-server` is absent
  - **Mode B (`CascadeVerifyRunner`)**: explicitly labeled sequence-level *cascade / verify* pattern for commercial APIs (confirming/overriding local drafts via compact verification prompt + logprobs), reporting agreement rate, API token savings %, cost/1K, tok/s, and Banking77 accuracy vs verifier-only; gracefully disables when `OPENAI_API_KEY` is missing.
- Created `scripts/benchmark_speculative.py` and `docs/speculative.md` with theoretical table and architectural boundary explanation.
- Added unit tests in `tests/unit/test_speculative.py` covering theory formulas, mocked Mode A & Mode B, graceful disabling, config parsing, and CLI runner.

## How to Run
```bash
# Real run (requires draft+target GGUFs/llama-server for Mode A, OPENAI_API_KEY for Mode B)
python scripts/benchmark_speculative.py --mode both --limit 50 --draft-tokens-k 4

# Dry-run pipeline verification with mocked SSE & verifier API
python scripts/benchmark_speculative.py --mode both --limit 20 --dry-run
```

## Status & Limitations
- Live Mode A and Mode B benchmarks gracefully degrade to `status="disabled"` locally until `.gguf` weights, `llama-server`, and `OPENAI_API_KEY` are supplied (`docs/BLOCKERS.md`).
- Pipeline, accuracy/cost math, and graceful degradation pass end-to-end in `--dry-run` (`results/speculative_dryrun_*.json`, marked `"is_dry_run": true`) and unit tests.
