# Known Blockers & Deferred Live Executions

This document tracks external environment blockers preventing live execution of hardware/model-dependent or API-dependent runs during autonomous development. No benchmark values are ever fabricated.

## 1. External Dependencies Missing at Audit Time

| Blocker | Impacted Tasks | Current State | Resolution Required from Human / Environment |
|---|---|---|---|
| **Missing GGUF Model Files** | Tasks 1, 3, 4, 5, 6, 7 (live inference) | `~/.cache/llmops-governance/models/` does not exist; no `.gguf` files found inside accessible directories. | Place fine-tuned Qwen2.5 GGUFs (`F16`, `Q8_0`, `Q4_K_M`, plus optional `Qwen2.5-0.5B` draft) in `~/.cache/llmops-governance/models/` or pass paths via `--models`. |
| **Missing `llama.cpp` Binaries** | Tasks 1, 3, 4, 5, 6, 7 (live `llama-server` / `llama-quantize`) | `llama-server` and `llama-quantize` not found in `PATH` or `/opt/homebrew/bin/`. | Install with `brew install llama.cpp` (or add custom binary directory to `PATH`). |
| **Missing `OPENAI_API_KEY`** | Tasks 2, 3 Mode B (live commercial API telemetry) | `.env` not present; `OPENAI_API_KEY` unset in shell environment. | Export `OPENAI_API_KEY=...` or configure `.env` from `.env.example`. `MockBaselineBackend` / `--dry-run` used until key is supplied. |
| **`gh` CLI Unauthenticated** | PR creation steps | `gh auth status` reports not logged in (`git push` works via existing HTTPS credentials). | Run `gh auth login` (or open PRs in GitHub web UI from pushed branches using PR text in `docs/plans/<task-id>-PR.md`). |

## 2. How to Populate Real Results Once Dependencies Are Provided

Once `llama.cpp` is installed and GGUF models are in `$HOME/.cache/llmops-governance/models/`:

```bash
# 1. Measure host memory bandwidth baseline (already runnable today)
python scripts/measure_bandwidth.py

# 2. Task 1: Roofline across quantizations
python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M

# 3. Task 3: Speculative decoding (Mode A local + Mode B API cascade)
python scripts/benchmark_speculative.py --target ... --draft ...

# 4. Task 4: Decoding strategy sweep on Banking77
python scripts/benchmark_decoding.py --server-url http://127.0.0.1:8081

# 5. Task 5: Quantization tradeoff on Banking77 (F16, Q8_0, Q4_K_M)
python scripts/benchmark_quantization.py --models ...

# 6. Task 6: KV cache context scaling
python scripts/benchmark_context_scaling.py --model ...
```
