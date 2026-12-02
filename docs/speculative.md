# Speculative Decoding & API Cascade / Verify Design

## 1. Theory: Token-Level Speculative Decoding

In memory-bandwidth-bound autoregressive decoding (`batch size = 1`), reading all weights of a large target model to generate a single token is expensive, whereas verifying $k + 1$ candidate tokens in one parallel forward pass takes roughly the same DRAM bandwidth read as generating 1 token (up to small extra compute).

Suppose a lightweight draft model proposes $k$ sequential tokens and each token is independently accepted with probability $\alpha \in [0, 1]$ (ending at the first mismatch plus 1 correction token from the target model). The **expected number of accepted tokens per target forward step** is the truncated geometric sum:

$$\mathbb{E}[\mathrm{accepted\ tokens\ per\ step}] = \sum_{i=0}^{k} \alpha^i = \frac{1 - \alpha^{k+1}}{1 - \alpha}$$

Accounting for the serial latency of running the draft model $k$ times at relative step cost $c = t_{\mathrm{draft}} / t_{\mathrm{target}}$, ideal theoretical speedup is:

$$\mathrm{Speedup}_{\mathrm{theory}}(\alpha, k, c) = \frac{1 - \alpha^{k+1}}{(1 - \alpha)(1 + k \cdot c)}$$

### Theoretical Reference Table ($k = 4$, $c = 0.20$)

| Acceptance Rate $\alpha$ | $\mathbb{E}[\mathrm{tokens/step}]$ | Ideal Speedup ($c = 0.20$) |
|---:|---:|---:|
| 0.50 | 1.94 | 1.08x |
| 0.70 | 2.77 | 1.54x |
| 0.85 | 3.71 | 2.06x |
| 0.95 | 4.52 | 2.51x |
| 1.00 | 5.00 | 2.78x |

*(Values above are analytical formulas evaluated via `expected_accepted_tokens(alpha, k)`, not measured model runs.)*

## 2. Two Modes: Honest Architectural Boundary

### Mode A — True Local Speculative Decoding (`llama.cpp`)
- Runs a small draft GGUF (e.g., `Qwen2.5-0.5B-Instruct Q4_K_M`) alongside the target GGUF (`Qwen2.5-1.5B-Instruct` or larger) via `llama-server --model ... --model-draft ... --draft K`.
- Mathematically lossless when target verification preserves the target distribution; measures token acceptance rate $\alpha$, tokens/s with vs without, speedup vs theory, and Banking77 accuracy.

### Mode B — Cascade / Verify Pattern with Commercial API (Approximation)
- **Important distinction:** Commercial chat APIs (e.g. OpenAI `/v1/chat/completions`) do **not** accept arbitrary token ID sequences for single-step parallel verification. Mode B does **not** pretend otherwise.
- Instead, the small local model drafts a full Banking77 intent label, and the API verifier is invoked with a compact confirmation prompt (requesting `logprobs` where supported) to `CONFIRM` or override the draft.
- Metrics reported: agreement rate (acceptance-rate analog), API prompt+output tokens saved vs a full 77-label few-shot verifier call, cost per 1,000 requests, latency, and Banking77 accuracy vs verifier-only.

## 3. Graceful Degradation & Reproducibility

- Both modes check runtime prerequisites (`draft_model` + `llama-server` for Mode A; `OPENAI_API_KEY` + draft server for Mode B) and return `status="disabled"` with an explicit `disabled_reason` when absent.
- Configuration lives in `configs/model.yaml` under `speculative: {enabled: false, draft_tokens_k: 4, verifier: local|api}`.
- Execute benchmark (or `--dry-run` transport validation):

```bash
python scripts/benchmark_speculative.py --mode both --limit 50 --draft-tokens-k 4
python scripts/benchmark_speculative.py --mode both --limit 10 --dry-run
```

## 4. Runtime Prerequisites & Verification Status
- **Local environment status:** Live Mode A/B execution requires `llama-server`, draft/target GGUF weights, and `OPENAI_API_KEY` ([`docs/limitations.md`](limitations.md)). Live runs degrade cleanly to `status="disabled"` when prerequisites are absent, while the pipeline and analytical formulas are verified via `--dry-run` (`results/speculative_dryrun_*.json`, marked `"is_dry_run": true`) and `tests/unit/test_speculative.py`.
