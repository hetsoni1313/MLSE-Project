# Evaluation & Experiment Methodology

## Evaluation Metrics

### Primary: Accuracy
Exact-match classification accuracy against Banking77 labels. A prediction is correct only if it exactly matches the ground-truth label after normalization.

### Secondary: Macro-F1
Macro-averaged F1 score across all 77 classes. Gives equal weight to each class regardless of frequency.

### Invalid Output Rate
Percentage of predictions that don't match any of the 77 valid Banking77 labels.

### Latency
- **ttft_ms (Time To First Token)**: Elapsed time from request submission to the arrival of the first non-empty output token chunk (prefill + queueing cost).
- **tpot_ms (Time Per Output Token)**: `(total_ms - ttft_ms) / max(n_output_tokens - 1, 1)`, defined only when `n_output_tokens > 1` (returns `null` for 0-token and 1-token responses).
- **p50 / p95 / Mean**: Tracked per backend (`local`, `baseline_api`, `mock_baseline`) while preserving backward-compatible `latency_ms` (`total_ms`).

> **Measurement Note (Banking77 vs Controlled Roofline):** Banking77 intent classification responses are short (typically 1–10 tokens), so per-request `tpot_ms` on production classification traffic is dominated by chunking jitter and HTTP SSE framing (and is `null` on single-token labels). Use `scripts/benchmark_roofline.py` (Task 1, fixed 128 output tokens with `ignore_eos=True`) as the controlled decode TPOT measurement.

### Cost
- Per-query cost based on actual token usage and configured pricing
- Cost per 1,000 queries for comparison

## Evaluation Protocol

1. All models evaluated against the **same fixed golden test set** (500 examples)
2. Golden set is **never used for training** or checkpoint selection
3. Labels are normalized before comparison (lowercase, underscores, stripped)
4. Invalid outputs are counted but not treated as correct
5. Missing ground-truth labels are excluded from accuracy calculations

## Experiment Design

### Traffic Simulation
- Replay golden test examples through the gateway
- Each experiment has a unique ID and saved configuration
- Results are stored in the database and as JSON files

### Rollback Testing
- Requires minimum labelled samples (default: 30) before accuracy-based rollback
- Error rate and latency rollback don't require ground-truth labels
- Fault injection provides deterministic, reproducible failure scenarios

## Reproducibility

Every evaluation records:
- Dataset SHA-256 hash
- Model identifier
- Git commit SHA
- Routing configuration
- Timestamp
- Random seed (42 for all data splits)

## Decoding Strategy Analysis

For closed-set intent classification across 77 canonical Banking77 labels, **greedy decoding (`strategy: greedy`, `temperature: 0.0`)** is expected to achieve the highest exact-match accuracy and lowest invalid-label rate because there is a single deterministic label rather than open-ended prose where lexical diversity is beneficial. Sampling (`top_k`, `top_p`, `temperature > 0`) introduces variance across seeds, inflating output entropy and increasing the chance of hallucinated or slightly off-taxonomy labels without improving classification precision.

- **Configuration & Observability:** `configs/model.yaml` exposes `decoding: {strategy, temperature, top_k, top_p, seed}` (default `greedy`, `temperature: 0.0`). Explicit parameters (`temperature`, `top_k`, `top_p`, `seed`) are forwarded directly to `llama.cpp` and logged as `decoding_strategy` and `decoding_params` on every request in `request_logs`.
- **Reproduce on live `llama-server`:**
  ```bash
  python scripts/benchmark_decoding.py --dataset data/splits/golden_test.json --limit 50 --seeds 3
  ```
- **Current status:** Local `llama-server` + GGUF model deployment prerequisites are listed in [`docs/limitations.md`](limitations.md); the benchmark pipeline, entropy/diversity metrics, and chart export (`docs/img/decoding_accuracy_vs_diversity_dryrun.png`) are verified under `--dry-run`.

## Quantization Tradeoff

We evaluate `F16`, `Q8_0`, and `Q4_K_M` quantizations on identical Banking77 golden test examples (`data/splits/golden_test.json`) using fixed **greedy decoding (`seed=42`)** so accuracy differences reflect quantization noise rather than sampling variance.

- **Uncertainty & Hypothesis Testing:** Per-variant accuracy uncertainty is reported via both exact 95% **Wilson score intervals** and non-parametric **percentile bootstrap** (2,000 resamples). Pairwise significance between variants (for example `F16` vs `Q4_K_M`) is tested on paired per-example correctness flags using **McNemar's test** (exact two-sided binomial when discordant pairs `b + c <= 25`; continuity-corrected $\chi^2$ otherwise), accompanied by paired bootstrap 95% CIs on accuracy delta and efficiency ratios (`accuracy_per_gb`, `accuracy_per_ms`).
- **Generating Quantized Variants & Recomputing Without Re-Running Inference:**
  ```bash
  # Quantize an F16 GGUF into Q8_0 and Q4_K_M locally with llama.cpp
  llama-quantize ~/.cache/llmops-governance/models/qwen2.5-1.5b-banking77-f16.gguf ~/.cache/llmops-governance/models/qwen2.5-1.5b-banking77-q8_0.gguf Q8_0
  llama-quantize ~/.cache/llmops-governance/models/qwen2.5-1.5b-banking77-f16.gguf ~/.cache/llmops-governance/models/qwen2.5-1.5b-banking77-q4_k_m.gguf Q4_K_M

  # Run full benchmark (or pass --auto-quantize if llama-quantize + F16 are present)
  python scripts/benchmark_quantization.py --models F16 Q8_0 Q4_K_M --dataset data/splits/golden_test.json --limit 200

  # Recompute all statistics from saved raw predictions without calling llama-server
  python scripts/benchmark_quantization.py --recompute-from results/quantization_predictions_<ts>.json
  ```
- **Current status:** Live runs require local `F16`/`Q8_0`/`Q4_K_M` GGUF weights and `llama-server` ([`docs/limitations.md`](limitations.md)); missing variants exit cleanly with status `2`, and statistical pipelines + `notebooks/quantization_tradeoff.ipynb` are verified via `--dry-run`.

## KV Cache & Context-Length Scaling

During autoregressive decoding at prompt length $L$, every generated token streams both model weights ($W$) and accumulated Key/Value tensors from unified memory:

$$
\mathrm{KV}(L) = 2 \cdot n_{\mathrm{layers}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot b_{\mathrm{elem}} \cdot L, \qquad \mathrm{TPOT}(L) \approx \frac{W + \mathrm{KV}(L)}{\mathrm{BW}}
$$

where $n_{\mathrm{layers}}$ is the layer count, $n_{\mathrm{kv}}$ is the KV-head count (`n_kv_heads`), $d_{\mathrm{head}}$ is head dimension (`head_dim`), and $b_{\mathrm{elem}}$ is bytes per KV element. By running controlled prompts from 128 to 4096 tokens (`scripts/benchmark_context_scaling.py`), we fit linear scaling $\mathrm{TPOT}(L) = a + b L$ and locate the crossover length $L^{*} = W / b_{\mathrm{kv}}$ (where $b_{\mathrm{kv}}$ denotes per-token KV bytes, `kv_bytes_per_token`) where KV-cache traffic equals weight reads.

- **Bandwidth Bottleneck vs Capacity Bottleneck:** On memory-bandwidth-bound decode (e.g., Apple Silicon 16 GB unified memory), KV-cache growth slows down token generation continuously as a **bandwidth bottleneck** long before total resident memory ($W + M_{\mathrm{kv}}$, i.e., `W + KV_pool`) exhausts RAM and triggers swapping or OOM (**capacity bottleneck**). Even when Q4_K_M weights (~0.99 GB) plus a 4096-token FP16 KV cache fit comfortably inside 16 GB unified memory, streaming additional KV bytes on every step proportionally raises TPOT—which is why `RollbackMonitor` evaluates TPOT against context-length SLO buckets (`short <= 512`, `medium <= 2048`, `long > 2048`) rather than one flat threshold.
- **Reproduce on live `llama-server`:**
  ```bash
  python scripts/benchmark_context_scaling.py --model Q4_K_M --lengths 128 256 512 1024 2048 4096 --repeats 5
  ```
- **Current status:** Local GGUF + `llama-server` prerequisites are documented in [`docs/limitations.md`](limitations.md); KV math, OLS fit, bucketed rollback SLOs, and chart pipeline (`docs/img/context_scaling_dryrun.png`) are verified under `--dry-run`.

