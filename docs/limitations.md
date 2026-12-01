# Known Limitations & Local Prerequisites

## Model & Data
- Fine-tuned model accuracy depends on training convergence in `training/notebooks/colab_finetuning.ipynb`.
- Banking77 is a 77-class customer-banking research benchmark; production traffic may introduce domain shift.
- Short-output intent labels (~1–10 tokens) yield noisy per-request TPOT/MBU measurements because single-token responses have undefined TPOT (`None`) and short outputs are sensitive to HTTP/SSE chunk scheduling overhead. Sustained generation telemetry (`n_output_tokens >= 16` in `configs/hardware.yaml`, or `scripts/benchmark_roofline.py --n-predict 128 --ignore-eos`) is required for accurate bandwidth measurement.

## Local Serving & External Prerequisites
Without external GGUF artifacts or cloud credentials, the gateway and unit suite run using `MockBaselineBackend` and `--dry-run` mock SSE transports (never reported as live model measurements):

- **Local GGUF inference (`llama.cpp`):** Install `llama.cpp` (`brew install llama.cpp`) so `llama-server` and `llama-quantize` are in `PATH`, and place fine-tuned Qwen2.5-1.5B GGUFs (`F16`, `Q8_0`, `Q4_K_M`, optional `0.5B` draft) under `~/.cache/llmops-governance/models/` (override via `MODEL_CACHE_DIR` or `--model-dir`).
- **Commercial API baseline:** Export `OPENAI_API_KEY` (or configure `.env` from `.env.example`) for live GPT-4o-mini benchmarking and Mode B cascade verification.
- **Fine-tuning hardware:** 16 GB unified memory on MacBook Air is suited for quantized serving and evaluation rather than full GPU fine-tuning (use Google Colab / Kaggle T4 for training).

## Hardware & Container Constraints
- Apple Silicon Metal GPU acceleration requires running native macOS `llama-server`; Docker containers on macOS run Linux CPU emulation without Metal passthrough.
- Break-even and machine-cost estimates depend on configured hourly utilization assumptions in `configs/pricing.yaml`.
- Accuracy-triggered automatic rollback requires `min_labelled_samples` ground-truth labels in requests.
