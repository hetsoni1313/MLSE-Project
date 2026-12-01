# Experiment & Measurement Results

This document separates **observed local measurements** from **pipeline dry-run validations** and live-model benchmarks awaiting local GGUF weights / API keys.

## 1. Host Hardware Bandwidth Baseline (Measured)

Executed directly on the Apple Silicon development host via:
```bash
python scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --warmup 2 --update-config
```

Raw output: [`results/hardware_bandwidth_20261201_091535.json`](../results/hardware_bandwidth_20261201_091535.json) (`is_dry_run: false`)

| Metric | Value | Notes |
|---|---:|---|
| Host Hardware | Apple M4 (10 logical cores, 16 GiB RAM, `arm64`) | Unified LPDDR5X memory |
| Theoretical Peak (`configs/hardware.yaml`) | `120.0 GB/s` | Vendor unified memory spec |
| NumPy STREAM Copy Median (7 repeats, 2 warmup) | `84.678 GB/s` | Max `87.734 GB/s` (~70.6% of peak) |
| NumPy STREAM Triad Median | `51.752 GB/s` | Max `52.224 GB/s` |

## 2. Automated Software Verification

- **Unit, Routing, Resilience & Integration Tests:** `184 passed` (`87.58%` coverage on `src/llmops_governance`), verified locally and on GitHub Actions (`CI / quality`).
- **Legacy DB Migration (`scripts/migrate_request_logs.py`):** Verified idempotently across `data/benchmark_run.db` copies (`350` existing rows preserved with `NULL` telemetry columns) and synthetic legacy SQLite schemas in CI.
- **Fault Injection & Rollback Simulation (`experiments/results/failure_and_rollback_evidence.json`):** Verified transparent failover (`0` client 5xx responses during simulated local outages) and automatic rollback (`0%` local traffic on threshold breach) with manual admin recovery.

## 3. Inference Benchmarks (Reproducible Commands)

All inference benchmarking scripts below include verified `--dry-run` pipelines (`results/*_dryrun_*.json`, charts under `docs/img/*_dryrun.png`, explicitly flagged `"is_dry_run": true` and excluded from live dashboard metrics via `include_dry_run=False`). Once `llama.cpp` (`llama-server`, `llama-quantize`), fine-tuned Qwen2.5-1.5B GGUFs, and `OPENAI_API_KEY` are configured (`docs/limitations.md`), run:

```bash
# 1. Decode Roofline & MBU across quantizations (forced fixed 128 output tokens)
python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 128 --repeats 5 --warmup 2

# 2. Banking77 quantization accuracy vs speed tradeoff (Wilson CI, bootstrap delta, McNemar)
python scripts/benchmark_quantization.py --models F16 Q8_0 Q4_K_M --dataset data/splits/golden_test.json --limit 200

# 3. KV-cache bandwidth scaling across context lengths (128..4096)
python scripts/benchmark_context_scaling.py --model Q4_K_M --lengths 128 256 512 1024 2048 4096 --repeats 5

# 4. Decoding strategy determinism vs diversity on Banking77
python scripts/benchmark_decoding.py --dataset data/splits/golden_test.json --limit 50 --seeds 3

# 5. Speculative decoding (Mode A local draft) & API cascade verify (Mode B)
python scripts/benchmark_speculative.py --mode both --limit 50 --draft-tokens-k 4
```
