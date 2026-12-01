# PR: Task 1 — Roofline Bandwidth Benchmark & Hardware Efficiency Panel (`feat/task-1-roofline-benchmark` -> `develop`)

## Summary
- Implemented `src/llmops_governance/roofline.py` with TPOT summary stats (`mean`, `median`, `p95`, `std`), MBU & achieved bandwidth calculations, quantization speedup & gap explanations, markdown table formatting, and headless `matplotlib` roofline chart generation (`bytes / bandwidth` ideal ceiling overlaid).
- Created `scripts/benchmark_roofline.py` supporting `--models`, `--n-predict`, `--prompt-len`, `--repeats`, `--warmup`, `--bandwidth-gbps`, `--bandwidth-source`, `--baseline`, `--out`, and `--dry-run` (controlled fixed-length generation with `ignore_eos=True`).
- Upgraded `dashboard/pages/cost_intelligence.py` to render a side-by-side **"Hardware Efficiency (Decode MBU)"** panel next to the existing API-cost comparison panel.
- Added `"Measure Your Machine"` section to `README.md` with real Apple M4 STREAM Copy (`84.678 GB/s` median) vs configured peak (`120.0 GB/s`) results.
- Added unit tests in `tests/unit/test_roofline.py` covering `compute_mbu`, synthetic speedups, TPOT stats, chart generation, dry-run flow, and missing-model blocking behavior.

## How to Run
```bash
# Real hardware/model run (once llama-server + GGUFs are available)
python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 128 --repeats 5 --warmup 2

# Pipeline check without GGUFs
python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 16 --repeats 3 --dry-run
```

## Results & Status
- Host Apple M4 STREAM Copy bandwidth (`results/hardware_bandwidth_20261201_091535.json`): **84.678 GB/s** vs **120.0 GB/s** peak.
- Live quantization inference (`F16`, `Q8_0`, `Q4_K_M`) is **PARTIAL / BLOCKED** locally because `.gguf` files and `llama-server` are not installed (`docs/BLOCKERS.md`); `--dry-run` pipeline and all 152 tests pass cleanly.

## Limitations
- Real `docs/img/roofline.png` and real per-variant TPOT/MBU require staging `.gguf` models and `llama-server`. Dry-run outputs are strictly isolated in `results/roofline_dryrun_*.json` and `docs/img/roofline_dryrun.png`.
