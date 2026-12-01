# Task 1 Plan: Roofline / Bandwidth Benchmark & Hardware Efficiency Panel

## Objective
Implement controlled fixed-length generation benchmarking across quantization variants (`F16`, `Q8_0`, `Q4_K_M`) to measure empirical TPOT, achieved memory bandwidth, MBU, predicted vs measured quantization speedups, roofline visualization, and dashboard integration.

## Files to Touch
- `src/llmops_governance/roofline.py` (new): pure roofline analytics, TPOT statistics (`mean`, `median`, `p95`, `std`), speedup math, verdict & gap explanation generator, markdown table renderer, and matplotlib roofline chart builder.
- `scripts/benchmark_roofline.py` (new): CLI benchmark accepting `--models`, `--n-predict`, `--prompt-len`, `--repeats`, `--warmup`, `--bandwidth-gbps`, `--bandwidth-source`, `--baseline`, `--out`, `--chart-out`, `--dry-run`, using shared `LlamaStreamClient` with `ignore_eos=True`.
- `dashboard/pages/cost_intelligence.py`: add side-by-side "Hardware efficiency" (MBU per model) panel alongside the existing API-cost panel.
- `tests/unit/test_roofline.py` (new): unit tests covering `compute_mbu`, speedup math with synthetic numbers, verdict/gap generation, markdown table formatting, chart generation, and dry-run end-to-end flow.
- `README.md`: add `"Measure your machine"` section documenting `measure_bandwidth.py` (with real Apple M4 STREAM numbers) and `benchmark_roofline.py`.

## Acceptance Criteria
1. Runs on local `llama-server` for >= 2 quantizations (or cleanly documents missing local `.gguf` / `llama-server` in `docs/BLOCKERS.md` while passing full `--dry-run` verification).
2. Controlled generation uses forced fixed output length (`ignore_eos=True`) and discards warmup runs; reports mean, median, p95, std of TPOT, MBU, achieved bandwidth, and predicted vs measured speedup.
3. Generates markdown table, verdict line (`"Q4_K_M predicted speedup X.XXx vs measured Y.YYx (gap Z%)"`), auto-explanation, raw JSON under `results/`, and `docs/img/roofline*.png`.
4. Dashboard displays "Hardware efficiency" (MBU per model) beside API cost.
5. `tests/unit/test_roofline.py` tests `compute_mbu`, speedup math, and chart/table output; all lint & tests pass.
