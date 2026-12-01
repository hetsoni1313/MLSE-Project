# PR: Task 0 — Shared Hardware, MBU & Streaming Foundation (`feat/task-0-shared-foundation` -> `develop`)

## Summary
- Added `configs/hardware.yaml` with `peak_bandwidth_gbps: 120.0` (Apple M4 theoretical LPDDR5X ceiling) and selectable `bandwidth_source` (`configured_peak` vs `measured_stream`).
- Implemented `src/llmops_governance/hardware.py`:
  - `get_model_bytes(path)` with dense-model weight-bytes-per-token theory documentation
  - Pure-Python GGUF v2/v3 metadata header reader (`parse_gguf_metadata`, `estimate_kv_bytes_from_gguf`)
  - `get_peak_bandwidth_gbps(...)` & `compute_mbu(...)` (returning `None` rather than `0` or `inf`/`NaN` for invalid/zero TPOT)
  - `collect_hardware_info(...)` & `build_result_envelope(...)` provenance wrapper
- Implemented `scripts/measure_bandwidth.py` (NumPy STREAM Copy & Triad benchmark).
- Implemented `src/llmops_governance/llama_client.py` (`LlamaStreamClient`, `MockLlamaTransport`) measuring `ttft_ms`, `tpot_ms`, `n_output_tokens`, `n_prompt_tokens`, `total_ms`, `text`, and explicit `strategy_params`.
- Updated `.gitignore` (large `results/` artifacts) and `.env.example`.

## How to Run
```bash
venv/bin/python scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --warmup 2 --update-config
venv/bin/pytest tests/unit/test_hardware.py tests/unit/test_llama_client.py -v
```

## Measured Results (`results/hardware_bandwidth_20261201_091535.json`)
| Metric | Value | Source |
|---|---|---|
| Host CPU / RAM | Apple M4, 10 cores, 16.0 GB | `sysctl` |
| Configured Peak Bandwidth | `120.0 GB/s` | `configs/hardware.yaml` |
| Measured STREAM Copy (Median / Max) | `84.678 GB/s` / `87.734 GB/s` | NumPy 128 MB float64 Copy |
| Measured STREAM Triad (Median) | `51.752 GB/s` | NumPy 128 MB float64 Triad |

## Limitations
- Single-process NumPy STREAM achieves ~70.6% of theoretical 120 GB/s LPDDR5X multi-channel peak due to CPU dispatch and write-allocate cache overheads.
- `llama.cpp` server binary and `.gguf` weights are not installed locally yet; live server streaming is verified via `MockLlamaTransport` SSE tests and ready for live connection once models are provided.
