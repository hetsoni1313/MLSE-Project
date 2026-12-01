# Task 0 Plan: Shared Foundation (Hardware Telemetry, MBU Math, Streaming Client)

## Objective
Create the shared ML-systems foundation reused across Tasks 1–7: hardware profiling, GGUF byte/metadata inspection, memory bandwidth configuration + NumPy STREAM measurement, MBU computation, and an async SSE streaming client wrapper for `llama.cpp`.

## Files to Touch
- `configs/hardware.yaml` (new): configured peak bandwidth (`120.0` GB/s for Apple M4), selectable `bandwidth_source` (`configured_peak` | `measured_stream`).
- `.gitignore`: ensure `.env`, `*.gguf`, and large raw results (`results/raw/`, `results/**/*.jsonl`, `results/**/*_raw*.json`) are ignored.
- `.env.example`: document `LLAMA_SERVER_URL`, `MODEL_CACHE_DIR`, `HARDWARE_BANDWIDTH_SOURCE`, `PEAK_BANDWIDTH_GBPS`, `MIN_OUTPUT_TOKENS_FOR_MBU`.
- `src/llmops_governance/hardware.py` (new):
  - `get_model_bytes(path)` + dense-model bytes-per-token assumption note
  - `parse_gguf_metadata(path)` & `estimate_kv_bytes_per_token(...)`
  - `get_peak_bandwidth_gbps(...)`
  - `compute_mbu(model_bytes, tpot_ms, bandwidth_gbps)` (returns `None` for invalid/zero/missing inputs)
  - `collect_hardware_info(...)` & `build_result_envelope(...)`
- `scripts/measure_bandwidth.py` (new): NumPy STREAM-style Copy/Triad benchmark saving real hardware bandwidth measurements under `results/`.
- `src/llmops_governance/llama_client.py` (new): shared async `llama-server` SSE streaming client returning `{ttft_ms, tpot_ms, n_output_tokens, n_prompt_tokens, total_ms, text, strategy_params}` + `MockLlamaTransport` for dry-run & tests.
- `tests/unit/test_hardware.py` (new)
- `tests/unit/test_llama_client.py` (new)

## Acceptance Criteria
1. `compute_mbu` returns expected float and `None` (never `0` or `inf`/`NaN`) on `tpot_ms` missing/0/negative/NaN.
2. `get_peak_bandwidth_gbps` reads `configs/hardware.yaml` and supports selectable `configured_peak` vs `measured_stream`.
3. `scripts/measure_bandwidth.py` executes cleanly on Apple M4 and writes real JSON under `results/`.
4. `LlamaStreamClient` accurately computes `ttft_ms`, `tpot_ms`, handles 0-token, 1-token, multi-token, timeout/HTTP error edge cases, and forwards `strategy_params`.
5. `ruff check`, `ruff format --check`, and full `pytest` suite pass.
