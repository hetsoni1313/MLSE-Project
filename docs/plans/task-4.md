# Task 4 Plan: Decoding Strategy Configuration, Logging & Benchmarking

## Objective
Expose explicit decoding configuration (`greedy | top_k | top_p`, `temperature`, `top_k`, `top_p`, `seed`) in `configs/model.yaml` preserving current greedy defaults, forward explicit parameters to `llama.cpp`, log `decoding_strategy` + params with every request, and benchmark accuracy, invalid rate, diversity (distinct outputs + Shannon entropy), and latency across strategies.

## Files to Touch
- `configs/model.yaml` & `src/llmops_governance/config/settings.py`: add `decoding` config block & `DecodingSettings.to_llama_params()`.
- `src/llmops_governance/llama_client.py`: explicit `top_k`/`top_p` handling per strategy (`greedy`, `top_k`, `top_p`).
- `src/llmops_governance/metrics/{models,database}.py`, `src/llmops_governance/schemas/{metrics,requests}.py`: persist & expose `decoding_strategy` and `decoding_params` on every request log + migration.
- `gateway/main.py`, `gateway/api/classify.py`, `gateway/backends/{baseline,local}.py`: forward configured decoding params and log them on every request.
- `src/llmops_governance/decoding.py` (new): diversity/entropy metrics, across-seed accuracy mean±std, condition runner, and accuracy-vs-diversity plot.
- `scripts/benchmark_decoding.py` (new): multi-seed sweep across greedy, top_k, top_p, and temperatures.
- `docs/methodology.md`: add "Decoding Strategy Analysis" conclusion (why greedy wins on Banking77 classification + dry-run/blocker status).
- `tests/unit/test_decoding.py` (new): config parsing, explicit llama.cpp parameter forwarding, DB logging, diversity/entropy math, and dry-run/error handling tests.

## Acceptance Criteria
1. `configs/model.yaml` has `decoding:` with defaults reproducing greedy behavior; explicit params sent to llama.cpp.
2. Every request (local & API/mock) logs `decoding_strategy` and `decoding_params` in `request_logs`.
3. `benchmark_decoding.py` runs across greedy, top_k, top_p, and temperatures with N >= 3 seeds for stochastic modes, computing accuracy (mean ± std), invalid-label rate, diversity (distinct outputs + entropy), and latency.
4. Accuracy-vs-diversity chart and written conclusion added to `docs/methodology.md`.
5. All lint & tests pass cleanly.
