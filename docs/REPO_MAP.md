# Repository Map (`MLSE-Project`)

Generated before modifications from `main` (`620b340`) as the baseline structural reference for the ML-systems observability upgrade.

## 1. Directory Tree (Top-Level & Key Modules)

```text
.
├── .env.example                 # Template env vars (OPENAI_API_KEY, DATABASE_URL, etc.)
├── .github/workflows/
│   ├── ci.yml                   # Lint (ruff check + format), pytest (unit/routing/resilience/cov), YAML validation
│   └── model-promotion.yml      # Manual workflow_dispatch promotion gate via ModelComparison
├── .gitignore                   # Ignores .env, *.gguf, *.db, mlruns/, data/{raw,processed,splits,formatted}/*
├── Dockerfile                   # Gateway container (Python 3.13-slim -> uvicorn gateway.main:app)
├── Makefile                     # Setup, test, lint, format, run-gateway, run-dashboard, docker targets
├── compose.yaml                 # postgres, gateway, dashboard, and optional llama-server (--profile full)
├── pyproject.toml               # Package config (src/ layout), ruff rules, pytest, mypy, coverage >= 80%
├── requirements.txt             # Runtime & tooling Python deps
├── configs/
│   ├── default.yaml             # App, gateway, database, models.local/cloud defaults
│   ├── logging.yaml             # Structlog/logging config + redaction keys
│   ├── model.yaml               # Local model serving, server port, inference params, prompt template
│   ├── pricing.yaml             # Commercial API token pricing (gpt-4o-mini, gemini-1.5-flash) & local
│   ├── routing.yaml             # Weighted A/B, shadow, canary stage config
│   └── thresholds.yaml          # Rollback thresholds + alert/cost guardrails
├── data/
│   ├── manifests/dataset_manifest.json  # SHA-256 hashes & class distribution for train/val/golden_test
│   └── splits/{train,validation,golden_test}.json  # PolyAI/banking77 splits (9503 / 500 / 500, seed=42)
├── dashboard/
│   ├── app.py                   # Streamlit entrypoint (:8501), 6-page sidebar router
│   ├── components/kpi_cards.py  # Reusable metric cards
│   ├── pages/
│   │   ├── executive_overview.py
│   │   ├── model_performance.py
│   │   ├── latency_throughput.py
│   │   ├── cost_intelligence.py
│   │   ├── routing_reliability.py
│   │   └── experiments.py
│   └── services/db_service.py   # Sync SQLAlchemy DataFrame queries for dashboard (PostgreSQL/SQLite)
├── docs/                        # Architecture, audit, methodology, cost analysis, failure reports
├── evaluation/
│   ├── comparison.py            # ModelComparison (promotion gate & baseline-vs-candidate delta)
│   ├── cost.py                  # PricingAssumptions + CostCalculator (API vs local cost/1K, break-even, sensitivity)
│   ├── evaluate.py              # Evaluator -> EvaluationResult
│   ├── metrics.py               # Accuracy, macro-F1, invalid rate, latency percentiles, per-class accuracy
│   └── predictions.py           # PredictionRunner -> async batch POST /classify runner
├── gateway/
│   ├── main.py                  # FastAPI create_app() & lifespan startup/shutdown
│   ├── api/{admin,classify,health,metrics_api}.py
│   ├── backends/{__init__,baseline,local,fault_injection}.py
│   ├── middleware/auth.py       # X-API-Key protection for /admin/*
│   ├── resilience/{circuit_breaker,fallback,rollback}.py
│   ├── routers/                 # Empty directory (routers actually live in gateway/api/)
│   ├── routing/{config,engine}.py
│   └── services/__init__.py     # Async background queue RequestLogger
├── infra/docker/Dockerfile.dashboard
├── loadtest/{config.yaml,replay.py}
├── scripts/
│   ├── convert_to_gguf.sh       # HF merged model -> F16 GGUF via llama.cpp convert_hf_to_gguf.py
│   ├── download_data.py         # Downloads PolyAI/banking77
│   ├── healthcheck.sh
│   ├── prepare_data.py          # Creates 9503/500/500 stratified splits + manifest
│   ├── quantize_model.sh        # Runs llama-quantize for Q4_K_M and optionally Q8_0
│   ├── run_benchmarks_and_loadtest.py
│   ├── run_experiments.sh
│   ├── run_failure_demo.{py,sh}
│   ├── setup.sh
│   ├── start_server.sh          # Launches llama-server on :8081
│   └── validate_project.sh      # Validates 108 files & runs pytest
├── serving/
│   ├── model_health.py          # Probes llama.cpp GET /health
│   └── model_loader.py          # Resolves GGUF files from MODEL_CACHE_DIR (~/.cache/llmops-governance/models)
├── src/llmops_governance/       # Editable installed core Python package (import root: llmops_governance)
│   ├── config/settings.py       # Pydantic v2 BaseSettings merging configs/*.yaml + env vars
│   ├── core/{constants,exceptions}.py  # Canonical 77 Banking77 labels + domain exceptions
│   ├── logging/setup.py         # Structlog setup + sensitive key redaction
│   ├── metrics/{collector,database,models,repository}.py
│   ├── schemas/{metrics,requests}.py
│   └── utils/{hashing,timing,validation}.py
├── tests/                       # 124 tests: unit, routing, resilience, evaluation, integration
└── training/
    ├── config.yaml              # Qwen/Qwen2.5-1.5B-Instruct QLoRA fine-tuning config (fallback Qwen2.5-0.5B)
    ├── dataset.py
    ├── evaluate_checkpoint.py
    ├── format_data.py
    ├── notebooks/colab_finetuning.ipynb
    └── train.py                 # Local validator redirecting GPU training to Colab
```

## 2. Key Entry Points & Notes on Discrepancies

1. **Core Package Location**: The package lives under `src/llmops_governance/` (imported as `llmops_governance`, not `src.llmops_governance`). Notice `Makefile` references stale paths (`GATEWAY_MODULE := llmops_governance.api.gateway`, `DASHBOARD_ENTRY := src/llmops_governance/dashboard/app.py`, `llmops_governance.cli`) while the actual entry points are:
   - Gateway API: `uvicorn gateway.main:app --host 0.0.0.0 --port 8000`
   - Dashboard: `streamlit run dashboard/app.py --server.port 8501`
   - Local inference server: `bash scripts/start_server.sh` (`llama-server` on `:8081`)
   - Load test replay: `python -m loadtest.replay`
   - Benchmark harness: `python scripts/run_benchmarks_and_loadtest.py`

2. **Local Model Serving (`llama.cpp` server)**:
   - Served outside Python as an HTTP server (`llama-server`, default `http://127.0.0.1:8081`, configurable via `LLAMA_SERVER_URL`).
   - `gateway/backends/local.py` (`LocalModelBackend`) currently sends non-streaming `POST /v1/chat/completions` with `max_tokens=30`, `temperature=0.0`, `stop=["\n"]`, and reads `GET /health` via `health_check()`.
   - Note: `FaultInjectionBackend` (`gateway/backends/fault_injection.py`) wraps `LocalModelBackend` when `FAULT_INJECTION_ENABLED=true`.
   - `serving/model_loader.py` resolves GGUF files from `MODEL_CACHE_DIR` (default `~/.cache/llmops-governance/models`).

3. **Fine-Tuned Qwen2.5 Model & Quantized Variants (Actual State)**:
   - `training/config.yaml` and `training/notebooks/colab_finetuning.ipynb` configure QLoRA fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct` (fallback `Qwen/Qwen2.5-0.5B-Instruct`) on Banking77.
   - `scripts/convert_to_gguf.sh`, `scripts/quantize_model.sh`, `scripts/start_server.sh`, `compose.yaml`, and `serving/model_loader.py` all reference `qwen2.5-1.5b-instruct*.gguf` (F16 -> `qwen2.5-1.5b-instruct.gguf`, `q8_0`, `q4_k_m`).
   - **Discrepancy noted**: `configs/model.yaml` still lists `Meta-Llama-3-8B-Instruct.Q4_K_M.gguf` and Llama-style `<|begin_of_turn|>` prompt tags; `configs/default.yaml` also lists `QuantFactory/Meta-Llama-3-8B-Instruct-GGUF` while `evaluation/evaluate.py` / `scripts/run_benchmarks_and_loadtest.py` label the local model `local-qwen2.5-1.5b-q4_k_m`.
   - **On-disk status**: As of initial audit, `~/.cache/llmops-governance/models/` does not exist (no `.gguf` files are present on disk, and `llama-server` / `llama-quantize` are not installed in `PATH`).

4. **Commercial API Backend**:
   - `gateway/backends/baseline.py` implements `BaselineAPIBackend` (OpenAI-compatible `POST /chat/completions` against `https://api.openai.com/v1`, non-streaming, using `OPENAI_API_KEY`, `model="gpt-4o-mini"`, `max_tokens=30`, `temperature=0.0`, 77-label system prompt + 5 few-shot examples from `FEW_SHOT_EXAMPLES`).
   - When `OPENAI_API_KEY` is missing, `gateway/main.py` instantiates `MockBaselineBackend` (deterministic keyword matcher, clearly annotated `metadata={"is_mock": True}`, `model_name="mock-baseline"`).

5. **Where Token Counts & Latency Are Logged**:
   - **Request response (`ClassifyResponse` in `src/llmops_governance/schemas/requests.py`)**: returns `latency_ms` (total wall-clock ms measured in `gateway/api/classify.py`); does not yet return `ttft_ms`, `tpot_ms`, token counts, or MBU.
   - **Database (`RequestLog` in `src/llmops_governance/metrics/models.py`)**: SQLAlchemy table `request_logs` persists `input_tokens`, `output_tokens`, `latency_ms`, `tokens_per_second`, `estimated_cost`, `route`, `model_name`, `fallback_used`, `fallback_reason`, `error`, `experiment_mode`, `experiment_id` asynchronously via `RequestLogger` (`gateway/services/__init__.py`) -> `RequestLogRepository` (`src/llmops_governance/metrics/repository.py`).
   - **In-memory gateway metrics (`MetricsCollector` in `src/llmops_governance/metrics/collector.py`)**: stores rolling `latency_ms` window, route counts, fallbacks, errors, accuracy; served by `GET /metrics` (`gateway/api/metrics_api.py`).
   - **Rollback evaluation (`RollbackMonitor` in `gateway/resilience/rollback.py`)**: evaluates `request_logs` for `route == "local"` against `min_accuracy`, `max_error_rate`, `max_p95_latency_ms`.

6. **Cost Dashboard Code**:
   - Entrypoint: `dashboard/app.py` -> `dashboard/pages/cost_intelligence.py`.
   - Uses `DashboardDB` (`dashboard/services/db_service.py`) to query SQLite/PostgreSQL and `CostCalculator` / `PricingAssumptions` (`evaluation/cost.py`) for cost per 1k queries, break-even monthly volume, and low/base/high sensitivity tables.
   - Latency view lives in `dashboard/pages/latency_throughput.py` (currently histogram/box plot/percentiles of `latency_ms` and `tokens_per_second` only).

7. **Banking77 Evaluation Code**:
   - Canonical labels: `BANKING77_LABELS` / `BANKING77_LABEL_SET` in `src/llmops_governance/core/constants.py`; normalization in `src/llmops_governance/utils/validation.py`.
   - Golden split: `data/splits/golden_test.json` (500 examples, seed=42, SHA-256 `f1cce3e0...` in `data/manifests/dataset_manifest.json`).
   - Metrics & orchestration: `evaluation/{metrics,evaluate,comparison,predictions,cost}.py`, plus `loadtest/replay.py` and `scripts/run_benchmarks_and_loadtest.py`.

8. **`configs/model.yaml` Summary**:
   - Currently has `model.base_model`, `filename`, `quantization`, `context_size: 2048`, `n_threads: 4`, `n_gpu_layers: 0`, `use_mmap`, `use_mlock`, `server.{host,port,embedding,n_parallel}`, `inference.{temperature,top_p,top_k,max_tokens,repeat_penalty,stop_tokens}`, `prompt_template`.
   - `Settings.from_yaml()` in `src/llmops_governance/config/settings.py` parses `configs/*.yaml`, though `ModelSettings` currently only declares flat fields (`llama_server_url`, `local_model_timeout_ms`, `max_concurrent_requests`, `context_size`, `n_threads`, `model_cache_dir`) — nested `decoding` and `speculative` keys must be added cleanly without breaking backward-compatible flat loading.
