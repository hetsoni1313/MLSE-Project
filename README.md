# Intelligent LLMOps Cost & Latency Governance Platform

[![CI](https://github.com/hetsoni1313/MLSE-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/hetsoni1313/MLSE-Project/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end LLMOps and ML-systems governance platform for safely migrating customer-intent classification (**Banking77**, 77 classes) from commercial APIs (`gpt-4o-mini`) to a fine-tuned, quantized local SLM (**Qwen2.5-1.5B-Instruct** via `llama.cpp`). It pairs a self-healing **FastAPI routing gateway** with **hardware-level inference observability** (memory-bandwidth rooflines, TTFT vs TPOT latency budgeting, KV-cache scaling, quantization significance testing, and per-request MBU monitoring).

---

## System Architecture

```mermaid
flowchart LR
    C["Client / Replay CLI"] -->|"POST /classify"| G["FastAPI Gateway :8000"]
    G --> R{"Routing Engine<br/>Weighted / Sticky / Shadow / Canary"}
    R -->|"Baseline"| API["Commercial API / Mock Baseline"]
    R -->|"Local"| L["llama.cpp Server :8081<br/>Qwen2.5-1.5B GGUF"]
    L -.->|"Timeout / Fault"| CB["Circuit Breaker & Fallback"]
    CB -.->|"Failover"| API
    API --> DB[("SQLite / PostgreSQL")]
    L --> DB
    DB --> RB["Rollback Monitor<br/>Accuracy / Error / TTFT & Context TPOT"]
    RB -.->|"Auto-Rollback"| R
    DB --> UI["Streamlit Dashboard :8501"]
    DB --> EV["Offline Eval & MBU Analytics"]
```

## Key Capabilities

- **Intelligent Traffic Governance:** Configurable A/B weighted splits (`gateway/routing/`), deterministic SHA-256 `user_id` sticky assignment, silent shadow execution, and staged canary rollouts updated live via `/admin/config`.
- **Resilience & Context-Aware Rollback:** Three-state circuit breaker and transparent baseline failover (`0` client 5xx errors under local outages), plus automatic rollback triggered by accuracy drops, error spikes, p95 prefill latency (`ttft_ms`), or context-bucketed decode speed (`tpot_ms` across `short <= 512`, `medium <= 2048`, `long > 2048` in [`configs/thresholds.yaml`](configs/thresholds.yaml)).
- **ML-Systems Hardware Observability:** Separates prefill (`ttft_ms`) from decode (`tpot_ms`), models memory-bandwidth-bound decode ($\mathrm{TPOT} \approx \frac{B_{\mathrm{read}}}{\mathrm{BW}}$, where $B_{\mathrm{read}}$ is bytes read from memory and $\mathrm{BW}$ is memory bandwidth), and logs `n_prompt_tokens`, `n_output_tokens`, `model_bytes`, `bandwidth_gbps`, and per-request **Memory Bandwidth Utilization** ($\mathrm{MBU} = \frac{B_{\mathrm{model}}}{\mathrm{TPOT} \cdot \mathrm{BW}}$, logged as `achieved_mbu`), filtering short outputs (`< 16` tokens) so scheduling jitter does not skew utilization charts.
- **Controlled Benchmarking & Statistics:** Host STREAM bandwidth baseline, `F16` / `Q8_0` / `Q4_K_M` rooflines, Wilson/bootstrap 95% confidence intervals and paired McNemar significance tests, greedy vs sampling entropy sweeps, KV-cache scaling regression across `128–4096` tokens, speculative decoding + API cascade verification, and monthly break-even ($Q^{*}$) cost modeling.

---

## Measured Host Baseline & Verification

| Metric / Check | Observed Result | Source |
|---|---|---|
| Host Hardware Profile | Apple M4 (10 cores, 16 GiB unified memory, `arm64`) | [`configs/hardware.yaml`](configs/hardware.yaml) |
| Theoretical LPDDR5X Peak | `120.0 GB/s` | [`configs/hardware.yaml`](configs/hardware.yaml) |
| NumPy STREAM Copy Median (Triad) | `84.678 GB/s` (Triad `51.752 GB/s`, max `87.734 GB/s`) | [`results/hardware_bandwidth_20261201_091535.json`](results/hardware_bandwidth_20261201_091535.json) |
| Automated Test Suite & Coverage | `184 passed`, `87.58%` coverage (`>= 80%` required) | `pytest tests/ --cov=src/llmops_governance` |
| Static Analysis & Repo Validation | `ruff check` + `ruff format --check` clean; `108/108` checks pass | `.github/workflows/ci.yml`, [`scripts/validate_project.sh`](scripts/validate_project.sh) |

> **Dry-Run & Local Prerequisites:** Local `.gguf` weights (`~/.cache/llmops-governance/models/`), `llama-server`/`llama-quantize`, and `OPENAI_API_KEY` are kept outside Git. Without them, the gateway uses `MockBaselineBackend` and benchmark scripts support `--dry-run` (`is_dry_run: true`, ignored by live dashboard charts). See [`docs/limitations.md`](docs/limitations.md) for full setup details.

---

## Quick Start

```bash
# 1. Setup virtual environment and install dependencies
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"

# 2. Download & create stratified Banking77 splits (9,503 / 500 / 500)
python scripts/download_data.py && python scripts/prepare_data.py

# 3. Start FastAPI gateway (port 8000) and Streamlit dashboard (port 8501)
make run-gateway
make run-dashboard   # in a second terminal
```

Test classification and inspect telemetry:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"message": "How do I change my PIN number?"}'

make lint && make test && make validate
```

To run the full stack with PostgreSQL via Docker Compose:

```bash
cp .env.example .env && docker compose up -d
# Include containerized llama.cpp (CPU): docker compose --profile full up -d
```

---

## Benchmarking & Utilities

| Experiment / Tool | Command | Notes |
|---|---|---|
| Measure Host Bandwidth | `python scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --update-config` | Records STREAM Copy & Triad GB/s under `results/` |
| Decode Roofline & MBU | `python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 128` | Pass `--dry-run` to test without `llama-server` |
| Quantization Tradeoff | `python scripts/benchmark_quantization.py --models F16 Q8_0 Q4_K_M --limit 200` | Wilson/bootstrap CIs, McNemar tests; `--recompute-from` supported |
| KV Context Scaling | `python scripts/benchmark_context_scaling.py --lengths 128 256 512 1024 2048 4096` | Fits $\mathrm{TPOT} = a + b L$ and crossover length $L^{*}$ |
| Decoding Strategy Sweep | `python scripts/benchmark_decoding.py --limit 50 --seeds 3` | Greedy vs `top_k` vs `top_p` accuracy and entropy |
| Speculative & Cascade | `python scripts/benchmark_speculative.py --mode both --limit 50` | Mode A local draft + Mode B API cascade verify |
| Legacy DB Migration | `python scripts/migrate_request_logs.py` | Idempotently adds MBU/TTFT/TPOT columns (`NULL` for old rows) |
| Load & Scenario Replay | `python -m loadtest.replay --scenario shadow --requests 50` | Scenarios: `baseline`, `shadow`, `canary_10/50`, `full_local`, `failure_test`, `degraded` |

Interactive analysis notebook: [`notebooks/quantization_tradeoff.ipynb`](notebooks/quantization_tradeoff.ipynb).

---

## Repository Layout & Documentation

```text
├── configs/        # YAML settings (default, routing, thresholds, pricing, model, hardware, logging)
├── src/            # Core library (`llmops_governance`): hardware, llama_client, MBU, stats, DB ORM
├── gateway/        # FastAPI gateway, backends, routing engine, circuit breaker, fallback, rollback
├── dashboard/      # 6-page Streamlit monitoring UI (overview, accuracy, TTFT/TPOT/MBU, cost, routing)
├── evaluation/     # Accuracy, macro-F1, break-even cost model, comparison gates
├── training/       # QLoRA fine-tuning pipeline & Colab notebook for Qwen2.5-1.5B
├── scripts/        # Benchmarks, data prep, GGUF conversion/quantization, DB migration, validation
├── loadtest/       # Async traffic replay across 7 deployment scenarios
├── tests/          # Unit, routing, resilience, evaluation, and gateway integration suites
└── docs/           # Architecture, methodology, design decisions, and experimental notes
```

- **Key Docs:** [`architecture.md`](docs/architecture.md) · [`methodology.md`](docs/methodology.md) · [`speculative.md`](docs/speculative.md) · [`cost_analysis.md`](docs/cost_analysis.md) · [`failure_injection_and_rollback.md`](docs/failure_injection_and_rollback.md) · [`experiment_results.md`](docs/experiment_results.md) · [`implementation_decisions.md`](docs/implementation_decisions.md) · [`limitations.md`](docs/limitations.md) · [`data_dictionary.md`](docs/data_dictionary.md) · [`demo_script.md`](docs/demo_script.md)
- **Gateway Endpoints:** `POST /classify` · `GET /health` · `GET /ready` · `GET /metrics` · `GET|PUT /admin/config` · `GET /admin/rollback-history` · `POST /admin/reset-rollback` · `POST /admin/faults`

## License & Acknowledgments

MIT License ([LICENSE](LICENSE)). Uses [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (`PolyAI/banking77`), [Qwen2.5](https://huggingface.co/Qwen), and [llama.cpp](https://github.com/ggerganov/llama.cpp).
