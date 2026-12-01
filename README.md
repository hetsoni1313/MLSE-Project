# Fine-Tune, Serve, and Route: An Intelligent LLMOps Cost & Latency Governance Platform

[![CI](https://github.com/hetsoni1313/MLSE-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/hetsoni1313/MLSE-Project/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade LLMOps platform that fine-tunes a small language model, serves it locally via llama.cpp, and routes requests intelligently between a commercial API and the local model — with automatic fallback, rollback, cost monitoring, and a professional dashboard.

## 🎯 Problem Statement

Commercial LLM APIs are expensive at scale. This platform demonstrates that a smaller, fine-tuned local model can reduce inference costs while maintaining acceptable quality, and that the transition can be performed safely through intelligent routing, monitoring, and automatic rollback.

## 🏗️ Architecture

```mermaid
graph TB
    Client[Client / Traffic Simulator] --> Gateway[FastAPI Gateway :8000]
    
    Gateway --> Router{Routing Engine}
    Router -->|Baseline| API[Commercial LLM API<br/>GPT-4o-mini]
    Router -->|Local| Local[llama.cpp Server :8081<br/>GGUF Q4_K_M]
    Router -->|Shadow| Both[Both - baseline returned]
    
    Gateway --> Fallback[Fallback Handler]
    Gateway --> Rollback[Rollback Monitor]
    
    API --> DB[(PostgreSQL / SQLite)]
    Local --> DB
    
    DB --> Dashboard[Streamlit Dashboard :8501]
    DB --> Eval[Evaluation Engine]
    
    Eval --> Reports[Experiment Reports]
    
    subgraph Resilience
        Fallback
        Rollback
        CB[Circuit Breaker]
    end
```

## ✨ Key Features

### Intelligent Routing
- **Weighted A/B routing** with configurable traffic splits (100/0, 90/10, 50/50, 0/100)
- **Sticky routing** via deterministic user-ID hashing for consistent experiment assignment
- **Shadow mode** — local model runs silently alongside baseline for comparison
- **Canary deployment** — gradual rollout through configurable stages (5% → 25% → 50% → 100%)
- **Dynamic configuration** — change routing without restarts via admin API

### Resilience & Safety
- **Automatic fallback** — when local model fails, falls back to commercial API
- **Automatic rollback** — monitors accuracy, error rate, and p95 latency; rolls back to baseline when thresholds are violated
- **Circuit breaker** — prevents cascading failures from unhealthy local model
- **Fault injection** — deterministic testing framework for failure scenarios

### Cost Intelligence
- **Per-query cost tracking** with actual token counts
- **Break-even analysis** — finds the monthly query volume where local hosting becomes cheaper
- **Sensitivity analysis** — low/base/high hardware cost scenarios
- **Cost per 1,000 queries** comparison between API and local

### Monitoring & Observability
- **6-page Streamlit dashboard** with real-time metrics
- **Structured logging** with configurable redaction
- **Per-request database logging** with full audit trail
- **Experiment tracking** with MLflow integration

## 📦 Repository Structure

```
├── configs/          # YAML configurations (routing, pricing, thresholds, model)
├── src/llmops_governance/  # Core library (config, schemas, metrics, utils)
├── gateway/          # FastAPI gateway (API, routing, backends, resilience)
├── evaluation/       # Evaluation engine (metrics, cost, comparison)
├── dashboard/        # Streamlit monitoring dashboard (6 pages)
├── training/         # Fine-tuning pipeline (QLoRA, notebooks)
├── serving/          # llama.cpp local model serving
├── loadtest/         # Traffic replay and experiment scenarios
├── tests/            # Test suite (unit, routing, resilience, integration)
├── scripts/          # Setup, conversion, quantization, experiments
├── docs/             # Technical documentation
├── .github/workflows/ # CI/CD and model promotion gate
└── compose.yaml      # Docker Compose deployment
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+ (tested with 3.13)
- macOS (Apple Silicon) or Linux

### 1. Setup
```bash
# Clone and enter the project
cd MLSE-Project

# Create virtual environment and install
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"

# Download and prepare Banking77 dataset
python scripts/download_data.py
python scripts/prepare_data.py

# Copy environment template
cp .env.example .env
# Edit .env with your API key (optional — mock baseline available)
```

### 2. Start the Gateway
```bash
uvicorn gateway.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Send a Request
```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"message": "How do I change my PIN number?"}'
```

### 4. Start the Dashboard
```bash
streamlit run dashboard/app.py --server.port 8501
```

### 5. Run Tests
```bash
pytest tests/ -v
```

### 6. Run Experiment Scenarios
```bash
python -m loadtest.replay --scenario baseline --requests 50
python -m loadtest.replay --scenario shadow --requests 50
python -m loadtest.replay --scenario canary_50 --requests 50
```

## 📏 Measure Your Machine

Decode latency in batch-size-1 autoregressive inference is governed by DRAM memory bandwidth:

```text
TPOT ≈ model_bytes / memory_bandwidth
MBU  = model_bytes / (tpot_ms * 0.001 * peak_bandwidth_gbps * 1e9)
```

1. **Measure host memory bandwidth (NumPy STREAM Copy/Triad)** vs configured hardware peak (`configs/hardware.yaml`):

```bash
python scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --warmup 2 --update-config
```

Measured on **Apple M4 (16 GB Unified Memory)** (`results/hardware_bandwidth_20261201_091535.json`):
- Configured LPDDR5X Peak: `120.0 GB/s`
- NumPy STREAM Copy Median: `84.678 GB/s` (max `87.734 GB/s`)
- NumPy STREAM Triad Median: `51.752 GB/s`

> Single-process NumPy CPU loops achieve ~70.6% of Apple's multi-channel theoretical LPDDR5X ceiling; `configs/hardware.yaml` makes `bandwidth_source` selectable (`configured_peak` default vs `measured_stream`).

2. **Run controlled decode roofline across quantizations** (`F16`, `Q8_0`, `Q4_K_M`, forced fixed `n_predict=128`, `ignore_eos=True`):

```bash
# Requires llama-server in PATH and GGUF files in ~/.cache/llmops-governance/models/
python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 128 --repeats 5 --warmup 2

# Pipeline check without GGUFs (never treated as real hardware numbers)
python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 16 --repeats 3 --dry-run
```

## 🧠 ML-Systems Observability

This repository includes an end-to-end ML-systems observability suite grounded in memory-bandwidth-bound decode theory ($\text{TPOT} \approx \frac{\text{bytes\_read}}{\text{BW}}$, $\text{MBU} = \frac{\text{model\_bytes}}{\text{TPOT} \cdot \text{BW}}$), separating prefill from decode latency and hardware utilization from API cost:

| Capability | Module / Script | Current Verification Status | Artifact / Evidence |
|---|---|---|---|
| **Host Bandwidth Baseline** | `scripts/measure_bandwidth.py` (`src/llmops_governance/hardware.py`) | **MEASURED** (Apple M4 16 GB) | [`results/hardware_bandwidth_20261201_091535.json`](results/hardware_bandwidth_20261201_091535.json) (`84.678 GB/s` Copy median vs `120.0 GB/s` peak) |
| **Decode Roofline & MBU (Task 1)** | `scripts/benchmark_roofline.py` (`src/llmops_governance/roofline.py`) | **PARTIAL** (`--dry-run` verified; awaiting local GGUFs + `llama-server`) | [`results/roofline_dryrun_20261201_091959.json`](results/roofline_dryrun_20261201_091959.json), `docs/img/roofline_dryrun.png` |
| **TTFT vs TPOT & Budget SLOs (Task 2)** | `gateway/backends/*`, `gateway/resilience/rollback.py`, `src/llmops_governance/metrics/latency_budget.py` | **PASS** (gateway SSE + rollback + dashboard tested) | `tests/unit/test_ttft_tpot.py`, `dashboard/pages/latency_throughput.py` |
| **Speculative & Cascade Verify (Task 3)** | `scripts/benchmark_speculative.py` (`src/llmops_governance/speculative.py`) | **PARTIAL** (`--dry-run` Mode A+B verified; awaiting models/API key) | [`results/speculative_dryrun_20261201_093051.json`](results/speculative_dryrun_20261201_093051.json), [`docs/speculative.md`](docs/speculative.md) |
| **Decoding Strategy Sweep (Task 4)** | `scripts/benchmark_decoding.py` (`src/llmops_governance/decoding.py`) | **PARTIAL** (`--dry-run` verified; config/DB logging unit-tested) | [`results/decoding_dryrun_20261201_093624.json`](results/decoding_dryrun_20261201_093624.json), `docs/img/decoding_accuracy_vs_diversity_dryrun.png` |
| **Quantization Tradeoff & CIs (Task 5)** | `scripts/benchmark_quantization.py` (`src/llmops_governance/quantization.py`), `notebooks/quantization_tradeoff.ipynb` | **PARTIAL** (`--dry-run` & `--recompute-from` verified; awaiting GGUFs) | [`results/quantization_dryrun_20261201_094346.json`](results/quantization_dryrun_20261201_094346.json), [`results/quantization_predictions_dryrun_20261201_094346.json`](results/quantization_predictions_dryrun_20261201_094346.json) |
| **KV-Cache Context Scaling (Task 6)** | `scripts/benchmark_context_scaling.py` (`src/llmops_governance/context_scaling.py`) | **PARTIAL** (`--dry-run` & context-aware rollback SLOs tested) | [`results/context_scaling_dryrun_20261201_095128.json`](results/context_scaling_dryrun_20261201_095128.json), `docs/img/context_scaling_dryrun.png` |
| **Per-Request MBU & Migration (Task 7)** | `src/llmops_governance/mbu_analytics.py`, `scripts/migrate_request_logs.py` | **PASS** (gateway logging, legacy DB migration & UI filter tested) | `tests/unit/test_mbu_logging.py`, `dashboard/pages/latency_throughput.py` |

> **Short-Output TPOT & MBU Filtering (`min_output_tokens_for_mbu: 16`):** Banking77 classification outputs are typically 1–10 tokens long (1-token responses have `tpot_ms = None`; 2–10 token responses are dominated by HTTP/SSE chunk scheduling noise). Both [`configs/hardware.yaml`](configs/hardware.yaml) (`min_output_tokens_for_mbu: 16`) and the Streamlit dashboard slider exclude short responses by default when computing per-request MBU distributions and `< 30%` underutilization flags; use `scripts/benchmark_roofline.py --n-predict 128 --ignore-eos` for clean steady-state decode MBU.

> **Live Model Prerequisites:** All `--dry-run` files under `results/*_dryrun_*.json` validate pipeline/statistics logic only and are never reported as hardware benchmarks. See [`docs/BLOCKERS.md`](docs/BLOCKERS.md) for the exact steps to run against local GGUFs + `llama.cpp` + `OPENAI_API_KEY`.

## 🔧 Configuration

### Routing (`configs/routing.yaml`)
```yaml
routing:
  mode: baseline          # baseline | weighted | shadow | canary
  baseline_percentage: 100
  local_percentage: 0
  sticky_enabled: true
```

### Rollback Thresholds (`configs/thresholds.yaml`)
```yaml
rollback:
  enabled: true
  evaluation_window: 100
  min_labelled_samples: 30
  min_accuracy: 0.85
  max_error_rate: 0.05
  max_p95_latency_ms: 5000
```

### Pricing (`configs/pricing.yaml`)
```yaml
pricing:
  provider: openai
  model: gpt-4o-mini
  input_price_per_mtok: 0.15
  output_price_per_mtok: 0.60
  currency: USD
```

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/classify` | Classify a banking message |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness check (DB + backends) |
| GET | `/metrics` | Current gateway metrics |
| GET | `/admin/config` | Get routing config (requires API key) |
| PUT | `/admin/config` | Update routing config |
| GET | `/admin/rollback-history` | Rollback event log |
| POST | `/admin/reset-rollback` | Recover from rollback |
| POST | `/admin/faults` | Toggle fault injection (dev only) |

## 🧪 Experiment Scenarios

| Scenario | Description |
|----------|-------------|
| `baseline` | 100% commercial API traffic |
| `shadow` | Baseline + silent local execution |
| `canary_10` | 90/10 baseline/local split |
| `canary_50` | 50/50 traffic split |
| `full_local` | 100% local model traffic |
| `failure_test` | Local server failure → automatic fallback |
| `degraded` | Degraded accuracy → automatic rollback |

## 🐳 Docker Deployment

```bash
# Start core services (gateway + database + dashboard)
docker compose up -d

# Start with local model server
docker compose --profile full up -d
```

## 📈 Fine-Tuning Pipeline

1. Open `training/notebooks/colab_finetuning.ipynb` in Google Colab
2. Run all cells (requires free T4 GPU)
3. Download the merged model
4. Convert and quantize locally:
```bash
bash scripts/convert_to_gguf.sh ./merged_model
bash scripts/quantize_model.sh
bash scripts/start_server.sh
```

## 🔒 Security

- API keys stored in environment variables only (never in code/logs/Git)
- Admin endpoints protected by API key authentication
- Input validation on all endpoints
- Log redaction for sensitive data
- `.env` excluded from Git

## 📄 Documentation

- [Architecture](docs/architecture.md) — System design and component diagram
- [Methodology](docs/methodology.md) — Evaluation and experiment methodology
- [Cost Analysis](docs/cost_analysis.md) — Cost model and break-even methodology
- [Data Dictionary](docs/data_dictionary.md) — Database schema documentation
- [Deployment](docs/deployment.md) — Deployment guide
- [Troubleshooting](docs/troubleshooting.md) — Common issues and solutions
- [Demo Script](docs/demo_script.md) — 5-minute demonstration guide
- [Limitations](docs/limitations.md) — Known limitations

## 🏷️ Technology Stack

| Component | Technology |
|-----------|-----------|
| Gateway | FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL (production), SQLite (dev) |
| ORM | SQLAlchemy (async) |
| Dashboard | Streamlit, Plotly |
| Local Model | llama.cpp (GGUF Q4_K_M) |
| Fine-tuning | QLoRA, PEFT, TRL, Transformers |
| Experiment Tracking | MLflow |
| Testing | pytest, pytest-asyncio |
| CI/CD | GitHub Actions |
| Containerization | Docker, Docker Compose |
| Linting | Ruff |

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Banking77 Dataset](https://huggingface.co/datasets/PolyAI/banking77) (PolyAI, CC BY 4.0)
- [Qwen2.5](https://huggingface.co/Qwen) (Alibaba Cloud)
- [llama.cpp](https://github.com/ggerganov/llama.cpp) (Georgi Gerganov)

