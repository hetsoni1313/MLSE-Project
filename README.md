# Intelligent LLMOps Cost & Latency Governance Platform

[![CI](https://github.com/hetsoni1313/MLSE-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/hetsoni1313/MLSE-Project/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/gateway-FastAPI-009688.svg)](gateway/main.py)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit%20(6%20pages)-ff4b4b.svg)](dashboard/app.py)
[![llama.cpp](https://img.shields.io/badge/serving-llama.cpp%20GGUF-orange.svg)](configs/model.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **LLMOps Governance & ML-Systems Observability Platform** built to safely migrate high-volume customer-intent classification (**Banking77**, 77 classes) from commercial cloud APIs (`gpt-4o-mini`) to a fine-tuned, quantized local Small Language Model (**Qwen2.5-1.5B-Instruct** served via `llama.cpp`). The platform unifies a self-healing **FastAPI routing gateway**, **automatic SLO rollback**, **live fault injection**, a **6-page Streamlit observability dashboard**, and **hardware-level inference physics** (STREAM bandwidth rooflines, TTFT vs. TPOT budgeting, KV-cache scaling, quantization hypothesis testing, and break-even economics).

---

## Executive Project Scorecard

| Dimension | Verified Specification / Observed Evidence | Primary Artifact / Module |
|---|---|---|
| **Task & Dataset** | `PolyAI/banking77` (`77` banking intents), stratified `9,503` train / `500` val / `500` golden test (seed `42`) | [`data/manifests/dataset_manifest.json`](data/manifests/dataset_manifest.json) |
| **Local & Cloud Models** | Local `Qwen/Qwen2.5-1.5B-Instruct` (QLoRA `r=16`, GGUF `Q4_K_M` `0.986 GB`, `Q8_0` `1.65 GB`, `F16` `3.09 GB`) vs. `gpt-4o-mini` | [`configs/model.yaml`](configs/model.yaml), [`training/config.yaml`](training/config.yaml) |
| **Host Bandwidth Baseline** | **Apple M4** (`16 GiB`, `arm64`): `84.678 GB/s` STREAM Copy median (`87.734 GB/s` max) vs. `120.0 GB/s` peak | [`results/hardware_bandwidth_20261201_091535.json`](results/hardware_bandwidth_20261201_091535.json) |
| **Resilience Verification** | **6 / 6 lifecycle scenarios passed**: `0` client errors on `5/5` outages; auto-rollback triggered at `2.86%` accuracy (`1/35`) | [`experiments/results/failure_and_rollback_evidence.json`](experiments/results/failure_and_rollback_evidence.json) |
| **Economic Break-Even** | `gpt-4o-mini` (`$0.126 / 1K` queries) breaks even at `285.7K/mo` (Low `$0.05/hr`), `1.43M/mo` (Base `$0.25/hr`), `5.71M/mo` (High `$1.00/hr`) | [`evaluation/cost.py`](evaluation/cost.py), [`configs/pricing.yaml`](configs/pricing.yaml) |
| **Software Quality & CI** | `184 / 184` tests passed, **`87.61%`** coverage (`>= 80%` required), `ruff` + `mypy` strict (`29` files) clean, `108/108` repo checks | [`Makefile`](Makefile), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

> **Navigation:** [1. Architecture](#1-system-architecture--request-lifecycle) · [2. Routing & Resilience](#2-intelligent-routing--self-healing-resilience) · [3. ML-Systems Physics](#3-ml-systems-observability--memory-bandwidth-theory) · [4. Cost & Speculative Bounds](#4-cost-economics-break-even--speculative-decoding) · [5. Data & Training](#5-dataset-stratification-qlora-fine-tuning--quantization) · [6. API, DB & Dashboard](#6-gateway-api-telemetry-schema--6-page-dashboard) · [7. Dry-Run Pipelines](#7-benchmarking-suite--dry-run-pipeline-validation) · [8. Quick Start & Docs](#8-quick-start-configuration--documentation-index)

---

## 1. System Architecture & Request Lifecycle

The platform decouples request serving (`gateway/`), non-blocking asynchronous logging (`RequestLogger` + SQLAlchemy 2.0 async engine), background SLO governance (`RollbackMonitor`), and interactive telemetry analytics (`dashboard/` & `src/llmops_governance/`).

### 1.1 High-Level Platform Architecture

```mermaid
flowchart TB
    subgraph Client ["Client & Load Generation Layer"]
        CLI["curl / REST Client"]
        REPLAY["Async Traffic Replay (loadtest/replay.py)"]
        TESTS["Pytest Suite (184 Tests)"]
    end

    subgraph Gateway ["FastAPI Governance Gateway (:8000)"]
        API["API Routers: /classify, /health, /ready, /metrics, /admin/*"]
        AUTH["X-API-Key Admin Auth"]
        ROUTER["Routing Engine: Baseline / Weighted / Sticky (SHA-256) / Shadow / Canary"]
    end

    subgraph Resilience ["Self-Healing Resilience Layer"]
        CB["Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN)"]
        FB["Fallback Handler (Transparent Baseline Failover)"]
        RB["Rollback Monitor (Accuracy, Error Rate, Context-Bucket TPOT & TTFT SLOs)"]
    end

    subgraph Backends ["Inference Backends & Serving"]
        API_BE["Commercial API Backend (gpt-4o-mini / MockBaselineBackend)"]
        FI_BE["Fault Injection Wrapper (FAULT_INJECTION_ENABLED)"]
        LOCAL_BE["Local Streaming Client (httpx SSE -> TTFT / TPOT)"]
        LLAMA["llama.cpp Server (:8081) — Qwen2.5-1.5B-Instruct GGUF"]
    end

    subgraph DataAndUI ["Async Telemetry, Storage & Analytics"]
        QLOG["Async RequestLogger (asyncio.Queue)"]
        DB[("SQLite / PostgreSQL")]
        DASH["6-Page Streamlit Dashboard (:8501)"]
        OBS["ML-Systems Suite: Bandwidth, Roofline, KV Scaling, Quantization, MBU"]
    end

    CLI & REPLAY & TESTS --> API
    API --> AUTH
    API --> ROUTER
    ROUTER -->|"Baseline / Canary Split"| API_BE
    ROUTER -->|"Local / Shadow Route"| CB
    CB -->|"Allowed"| FB
    FB -->|"Primary Attempt"| FI_BE --> LOCAL_BE --> LLAMA
    FB -.->|"Timeout / HTTP Fault / Circuit Open"| API_BE
    API --> QLOG --> DB
    DB --> RB
    RB -.->|"Threshold Violated -> Auto-Rollback 100% Baseline"| ROUTER
    DB --> DASH
    DB --> OBS
```

### 1.2 Live Request, SSE Timing & Failover Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / Replay CLI
    participant GW as FastAPI Gateway
    participant RE as RoutingEngine
    participant CB as CircuitBreaker
    participant LOC as LocalModelBackend
    participant API as BaselineAPIBackend
    participant DB as Async RequestLogger
    participant RM as RollbackMonitor

    C->>GW: POST /classify with message and user_id
    GW->>RE: select_route using mode, weight, and SHA-256 user hash
    alt Route = local with Fallback protection
        GW->>CB: allow_request?
        alt Circuit CLOSED or HALF_OPEN
            GW->>LOC: Stream SSE completion with explicit decoding params
            alt Local succeeds
                LOC-->>GW: prediction, token counts, TTFT, TPOT, achieved_mbu
                GW->>CB: record_success
            else Timeout, HTTP 5xx, or Fault injected
                LOC--xGW: Failure raised
                GW->>CB: record_failure and open at 5 failures
                GW->>API: Transparent failover with fallback_used = true
                API-->>GW: Baseline prediction and 0 client 5xx errors
            end
        else Circuit OPEN during 30s cooldown
            GW->>API: Immediate short-circuit failover
            API-->>GW: Baseline prediction
        end
    else Route = shadow
        par Serve baseline synchronously
            GW->>API: Execute baseline prediction
            API-->>GW: Client response
        and Shadow local asynchronously
            GW--)LOC: Silent shadow prediction logged for accuracy delta
        end
    end
    GW-->>C: 200 OK with intent, route, TTFT, TPOT, and MBU
    GW--)DB: Enqueue RequestLog via non-blocking asyncio.Queue
    loop Every check_interval_seconds
        RM->>DB: Query evaluation_window for accuracy, error rate, TTFT, context TPOT
        alt SLO breached and samples >= min_labelled_samples
            RM->>RE: Force 100% baseline and persist RollbackEvent audit row
        end
    end
```

### 1.3 Repository Architecture Map

| Directory | Responsibility | Key Modules & Entry Points |
|---|---|---|
| [`src/llmops_governance/`](src/llmops_governance/) | Core library: hardware/GGUF telemetry, SSE client, MBU analytics, roofline, KV scaling, stats, DB ORM | `hardware.py`, `llama_client.py`, `roofline.py`, `context_scaling.py`, `quantization.py`, `decoding.py`, `speculative.py`, `mbu_analytics.py`, `metrics/` |
| [`gateway/`](gateway/) | FastAPI serving gateway, routing engine, circuit breaker, fallback handler, background rollback monitor | `main.py`, `api/{classify,admin,health,metrics_api}.py`, `routing/engine.py`, `resilience/{circuit_breaker,fallback,rollback}.py`, `backends/` |
| [`dashboard/`](dashboard/) | 6-page interactive Streamlit + Plotly governance dashboard & database query service | `app.py`, `pages/{executive_overview,model_performance,latency_throughput,cost_intelligence,routing_reliability,experiments}.py`, `services/db_service.py` |
| [`evaluation/`](evaluation/) | Classification accuracy/macro-F1, prediction validation, promotion comparison gates, cost break-even engine | `evaluate.py`, `metrics.py`, `comparison.py`, `cost.py`, `predictions.py` |
| [`training/`](training/) | QLoRA fine-tuning configuration, dataset formatting, checkpoint evaluation, Google Colab notebook | `config.yaml`, `train.py`, `dataset.py`, `format_data.py`, `notebooks/colab_finetuning.ipynb` |
| [`loadtest/`](loadtest/) | Asynchronous multi-concurrency traffic replay across 7 deployment scenarios | `replay.py`, `config.yaml` |
| [`scripts/`](scripts/) | Hardware benchmarks, Banking77 prep, GGUF conversion/quantization, legacy DB migration, repo validation | `measure_bandwidth.py`, `benchmark_*.py`, `migrate_request_logs.py`, `generate_readme_charts.py`, `validate_project.sh` |
| [`tests/`](tests/) | Unit, routing, resilience, evaluation, and FastAPI integration test suites (`184` tests) | `tests/unit/`, `tests/routing/`, `tests/resilience/`, `tests/evaluation/`, `tests/integration/` |

---

## 2. Intelligent Routing & Self-Healing Resilience

### 2.1 Traffic Governance Modes ([`configs/routing.yaml`](configs/routing.yaml))

| Routing Mode | Behavior | Determinism / Rollout Mechanism |
|---|---|---|
| **Baseline** | `100%` routed to commercial API (`gpt-4o-mini` or `MockBaselineBackend`) | Establish reference accuracy, latency, and cost baseline |
| **Shadow** | Client receives baseline response; local SLM executes silently in parallel | Zero-risk accuracy, format validity, and latency comparison logged in `request_logs` |
| **Weighted A/B + Sticky** | Splits traffic (`cloud_percentage` / `local_percentage`) via `RoutingEngine` | Deterministic **SHA-256(`user_id`) % 100** bucketing (`sticky_routing: true`) keeps user assignments consistent across retries |
| **Staged Canary** | Automated progression configured through `5% -> 25% -> 50% -> 100%` local traffic | Guarded by minimum request thresholds (`100`, `500`, `1,000`) and live updates via `PUT /admin/config` |

### 2.2 Resilience State Machines (Circuit Breaker & Auto-Rollback)

```mermaid
stateDiagram-v2
    state "Circuit Breaker (gateway/resilience/circuit_breaker.py)" as CB {
        [*] --> CLOSED
        CLOSED --> OPEN : "failure_count >= 5"
        OPEN --> HALF_OPEN : "elapsed >= 30.0s cooldown"
        HALF_OPEN --> CLOSED : "success_count >= 2"
        HALF_OPEN --> OPEN : "any probe failure"
    }

    state "Automatic Traffic Rollback (gateway/resilience/rollback.py)" as RB {
        [*] --> LOCAL_ACTIVE : "Canary / Weighted Local > 0%"
        LOCAL_ACTIVE --> ROLLED_BACK : "accuracy < 75% OR error > 5% OR TTFT/TPOT SLO breach"
        ROLLED_BACK --> LOCAL_ACTIVE : "Explicit admin recovery: POST /admin/reset-rollback"
    }
```

### 2.3 Measured 6-Scenario Fault Resilience & Banking77 Stratification

![Measured Fault Resilience Trajectory and Banking77 Dataset Stratification](docs/img/resilience_and_dataset_evidence.png)

*Data sources: [`experiments/results/failure_and_rollback_evidence.json`](experiments/results/failure_and_rollback_evidence.json) and [`data/manifests/dataset_manifest.json`](data/manifests/dataset_manifest.json) (both real artifacts, `is_dry_run: false`).*

| Verified Scenario | Stimulus / Fault Injected | Measured Outcome (`failure_and_rollback_evidence.json`) | Client Impact |
|---|---|---|---|
| **1. Baseline Routing** | `100%` baseline route | `route="baseline"`, `fallback_used=false` | **PASSED** (`0` errors) |
| **2. Shadow Mode** | Silent local mirror enabled | Baseline served to client; shadow execution logged | **PASSED** (`0` errors) |
| **3. Canary Ramp** | Dynamic `10% -> 50%` split via `/admin/config` | Zero-downtime traffic shift recorded in `routing_config_history` | **PASSED** (`0` errors) |
| **4. Outage Failover** | Local backend unavailable (`5` requests sent) | `5 / 5` automatic fallbacks (`availability = 1.0`) | **PASSED** (`0` 5xx responses) |
| **5. Accuracy Breach** | `35` degraded predictions (`2.86%` measured accuracy) | Rollback triggered (`metric=0.0286 < 0.85`), traffic cut `100% -> 0%` local, audit ID `6cc566ad...` | **PASSED** (`100%` baseline protection) |
| **6. Admin Recovery** | Explicit `POST /admin/reset-rollback` | `is_rolled_back=false`, safely resumed at `10%` local traffic | **PASSED** |

### 2.4 Software Test Coverage & Context-Aware SLO Guardrails

![Measured Software Coverage and Context-Aware SLO Guardrails](docs/img/test_coverage_and_slo_matrix.png)

*Data sources: Live `pytest tests/ --cov=src/llmops_governance` run (`184/184` passing, `87.61%` statement coverage over `2,333` statements) and [`configs/thresholds.yaml`](configs/thresholds.yaml).*

Because autoregressive KV-cache reads grow linearly with prompt length $L$, long prompts naturally take more milliseconds per output token. Rather than triggering false alarms on one flat threshold, `RollbackMonitor` evaluates p95 `tpot_ms` inside three context-length buckets configured in [`configs/thresholds.yaml`](configs/thresholds.yaml):
- **Short context** ($L \le 512$ tokens): `max_p95_tpot_ms = 150 ms`
- **Medium context** ($513 \le L \le 2048$ tokens): `max_p95_tpot_ms = 200 ms`
- **Long context** ($L \gt 2048$ tokens): `max_p95_tpot_ms = 300 ms`
- **Prefill & End-to-End SLA:** `max_p95_ttft_ms = 3,000 ms`, `max_p95_latency_ms = 5,000 ms`, `min_accuracy = 0.75`, `max_error_rate = 0.05` (evaluated over `300s` window once `min_labelled_samples = 50` is reached).

---

## 3. ML-Systems Observability & Memory-Bandwidth Theory

Single-request autoregressive decoding (`batch size = 1`) is **memory-bandwidth-bound** rather than compute-bound: generating each token requires streaming virtually the entire model's weights plus the accumulated Key/Value cache tensors from unified DRAM. The telemetry layer separates prefill from decode per request:

$$\mathrm{Total} \approx \mathrm{TTFT} + (N_{\mathrm{out}} - 1) \cdot \mathrm{TPOT}, \qquad \mathrm{TPOT} \approx \frac{B_{\mathrm{read}}}{\mathrm{BW}}, \qquad \mathrm{MBU} = \frac{B_{\mathrm{model}}}{\mathrm{TPOT} \cdot \mathrm{BW}}$$

- **Short-Output MBU Guard (`min_output_tokens_for_mbu: 16`):** Banking77 intent labels are short (`1–10` tokens), where `1`-token responses have undefined TPOT (`None`) and short SSE streams reflect HTTP framing overhead rather than DRAM throughput. Sustained generation telemetry filters `< 16` output tokens (`configs/hardware.yaml`) or runs fixed-length decode sweeps (`--n-predict 128 --ignore-eos`).
- **KV-Cache Context Scaling & Crossover Length ($L^{*}$):** For **Qwen2.5-1.5B-Instruct** (`n_layers = 28`, `n_kv_heads = 2`, `head_dim = 128`, `FP16` KV cache), each context token adds $b_{\mathrm{kv}} = 2 \cdot n_{\mathrm{layers}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot b_{\mathrm{elem}} = 28{,}672\thinspace\mathrm{bytes/token}$:

$$\mathrm{KV}(L) = b_{\mathrm{kv}} \cdot L, \qquad \mathrm{TPOT}(L) \approx \frac{W + \mathrm{KV}(L)}{\mathrm{BW}}, \qquad L^{*} = \frac{W}{b_{\mathrm{kv}}} \approx 34{,}389\thinspace\mathrm{tokens}$$

- **Bandwidth Bottleneck Before Capacity OOM:** On a 16 GiB Apple M4, `Q4_K_M` weights (`0.986 GB`) plus a `4,096`-token FP16 KV cache (`112.3 MiB` / `117.7 MB`) fit easily inside RAM without swapping, yet decode TPOT rises monotonically because an extra `117.7 MB` of KV tensors must still traverse memory bandwidth on every generated token (`10.67%` of per-step DRAM traffic at `4,096` tokens).

### 3.1 Measured Apple M4 STREAM Bandwidth & Analytical Decode Floor

![Apple M4 Unified Memory Bandwidth Baseline and Theoretical Decode Floor](docs/img/apple_m4_bandwidth_measured.png)

*Data source: [`results/hardware_bandwidth_20261201_091535.json`](results/hardware_bandwidth_20261201_091535.json) (`is_dry_run: false`, executed directly on Apple M4 16 GiB).*

| Metric / Quantization Variant | Footprint / Measurement | Theoretical Peak (`120.0 GB/s`) | Measured STREAM Copy (`84.678 GB/s`) | Provenance |
|---|---:|---:|---:|---|
| **STREAM Copy (`128 MB`, 7 runs)** | Median / Max BW | `120.0 GB/s` spec (`100%`) | **`84.678 GB/s`** median (`87.734 GB/s` max, `70.6%`) | Measured (`is_dry_run: false`) |
| **STREAM Triad (`128 MB`, 7 runs)** | Median / Max BW | — | **`51.752 GB/s`** median (`52.224 GB/s` max) | Measured (`is_dry_run: false`) |
| **Qwen2.5-1.5B `F16` Floor** | `3.090 GB` | `25.75 ms` (`38.8 tok/s`) | `36.49 ms` (`27.4 tok/s`) | Exact analytical bound |
| **Qwen2.5-1.5B `Q8_0` Floor** | `1.650 GB` (`1.87x` smaller) | `13.75 ms` (`72.7 tok/s`) | `19.49 ms` (`51.3 tok/s`) | Exact analytical bound |
| **Qwen2.5-1.5B `Q4_K_M` Floor** | `0.986 GB` (`3.13x` smaller) | **`8.22 ms` (`121.7 tok/s`)** | **`11.64 ms` (`85.9 tok/s`)** | Exact analytical bound |

---

## 4. Cost Economics, Break-Even & Speculative Decoding

![Economic Break-Even Analysis and Analytical Speculative Speedup Bounds](docs/img/economics_breakeven_model.png)

*Data sources: Exact analytical evaluations from [`evaluation/cost.py`](evaluation/cost.py) ([`configs/pricing.yaml`](configs/pricing.yaml)) and [`src/llmops_governance/speculative.py`](src/llmops_governance/speculative.py).*

### 4.1 Break-Even Volume ($Q^{*}$) Across Hardware Hosting Tiers

Assuming `gpt-4o-mini` API rates (`$0.15 / 1M` input, `$0.60 / 1M` output tokens) with `800` input tokens and `10` output tokens per classification query (`c_API = $0.000126 / query` = **`$0.126 / 1K` queries**), monthly API spend overtakes always-on dedicated local hosting at break-even volume $Q^{*} = C_{\mathrm{fixed}} / c_{\mathrm{API}}$ (where $C_{\mathrm{fixed}}$ is monthly fixed hardware cost `hourly_cost * 720`):

| Hosting Scenario (`configs/pricing.yaml`) | Hourly Cost | Monthly Fixed (`24x30h`) | Amortized Local Cost / 1K (at 200 q/hr) | Monthly Break-Even Volume ($Q^{*}$) | Daily Rate Equivalent |
|---|---:|---:|---:|---:|---:|
| **Low (Owned Apple Silicon / Power)** | `$0.05 / hr` | `$36.00 / mo` | `$0.250 / 1K` | **`285,714` queries/mo** | `~9.5K` queries/day |
| **Base (Small Cloud CPU Instance)** | `$0.25 / hr` | `$180.00 / mo` | `$1.250 / 1K` | **`1,428,571` queries/mo** | `~47.6K` queries/day |
| **High (Dedicated Cloud GPU)** | `$1.00 / hr` | `$720.00 / mo` | `$5.000 / 1K` | **`5,714,286` queries/mo** | `~190.5K` queries/day |

> **Key Architectural Insight:** Because compact API models (`gpt-4o-mini`) cost only `$0.126` per 1,000 classification queries, spinning up a dedicated `$1.00/hr` cloud GPU only breaks even above `5.71M` queries/month—whereas edge/owned Apple Silicon (`$0.05/hr`) reaches break-even at `~9.5K` queries/day, while hybrid **canary/shadow governance** protects accuracy throughout migration.

### 4.2 Honest Architectural Boundary: Local Speculative vs. API Cascade/Verify

- **Mode A — True Token-Level Speculative Decoding (`LocalSpeculativeRunner`):** Uses `llama-server --model-draft` (`Qwen2.5-0.5B-Instruct Q4_K_M`) alongside target `Qwen2.5-1.5B-Instruct` (`k=4` draft tokens verified in one parallel target forward pass), yielding lossless theoretical speedup $S_{\mathrm{theory}}(\alpha, k, c) = \frac{1 - \alpha^{k+1}}{(1 - \alpha)(1 + k \cdot c)}$ (`1.87x` at $\alpha = 0.80, k = 4, c = 0.20$).
- **Mode B — Commercial API Cascade/Verify (`CascadeVerifyRunner`):** Commercial chat APIs (`/v1/chat/completions`) do **not** accept draft token sequences for single-step parallel verification. Mode B explicitly models a sequence-level cascade/verify pattern (local draft confirmed or overridden by compact API call), tracking prompt tokens saved rather than claiming token-level speculative decoding ([`docs/speculative.md`](docs/speculative.md)).

---

## 5. Dataset Stratification, QLoRA Fine-Tuning & Quantization

- **Dataset Preparation ([`scripts/prepare_data.py`](scripts/prepare_data.py)):** Stratified split of `PolyAI/banking77` (`seed=42`) into **`9,503`** training examples (natural class skew from `28` `contactless_not_working` to `180` `card_payment_fee_charged`, median `120`), **`500`** validation examples (`6–7` per class), and **`500`** golden test examples (`6–7` per class) with SHA-256 integrity hashes recorded in [`data/manifests/dataset_manifest.json`](data/manifests/dataset_manifest.json).
- **QLoRA Fine-Tuning ([`training/config.yaml`](training/config.yaml)):** Trains `Qwen/Qwen2.5-1.5B-Instruct` on T4 GPU via [`training/notebooks/colab_finetuning.ipynb`](training/notebooks/colab_finetuning.ipynb) (`4-bit NF4` double-quantization, LoRA rank `r=16`, `alpha=32`, dropout `0.05` on `q_proj, k_proj, v_proj, o_proj`, `lr=2e-4`, `2` epochs, `max_seq_length=512`, `effective batch=16`).
- **GGUF Export & Quantization ([`scripts/convert_to_gguf.sh`](scripts/convert_to_gguf.sh), [`scripts/quantize_model.sh`](scripts/quantize_model.sh)):** Converts merged Hugging Face weights to `F16` GGUF and produces `Q8_0` / `Q4_K_M` artifacts outside Git under `~/.cache/llmops-governance/models/` (`MODEL_CACHE_DIR`).

---

## 6. Gateway API, Telemetry Schema & 6-Page Dashboard

### 6.1 FastAPI Endpoints ([`gateway/main.py`](gateway/main.py))

| Method & Route | Auth | Purpose |
|---|---|---|
| `POST /classify` | Open | Classify banking intent with dynamic routing, fallback, SSE TTFT/TPOT timing & MBU logging |
| `GET /health` · `GET /ready` | Open | Liveness check + DB/backend readiness probe |
| `GET /metrics` | Open | Aggregated traffic, latency, error rate, and fallback counters |
| `GET \| PUT /admin/config` | `X-API-Key` | Inspect or hot-update routing mode and traffic split percentages without restart |
| `GET /admin/rollback-history` | `X-API-Key` | Audit log of automatic `RollbackEvent` triggers |
| `POST /admin/check-rollback` · `POST /admin/reset-rollback` | `X-API-Key` | Manually trigger SLO evaluation or clear rollback lock (`is_rolled_back=false`) |
| `POST /admin/faults` | `X-API-Key` | Toggle deterministic fault injection (`unavailable`, `high_latency`, `degraded_accuracy`) |

### 6.2 Streamlit Observability Dashboard ([`dashboard/app.py`](dashboard/app.py)) & Database Schema

| Dashboard Page | Module | Visualized Signals & Database Tables ([`docs/data_dictionary.md`](docs/data_dictionary.md)) |
|---|---|---|
| **1. Executive Overview** | `executive_overview.py` | KPI cards (total requests, overall accuracy, p95 latency, cumulative USD spend), route mix, recent logs |
| **2. Model Performance** | `model_performance.py` | Baseline vs. Local accuracy & invalid label rate, per-class top/bottom 10 Banking77 breakdown (`evaluation_summaries`) |
| **3. Latency & Throughput** | `latency_throughput.py` | Separated `p50/p95` **TTFT vs. TPOT**, tokens/s, latency budget breakdown, KV-cache context scaling (`request_logs`) |
| **4. Cost Intelligence & MBU** | `cost_intelligence.py` | USD per 1K queries, interactive $Q^{*}$ break-even sensitivity curves, per-request MBU distribution filtered by token floor |
| **5. Routing & Reliability** | `routing_reliability.py` | Canary traffic history (`routing_config_history`), circuit breaker fallbacks, rollback audit timeline (`rollback_events`) |
| **6. Experiments** | `experiments.py` | Cross-run latency & outcome comparison across recorded runs (`experiment_runs`, `data/benchmark_run.db`) |

Legacy SQLite databases are upgraded non-destructively via [`scripts/migrate_request_logs.py`](scripts/migrate_request_logs.py) (verified on [`data/benchmark_run.db`](data/benchmark_run.db) with `350` existing rows preserved).

---

## 7. Benchmarking Suite & Dry-Run Pipeline Validation

> **Scientific Honesty Disclosure:** Fine-tuned `.gguf` weights, `llama-server`, and live `OPENAI_API_KEY` credentials are kept outside Git ([`docs/limitations.md`](docs/limitations.md)). Every benchmark script below verifies full computation, statistical testing (Wilson 95% CIs, 2,000-resample bootstrap deltas, McNemar exact or $\chi^2$ tests), and plotting logic via `--dry-run` mock SSE transports stored in `results/*_dryrun_*.json` (`"is_dry_run": true`, excluded from live dashboard KPIs).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/img/roofline_dryrun.png" alt="Decode Roofline Dry-Run" /><br/>
      <sub><b>Decode Roofline Pipeline [DRY-RUN MOCK TRANSPORT]</b><br/><code>results/roofline_dryrun_20261201_091959.json</code></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/img/context_scaling_dryrun.png" alt="KV Context Scaling Dry-Run" /><br/>
      <sub><b>KV Context Scaling 128–4096 tok [DRY-RUN PIPELINE]</b><br/><code>results/context_scaling_dryrun_20261201_095128.json</code></sub>
    </td>
  </tr>
</table>

| Benchmark / Utility | Reproducible Command | Statistical / Systems Output | Verified Artifact (`results/`) |
|---|---|---|---|
| **Host STREAM Bandwidth** | `python scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --update-config` | Empirical Copy & Triad GB/s baseline (**MEASURED**) | [`hardware_bandwidth_20261201_091535.json`](results/hardware_bandwidth_20261201_091535.json) |
| **Decode Roofline & MBU** | `python scripts/benchmark_roofline.py --models F16 Q8_0 Q4_K_M --n-predict 128` | Predicted vs. measured TPOT, MBU%, dequantization gap (`--dry-run`) | [`roofline_dryrun_20261201_091959.json`](results/roofline_dryrun_20261201_091959.json) |
| **Quantization Tradeoff** | `python scripts/benchmark_quantization.py --models F16 Q8_0 Q4_K_M --limit 200` | Wilson & bootstrap 95% CIs, paired McNemar tests (`--recompute-from`) | [`quantization_dryrun_20261201_094346.json`](results/quantization_dryrun_20261201_094346.json) |
| **KV Context Scaling** | `python scripts/benchmark_context_scaling.py --lengths 128 256 512 1024 2048 4096` | OLS $\mathrm{TPOT}(L) = a + b L$ fit, $R^2$, crossover $L^{*}$ (`--dry-run`) | [`context_scaling_dryrun_20261201_095128.json`](results/context_scaling_dryrun_20261201_095128.json) |
| **Decoding Strategy Sweep** | `python scripts/benchmark_decoding.py --limit 50 --seeds 3` | Greedy vs. `top_k` vs. `top_p` accuracy & entropy bits (`--dry-run`) | [`decoding_dryrun_20261201_093624.json`](results/decoding_dryrun_20261201_093624.json) |
| **Speculative & Cascade** | `python scripts/benchmark_speculative.py --mode both --limit 50 --draft-tokens-k 4` | Mode A speedup vs. $S_{\mathrm{theory}}$; Mode B token savings (`--dry-run`) | [`speculative_dryrun_20261201_093051.json`](results/speculative_dryrun_20261201_093051.json) |
| **Legacy DB Migration** | `python scripts/migrate_request_logs.py` | Idempotently adds MBU/TTFT/TPOT/decoding columns (`NULL` legacy rows) | [`scripts/migrate_request_logs.py`](scripts/migrate_request_logs.py) |
| **Presentation Chart Sync** | `python scripts/generate_readme_charts.py` | Regenerates all 4 presentation PNGs directly from repo data & live coverage | [`scripts/generate_readme_charts.py`](scripts/generate_readme_charts.py) |

Interactive quantization analysis notebook: [`notebooks/quantization_tradeoff.ipynb`](notebooks/quantization_tradeoff.ipynb).

---

## 8. Quick Start, Configuration & Documentation Index

### 8.1 Local Execution (macOS Apple Silicon / Python 3.11+)

```bash
# 1. Create virtual environment and install package + dev tools
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# 2. Download & build stratified Banking77 splits (9,503 / 500 / 500)
python scripts/download_data.py && python scripts/prepare_data.py

# 3. Start FastAPI gateway (:8000) and Streamlit dashboard (:8501)
make run-gateway
make run-dashboard   # in a second terminal

# Optional (requires `brew install llama.cpp` and GGUF model in ~/.cache/llmops-governance/models/)
bash scripts/start_server.sh
```

Verify inference, traffic replay, and full quality gates:

```bash
# Classify a sample banking query
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"message": "How do I change my PIN number?", "user_id": "demo-user-1"}'

# Replay any loadtest scenario (smoke, baseline_only, weighted_50_50, shadow, canary_rollout, stress, endurance)
python -m loadtest.replay --scenario shadow --requests 50 --concurrency 2

# Run linting, static typing, full 184-test suite with coverage, and 108 repo checks
make lint && make test && make validate
```

### 8.2 Containerized Deployment (`compose.yaml`)

```bash
cp .env.example .env
docker compose up -d                                        # Gateway + PostgreSQL + Streamlit Dashboard
MODEL_CACHE_DIR=/path/to/models docker compose --profile full up -d  # + containerized llama.cpp server
```

### 8.3 Configuration & Documentation Reference

<details>
<summary><b>Click to expand all 7 YAML configurations & complete documentation map</b></summary>

| Resource | Link | Description |
|---|---|---|
| **Runtime Defaults** | [`configs/default.yaml`](configs/default.yaml) | Gateway host/port, SQLite/PostgreSQL URL, logging redaction, default model endpoints |
| **Hardware Telemetry** | [`configs/hardware.yaml`](configs/hardware.yaml) | Apple M4 `120.0 GB/s` peak, `84.678 GB/s` STREAM copy, `min_output_tokens_for_mbu: 16` |
| **Model & Decoding** | [`configs/model.yaml`](configs/model.yaml) | `Qwen2.5-1.5B-Instruct` `Q4_K_M`, prompt template, speculative & greedy decoding defaults |
| **Pricing & Break-Even** | [`configs/pricing.yaml`](configs/pricing.yaml) | `gpt-4o-mini` / `gemini-1.5-flash` / local token & hosting cost rates |
| **Routing Policies** | [`configs/routing.yaml`](configs/routing.yaml) | Baseline, A/B sticky (`hash_seed: 42`), shadow, and 4-stage canary schedules |
| **SLO Thresholds** | [`configs/thresholds.yaml`](configs/thresholds.yaml) | Accuracy, error rate, TTFT, and context-bucketed TPOT rollback gates |
| **Architecture** | [`docs/architecture.md`](docs/architecture.md) | Layered diagram & component responsibilities |
| **System Design** | [`docs/system_design.md`](docs/system_design.md) | Non-blocking async queue design, thread safety, M4 16 GiB RAM budget |
| **Methodology** | [`docs/methodology.md`](docs/methodology.md) | Statistical tests, roofline MBU physics, and KV-cache crossover derivations |
| **Speculative & Cascade** | [`docs/speculative.md`](docs/speculative.md) | Token-level Mode A vs. API cascade Mode B mathematical boundaries |
| **Failure & Rollback** | [`docs/failure_injection_and_rollback.md`](docs/failure_injection_and_rollback.md) | 6 fault injection test scenarios and deterministic rollback proof |
| **Cost Analysis** | [`docs/cost_analysis.md`](docs/cost_analysis.md) | Break-even $Q^{*}$ equations and hosting sensitivity methodology |
| **Experiment Results** | [`docs/experiment_results.md`](docs/experiment_results.md) | Observed measurements vs. `--dry-run` benchmark reproduction commands |
| **Data Dictionary** | [`docs/data_dictionary.md`](docs/data_dictionary.md) | Relational schema for all SQLite / PostgreSQL tables |
| **Demo Walkthrough** | [`docs/demo_script.md`](docs/demo_script.md) | 5-minute live presentation script (`Baseline -> Shadow -> Canary -> Fault -> Dashboard`) |
| **Deployment & Troubleshooting** | [`docs/deployment.md`](docs/deployment.md) · [`docs/troubleshooting.md`](docs/troubleshooting.md) | Local macOS / Docker setup and diagnostics |
| **Decisions & Limitations** | [`docs/implementation_decisions.md`](docs/implementation_decisions.md) · [`docs/limitations.md`](docs/limitations.md) | Engineering tradeoffs, local prerequisites, and scope boundaries |

</details>

---

## License & Acknowledgments

Released under the [MIT License](LICENSE). Built with [PolyAI/Banking77](https://huggingface.co/datasets/PolyAI/banking77), [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), and [llama.cpp](https://github.com/ggerganov/llama.cpp).

---

## TEAM: BUG BUSTERS

| **Het Katrodiya** |              202518005
| **D Ram Prahasith Sharma** |     202518009
| **Vrushil Panwala** |            202518010
| **Aksh Patel** |                 202518046
