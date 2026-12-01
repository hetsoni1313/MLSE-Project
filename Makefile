# =============================================================================
# LLMOps Governance Platform - Makefile
# =============================================================================

.DEFAULT_GOAL := help

PYTHON := python3
PIP := pip
SRC_DIR := src
TEST_DIR := tests
GATEWAY_MODULE := gateway.main
DASHBOARD_ENTRY := dashboard/app.py

BLUE := \033[36m
GREEN := \033[32m
YELLOW := \033[33m
RESET := \033[0m

.PHONY: setup install test test-unit test-integration lint format validate bandwidth \
        run-gateway run-dashboard download-data prepare-data evaluate docker-build \
        docker-up docker-down clean help

setup: ## Create virtual environment and install all dependencies
	@echo "$(BLUE)>>> Creating virtual environment...$(RESET)"
	$(PYTHON) -m venv venv
	@echo "$(BLUE)>>> Installing dependencies...$(RESET)"
	venv/bin/pip install --upgrade pip setuptools wheel
	venv/bin/pip install -r requirements.txt
	venv/bin/pip install -e ".[dev]"
	@echo "$(GREEN)>>> Setup complete! Activate with: source venv/bin/activate$(RESET)"

install: ## Install package cleanly in editable mode
	$(PIP) install -e ".[dev]"

test: ## Run full test suite with coverage report
	$(PYTHON) -m pytest $(TEST_DIR) \
		--cov=$(SRC_DIR)/llmops_governance \
		--cov-report=term-missing \
		-v --tb=short

test-unit: ## Run unit tests
	$(PYTHON) -m pytest $(TEST_DIR)/unit -v --tb=short

test-integration: ## Run integration tests
	$(PYTHON) -m pytest $(TEST_DIR)/integration -v --tb=short

lint: ## Run ruff checks and mypy type checks
	$(PYTHON) -m ruff check src gateway evaluation tests
	$(PYTHON) -m ruff format --check src gateway evaluation tests
	$(PYTHON) -m mypy src --ignore-missing-imports

format: ## Auto-format code with ruff
	$(PYTHON) -m ruff format src gateway evaluation tests
	$(PYTHON) -m ruff check --fix src gateway evaluation tests

validate: ## Run repository structure and test validation script
	bash scripts/validate_project.sh

bandwidth: ## Measure host memory bandwidth (STREAM Copy/Triad)
	$(PYTHON) scripts/measure_bandwidth.py --array-mb 128 --repeats 7 --warmup 2

run-gateway: ## Start FastAPI gateway on http://localhost:8000
	$(PYTHON) -m uvicorn $(GATEWAY_MODULE):app --host 0.0.0.0 --port 8000 --reload

run-dashboard: ## Start Streamlit dashboard on http://localhost:8501
	$(PYTHON) -m streamlit run $(DASHBOARD_ENTRY) --server.port 8501 --server.address 0.0.0.0

download-data: ## Download the Banking77 dataset
	$(PYTHON) scripts/download_data.py

prepare-data: ## Split and prepare dataset splits
	$(PYTHON) scripts/prepare_data.py

evaluate: ## Run end-to-end benchmark & loadtest harness
	$(PYTHON) scripts/run_benchmarks_and_loadtest.py

docker-build: ## Build Docker images
	docker compose build

docker-up: ## Start services with Docker Compose
	docker compose up -d

docker-down: ## Stop Docker Compose services
	docker compose down -v

clean: ## Remove build artifacts, caches, coverage, and temp test databases
	rm -rf build/ dist/ *.egg-info src/*.egg-info .eggs/
	rm -rf .pytest_cache/ .mypy_cache/ .ruff_cache/ htmlcov/ .coverage coverage.xml
	rm -f data/test_*.db
	find . -path ./venv -prune -o -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -path ./venv -prune -o -name "*.pyc" -delete 2>/dev/null || true

help: ## Show available make targets
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-18s$(RESET) %s\n", $$1, $$2}'
	@echo ""
