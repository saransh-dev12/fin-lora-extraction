SHELL := /bin/bash
VENV ?= .venv
PY ?= $(VENV)/bin/python
CONFIG ?= configs/smoke_cpu.yaml
ADAPTER ?= artifacts/smoke_cpu/adapter
REPORT_DIR ?= artifacts/smoke_cpu/reports

.PHONY: setup test lint smoke run data train compare clean

setup:
	@test -x $(PY) || uv venv --python 3.11 $(VENV)
	uv pip install --python $(PY) -r requirements.txt
	uv pip install --python $(PY) --no-deps -e .
	@echo "Setup complete. Activate with: source $(VENV)/bin/activate"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

# Download and split the dataset configured in CONFIG (real_gpu.yaml hits HF).
data:
	$(PY) -m fin_lora.data --config $(CONFIG)

train:
	$(PY) -m fin_lora.train --config $(CONFIG)

compare:
	$(PY) -m fin_lora.compare --config $(CONFIG) --adapter $(ADAPTER)

# CPU-only tiny end-to-end smoke pipeline (train -> evaluate -> compare) used in CI.
smoke:
	$(PY) -m fin_lora.train --config configs/smoke_cpu.yaml
	$(PY) -m fin_lora.compare --config configs/smoke_cpu.yaml \
		--adapter artifacts/smoke_cpu/adapter --out artifacts/smoke_cpu/reports

# Default local verification: full smoke pipeline on CPU (no GPU required).
run: smoke

clean:
	rm -rf artifacts mlruns mlflow.db mlartifacts .pytest_cache .ruff_cache build *.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
