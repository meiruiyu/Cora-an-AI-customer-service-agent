.PHONY: install model-install run data model sft test eval dpo docker
PYTHON ?= .venv/bin/python

install:
	uv sync --python 3.11 --extra dev --frozen

model-install:
	uv sync --python 3.11 --extra train --extra dev --frozen

run:
	$(PYTHON) -m uvicorn cora.api:app --host 127.0.0.1 --port 8000

data:
	$(PYTHON) scripts/fetch_data.py
	$(PYTHON) -m training.prepare_data

model:
	$(PYTHON) scripts/download_model.py

sft:
	$(PYTHON) -m training.sft --model models/qwen-base

test:
	$(PYTHON) -m pytest -q

eval:
	$(PYTHON) -m evaluation.run --backend demo

dpo:
	$(PYTHON) -m training.prepare_preferences
	$(PYTHON) -m training.dpo

docker:
	docker compose up --build -d cora
