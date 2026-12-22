.PHONY: help install train serve test lint fmt docker-build docker-run clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install dev dependencies
	pip install -r requirements-dev.txt

train:  ## Train the model and write artifacts/
	python -m src.train

serve:  ## Run the API with auto-reload
	uvicorn src.api:app --reload --port 8000

test:  ## Run the test suite
	pytest -q

lint:  ## Check formatting and lint rules
	ruff check src tests
	ruff format --check src tests

fmt:  ## Apply formatting
	ruff format src tests

docker-build:  ## Build the container (trains during build)
	docker build -t los-predictor:local .

docker-run:  ## Run the container on :8000
	docker run --rm -p 8000:8000 los-predictor:local

clean:
	rm -rf artifacts/*.joblib artifacts/*.json .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
