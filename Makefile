# Developer tasks for LLMGate.
# `make test` runs unit tests and the Docker integration tests.
# `make bench` prints a Locust CSV. It does not start the stack.
.PHONY: install lint format typecheck test test-unit test-integration run compose bench

install:
	pip install -e ".[dev,bench]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

test:
	pytest

test-unit:
	pytest -m "not integration"

test-integration:
	pytest -m integration

run:
	uvicorn llmgate.main:app --app-dir src --host 0.0.0.0 --port 8000 --reload

compose:
	docker compose up --build

bench:
	python scripts/load/run_bench.py
