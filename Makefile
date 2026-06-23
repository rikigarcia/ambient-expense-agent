.PHONY: help install run test lint playground generate-traces grade

help:
	@echo "Available commands:"
	@echo "  make install         - Install/synchronize python dependencies"
	@echo "  make run             - Run the ambient FastAPI web service locally on port 8080"
	@echo "  make playground      - Launch local development environment"
	@echo "  make test            - Run unit and integration tests"
	@echo "  make lint            - Run code quality and style checks"
	@echo "  make generate-traces - Generate traces from evaluation scenarios"
	@echo "  make grade           - Run the agents-cli grading tool on generated traces"

install:
	agents-cli install

run:
	uv run python -m app.fast_api_app

playground:
	agents-cli playground

test:
	uv run pytest tests/unit tests/integration

lint:
	agents-cli lint

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml

