# SPDX-License-Identifier: Apache-2.0

.PHONY: install lint typecheck test check run

install: ## uv sync incl. dev deps
	uv sync

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy

test:
	uv run pytest -q

check: lint typecheck test ## the full local gate

run: ## dev server on 127.0.0.1:8100
	uv run uvicorn gpudrome.app:app --host 127.0.0.1 --port 8100 --reload
