.PHONY: setup lint typecheck test coverage run-api run-dashboard demo redteam benchmark figures report proof

setup:
	uv sync --group dev

lint:
	uv run ruff check src tests
	uv run black --check src tests

typecheck:
	uv run mypy src

test:
	uv run pytest

coverage:
	uv run pytest --cov=agentshield_fw --cov-report=term-missing --cov-report=html

run-api:
	uv run uvicorn agentshield_fw.api.app:create_app --factory --host 127.0.0.1 --port 8000 --reload

run-dashboard:
	uv run streamlit run src/agentshield_fw/dashboard/app.py

demo:
	uv run agentshield-fw demo

redteam:
	uv run agentshield-fw redteam

benchmark:
	uv run agentshield-fw benchmark

figures:
	uv run agentshield-fw figures

report:
	uv run agentshield-fw report

proof:
	uv run agentshield-fw proof
