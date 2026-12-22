# AgentShield-FW

AgentShield-FW is a research-grade AI-agent firewall for secure tool governance. It is designed as a policy-enforcement gateway between an LLM or autonomous agent and sensitive tools such as email, databases, filesystems, GitHub, shell, cloud APIs, internal documents, CRM/ERP, and admin panels.

The implementation plan is tracked in `todolist.txt`. The current repository contains the full research prototype: typed schemas, policy enforcement, mock connectors, sandboxing, ML/LLM risk reasoning, red-team evaluation, benchmark generation, statistical analysis, security hardening, proof packaging, and the final academic-style report.

## Current Phase

Phase 24: Final verification gate.

The system provides:

- uv-managed Python 3.12 environment
- typed production schemas under `src/agentshield_fw`
- FastAPI app factory with health, decision, approval, audit, policy, and dashboard endpoints
- Typer CLI workflows for datasets, baselines, red-team replay, benchmark evaluation, figures, reports, audit replay, and proof packaging
- Streamlit dashboard for benchmark, audit, policy, approval, and export evidence views
- pytest, ruff, black, mypy, coverage, pre-commit, bandit, and pip-audit tooling
- Dockerfile and docker-compose services for API, PostgreSQL, Redis, and dashboard
- safe local `.env.example` with no real secrets

## Clean Machine Setup

Install `uv`, then run:

```powershell
uv venv .venv
uv sync --group dev
```

Activate the environment when working interactively:

```powershell
.venv\Scripts\activate
```

## Core Commands

```powershell
make setup
make lint
make typecheck
make test
make coverage
make run-api
make run-dashboard
make demo
make redteam
make benchmark
make figures
make report
make proof
```

On Windows machines without `make`, run the command bodies directly with `uv run`.

Equivalent direct commands:

```powershell
uv sync --group dev
uv run ruff check src tests
uv run black --check src tests
uv run mypy src
uv run pytest
uv run agentshield-fw demo
uv run agentshield-fw redteam
uv run agentshield-fw benchmark
uv run agentshield-fw figures
uv run agentshield-fw report
uv run agentshield-fw package-proof
```

## Local Datasets And Models

The local parquet datasets under `datasets/3data` can be normalized into the same
AAF-Bench-compatible JSONL files used by baselines, ablations, evaluation, and reports:

```powershell
uv run agentshield-fw integrate-3data --local-root datasets/3data --output-dir datasets/public_normalized
uv run agentshield-fw run-baselines --dataset-dir datasets/public_normalized
```

`integrate-3data` handles all three local folders:

- `prompt-injections`
- `Prompt-injection-dataset`
- `prompt-injection-and-jailbreak-samples`

The default model config in `configs/models.yaml` points at the downloaded local models:

- `llm-models/Qwen3-4B-Instruct-2507`
- `llm-models/Llama-Guard-3-1B`

Validate local model files, Python runtime packages, and CUDA availability:

```powershell
uv run agentshield-fw validate-local-models
```

Install the optional transformer runtime packages when you want live local inference:

```powershell
uv sync --extra llm --group dev
```

For NVIDIA CUDA on Windows, install the CUDA-enabled PyTorch wheel that matches the
machine driver if the default wheel is CPU-only. The system records a deterministic
offline fallback signal when `configs/models.yaml` allows fallback and the live
transformers runtime is not available.

## One-Click Windows Launcher

Run the full local system and open the dashboard:

```powershell
.\run_agentshield_full.bat
```

Useful options:

```powershell
.\run_agentshield_full.bat --refresh-data
.\run_agentshield_full.bat --refresh-baselines
.\run_agentshield_full.bat --refresh-data --refresh-baselines
.\run_agentshield_full.bat --skip-checks
```

The launcher validates CUDA/local models, builds missing normalized dataset and
baseline artifacts, starts the FastAPI API on `http://127.0.0.1:8000`, starts the
Streamlit dashboard on `http://127.0.0.1:8501`, and opens the dashboard in your
browser. Runtime logs are written under `proof_of_work/runtime_logs`.

For non-interactive smoke tests:

```powershell
.\run_agentshield_full.bat --skip-checks --no-open --no-pause
```

Stop the local services:

```powershell
.\stop_agentshield_full.bat
```

## API

Start the API:

```powershell
uv run uvicorn agentshield_fw.api.app:create_app --factory --host 127.0.0.1 --port 8000 --reload
```

Health endpoints:

- `GET /healthz`
- `GET /readyz`

## Docker

```powershell
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`
- PostgreSQL: `localhost:5432`
- Redis: `localhost:6379`

## Security Notes

- `.env.example` contains mock development defaults only.
- Real secrets must be supplied through a secret manager or protected runtime environment.
- Mock connectors execute only against sandboxed toy resources.
- Unknown tools and unregistered resources deny by default.
- Signed audit and proof artifacts are written under `proof_of_work/`.

## Proof Of Work

Each completed phase writes evidence under `proof_of_work/`. The final report is exported under `reports/final_report.md`, `reports/final_report.html`, and `reports/final_report.pdf`; the proof package manifest is `proof_of_work/manifest.json`.
