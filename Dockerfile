FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv sync --no-dev --no-install-project && uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "agentshield_fw.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
