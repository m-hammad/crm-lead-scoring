# Python services: API, RQ worker, monitoring scheduler, bootstrap and command-line tools.
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

# UV_HTTP_TIMEOUT: give slow connections time to fetch the large wheels (default 30 s).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_HTTP_TIMEOUT=300 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Dependencies first (from the committed lock file), so a code change doesn't reinstall them.
# The cache mount keeps downloaded wheels between builds, so a failed build doesn't start over.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Quieter MLflow client logs: the image has no Git (so no commit lookups) and no terminal
# (so no download progress bars).
ENV GIT_PYTHON_REFRESH=quiet \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false

COPY alembic.ini ./
COPY migrations ./migrations
COPY leadscore ./leadscore
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/artifacts /app/reports /app/data/raw \
    && chown -R app:app /app/artifacts /app/reports /app/data
USER app

EXPOSE 8000
CMD ["uvicorn", "leadscore.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
