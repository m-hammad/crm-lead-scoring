# MLflow tracking server and model registry: the official MLflow image, at the same version as
# the Python client (mlflow-skinny in pyproject.toml). It has no PostgreSQL driver for the
# backend store, so add the one the app uses (psycopg 3, same pin as uv.lock). The backend
# store URI names it explicitly: postgresql+psycopg://
FROM ghcr.io/mlflow/mlflow:v3.18.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    HOME=/home/mlflow
RUN pip install --no-cache-dir --disable-pip-version-check "psycopg[binary]==3.3.10"

# Run as an unprivileged user. The image has no useradd, so use a numeric id.
RUN mkdir -p /mlartifacts /home/mlflow && chown 10001:10001 /mlartifacts /home/mlflow
USER 10001

EXPOSE 5000
