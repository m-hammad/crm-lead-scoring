-- Runs once, when the PostgreSQL volume is first created.
-- MLflow keeps its tracking data and model registry in its own database.
CREATE DATABASE mlflow;
