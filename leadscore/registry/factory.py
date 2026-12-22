"""Pick the model store from settings."""

from __future__ import annotations

from leadscore.config import Settings
from leadscore.registry.base import ModelStore


def make_store(settings: Settings) -> ModelStore:
    if settings.model_store == "mlflow":
        if not settings.mlflow_tracking_uri:
            raise ValueError("MODEL_STORE=mlflow needs MLFLOW_TRACKING_URI")
        from leadscore.registry.mlflow_store import MlflowModelStore  # heavy import, load lazily

        return MlflowModelStore(
            settings.mlflow_tracking_uri,
            settings.mlflow_experiment,
            settings.artifacts_dir / "mlflow-cache",
        )
    from leadscore.registry.local import LocalModelStore

    return LocalModelStore(settings.artifacts_dir / "models")
