"""MLflow-backed model store.

Each scope is a registered model named "leadscore-<scope>". Training runs log parameters and
metrics; the model is logged as an MLflow pyfunc whose artifact is our ModelBundle, so the
MLflow UI shows every version, its metrics and which one is the champion (via aliases, which
replaced the deprecated "stages").
"""

from __future__ import annotations

import os

# Must be set before MLflow is imported: it silences a coding-assistant hint MLflow prints.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import math  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import ModelSignature  # noqa: E402
from mlflow.types import ColSpec, Schema, TensorSpec  # noqa: E402

from leadscore.registry.base import ModelStore  # noqa: E402
from leadscore.training.bundle import ModelBundle  # noqa: E402

PYFUNC_CODE = Path(__file__).with_name("pyfunc_model.py")
# MLflow's answers for "this model or alias doesn't exist". Anything else (e.g. the server is
# down) is raised, so the API keeps serving its cached model instead of thinking there is none.
NOT_FOUND = {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}


def _flat_metrics(bundle: ModelBundle) -> dict[str, float]:
    flat: dict[str, float] = {}
    for split in ("validation", "test"):
        for key, value in (bundle.metrics.get(split) or {}).items():
            if isinstance(value, (int, float)) and not math.isnan(float(value)):
                flat[f"{split}_{key}"] = float(value)
    return flat


def _signature(bundle: ModelBundle) -> ModelSignature:
    """Inputs: the model's features, all optional (missing values are allowed).
    Output: one conversion probability per lead."""
    columns = [ColSpec("double", c, required=False) for c in bundle.spec.numeric]
    columns += [ColSpec("string", c, required=False) for c in bundle.spec.categorical]
    return ModelSignature(
        inputs=Schema(columns), outputs=Schema([TensorSpec(np.dtype("float64"), (-1,))])
    )


class MlflowModelStore(ModelStore):
    def __init__(self, tracking_uri: str, experiment: str, cache_dir: Path):
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.cache_dir = Path(cache_dir)
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)

    @staticmethod
    def model_name(scope: str) -> str:
        return f"leadscore-{scope}"

    def register(self, bundle: ModelBundle) -> str:
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment)
        with mlflow.start_run(run_name=f"{bundle.scope}-{bundle.kind}"):
            mlflow.set_tags(
                {
                    "scope": bundle.scope,
                    "kind": bundle.kind,
                    "data_source": bundle.data_source,
                    "train_fraction": str(bundle.notes.get("train_fraction", 1.0)),
                    "label_noise": str(bundle.notes.get("label_noise", 0.0)),
                }
            )
            mlflow.log_params(
                {
                    "kind": bundle.kind,
                    "n_train": bundle.n_train,
                    "n_features": len(bundle.spec.columns),
                    "calibrated": bundle.calibrator is not None,
                    "band_hot_threshold": round(bundle.band_thresholds["hot"], 6),
                    "band_warm_threshold": round(bundle.band_thresholds["warm"], 6),
                }
            )
            mlflow.log_metrics(_flat_metrics(bundle))
            with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
                # No input example on purpose: it would copy real lead rows into MLflow. The
                # signature above is given explicitly instead.
                warnings.filterwarnings("ignore", message=".*input example was not provided.*")
                path = Path(tmp) / "bundle.joblib"
                bundle.save(path)
                info = mlflow.pyfunc.log_model(
                    name="model",
                    python_model=str(PYFUNC_CODE),
                    artifacts={"bundle": str(path)},
                    signature=_signature(bundle),
                    # Explicit requirements: skips slow environment inference on every log.
                    pip_requirements=["scikit-learn", "lightgbm", "pandas", "numpy", "joblib"],
                    registered_model_name=self.model_name(bundle.scope),
                )
        version = str(info.registered_model_version)
        bundle.version = version
        return version

    def set_alias(self, scope: str, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.model_name(scope), alias, version)

    def get_alias(self, scope: str, alias: str) -> str | None:
        try:
            return str(
                self.client.get_model_version_by_alias(self.model_name(scope), alias).version
            )
        except MlflowException as exc:
            if exc.error_code in NOT_FOUND:
                return None
            raise

    def versions(self, scope: str) -> list[str]:
        try:
            found = self.client.search_model_versions(f"name='{self.model_name(scope)}'")
        except MlflowException as exc:
            if exc.error_code in NOT_FOUND:
                return []
            raise
        return sorted((str(v.version) for v in found), key=int)

    def load(self, scope: str, version: str) -> ModelBundle:
        # The run id is part of the cache key: if the MLflow database is reset, "version 1"
        # can be a different model, and a stale cached file must not be used.
        run_id = self.client.get_model_version(self.model_name(scope), version).run_id
        cached = self.cache_dir / scope / f"v{version}-{run_id}" / "bundle.joblib"
        if not cached.exists():
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(
                    mlflow.artifacts.download_artifacts(
                        artifact_uri=f"models:/{self.model_name(scope)}/{version}",
                        dst_path=tmp,
                        tracking_uri=self.tracking_uri,
                    )
                )
                source = next(local.rglob("bundle.joblib"))
                cached.parent.mkdir(parents=True, exist_ok=True)
                partial = cached.with_suffix(".part")
                shutil.copyfile(source, partial)
                partial.replace(cached)  # never leave a half-written file in the cache
        bundle = ModelBundle.load(cached)
        bundle.version = version
        return bundle
