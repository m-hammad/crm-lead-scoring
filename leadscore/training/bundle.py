"""The saved model: pipeline, calibration and everything needed to explain and monitor it.

One object is saved and loaded as a unit, so a model version can never be paired with the
wrong preprocessing, band cut-offs or drift reference data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from leadscore.features.pipeline import FeatureSpec, prepare_features
from leadscore.training.calibration import PlattCalibrator


@dataclass
class ModelBundle:
    scope: str  # "global" or a tenant slug
    kind: str  # "logreg" or "lightgbm"
    pipeline: Pipeline
    spec: FeatureSpec
    calibrator: PlattCalibrator | None
    band_thresholds: dict[str, float]  # probability cut-offs for "hot" and "warm"
    numeric_percentiles: dict[str, list[float]]  # 0..100th percentiles from training data
    feature_origins: list[str]  # input feature for each preprocessed column
    transformed_mean: np.ndarray | None  # logistic regression only: mean preprocessed row
    reference_sample: pd.DataFrame  # training inputs used as the drift reference
    metrics: dict = field(default_factory=dict)
    # Values the pipeline fills in when a never-empty column is missing (for explanations).
    fill_values: dict = field(default_factory=dict)
    data_source: str = "unknown"
    n_train: int = 0
    trained_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: str = "unregistered"
    notes: dict = field(default_factory=dict)

    # --- Scoring ---------------------------------------------------------------------------------
    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        return prepare_features(frame, self.spec)

    def raw_proba_prepared(self, prepared: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(prepared)[:, 1]

    def predict_proba_prepared(self, prepared: pd.DataFrame) -> np.ndarray:
        raw = self.raw_proba_prepared(prepared)
        return self.calibrator.transform(raw) if self.calibrator else raw

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba_prepared(self.prepare(frame))

    # Scoring computes the probability and the explanation from the same model input, so it
    # runs the preprocessing step once and passes the result to both (see scoring.py).
    def transform(self, prepared: pd.DataFrame) -> np.ndarray:
        """The model's input matrix: the pipeline's preprocessing step on its own."""
        return np.asarray(self.pipeline.named_steps["prep"].transform(prepared), dtype=float)

    def predict_proba_transformed(self, transformed: np.ndarray) -> np.ndarray:
        """Same result as predict_proba_prepared, for the output of transform()."""
        raw = self.pipeline.named_steps["clf"].predict_proba(transformed)[:, 1]
        return self.calibrator.transform(raw) if self.calibrator else raw

    def band(self, probability: float) -> str:
        if probability >= self.band_thresholds["hot"]:
            return "hot"
        if probability >= self.band_thresholds["warm"]:
            return "warm"
        return "cold"

    def bands(self, probabilities: np.ndarray) -> list[str]:
        return [self.band(float(p)) for p in probabilities]

    # --- Metadata and persistence ----------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "scope": self.scope,
            "kind": self.kind,
            "version": self.version,
            "data_source": self.data_source,
            "n_train": self.n_train,
            "trained_at": self.trained_at,
            "band_thresholds": self.band_thresholds,
            "features": self.spec.columns,
            "calibrated": self.calibrator is not None,
            "metrics": self.metrics,
            "notes": self.notes,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> ModelBundle:
        # joblib uses pickle: only ever load bundles from our own model store.
        bundle = joblib.load(path)
        if not isinstance(bundle, ModelBundle):
            raise TypeError(f"{path} does not contain a ModelBundle")
        return bundle
