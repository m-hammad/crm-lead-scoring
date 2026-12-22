"""Train candidate models for one scope (the global model or one tenant) and pick the best.

The same function serves Phase 1 (one company), Phase 2 (per tenant) and Phase 4 (retraining
a challenger), so every model in the system is built and selected the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leadscore.config import Settings
from leadscore.data.schema import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TARGET
from leadscore.features.pipeline import (
    MODEL_KINDS,
    build_pipeline,
    feature_origins,
    fill_values,
    prepare_features,
    select_features,
)
from leadscore.training.bundle import ModelBundle
from leadscore.training.calibration import choose_calibration
from leadscore.training.metrics import evaluate

REFERENCE_SAMPLE_SIZE = 2000


@dataclass
class Candidate:
    kind: str
    validation: dict
    calibration: dict


@dataclass
class TrainResult:
    bundle: ModelBundle
    candidates: list[Candidate]
    validation_scores: np.ndarray
    test_scores: np.ndarray | None


def perturb_training_data(
    train: pd.DataFrame, seed: int, train_fraction: float = 1.0, label_noise: float = 0.0
) -> pd.DataFrame:
    """Used only by the promotion demo: simulate a model trained on less data, or on labels
    corrupted by a broken upstream pipeline."""
    out = train
    if train_fraction < 1.0:
        out = out.sample(frac=train_fraction, random_state=seed)
    if label_noise > 0.0:
        out = out.copy()
        rng = np.random.default_rng([seed, 0xBAD])
        flip = rng.random(len(out)) < label_noise
        out.loc[flip, TARGET] = 1 - out.loc[flip, TARGET]
    return out


def train_scope(
    scope: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame | None,
    data_source: str,
    settings: Settings,
    kinds: tuple[str, ...] = MODEL_KINDS,
    train_fraction: float = 1.0,
    label_noise: float = 0.0,
) -> TrainResult:
    seed = settings.random_seed
    train = perturb_training_data(train, seed, train_fraction, label_noise)
    spec = select_features(train)
    x_train, y_train = prepare_features(train, spec), train[TARGET].to_numpy(dtype=int)
    x_val, y_val = prepare_features(val, spec), val[TARGET].to_numpy(dtype=int)

    fitted = {}
    candidates: list[Candidate] = []
    for kind in kinds:
        pipeline = build_pipeline(spec, kind, seed).fit(x_train, y_train)
        raw_val = pipeline.predict_proba(x_val)[:, 1]
        calibrator, calibration_info = choose_calibration(raw_val, y_val, seed)
        p_val = calibrator.transform(raw_val) if calibrator else raw_val
        fitted[kind] = (pipeline, calibrator, p_val)
        candidates.append(Candidate(kind, evaluate(y_val, p_val), calibration_info))

    # Pick by the business metric; PR-AUC breaks ties.
    best = max(candidates, key=lambda c: (c.validation["capture_at_20"], c.validation["pr_auc"]))
    pipeline, calibrator, p_val = fitted[best.kind]
    preprocessor = pipeline.named_steps["prep"]

    hot = float(np.quantile(p_val, 1 - settings.band_hot_share))
    warm = float(np.quantile(p_val, 1 - settings.band_hot_share - settings.band_warm_share))
    percentiles = {
        col: np.nanpercentile(x_train[col].to_numpy(dtype=float), np.arange(101)).tolist()
        for col in spec.numeric
        if x_train[col].notna().any()
    }
    bundle = ModelBundle(
        scope=scope,
        kind=best.kind,
        pipeline=pipeline,
        spec=spec,
        calibrator=calibrator,
        band_thresholds={"hot": hot, "warm": warm},
        numeric_percentiles=percentiles,
        feature_origins=feature_origins(preprocessor, spec),
        transformed_mean=(
            np.asarray(preprocessor.transform(x_train), dtype=float).mean(axis=0)
            if best.kind == "logreg"
            else None
        ),
        reference_sample=x_train.sample(
            n=min(REFERENCE_SAMPLE_SIZE, len(x_train)), random_state=seed
        ).reset_index(drop=True),
        fill_values=fill_values(x_train, spec),
        data_source=data_source,
        n_train=len(x_train),
        notes={"train_fraction": train_fraction, "label_noise": label_noise},
    )

    test_scores = None
    test_metrics = None
    if test is not None and len(test) and test[TARGET].nunique() == 2:
        test_scores = bundle.predict_proba(test)
        test_metrics = evaluate(test[TARGET], test_scores)
    bundle.metrics = {
        "selected_by": "validation capture@20%, then PR-AUC",
        "validation": best.validation,
        "test": test_metrics,
        "candidates": {
            c.kind: {"validation": c.validation, "calibration": c.calibration} for c in candidates
        },
    }
    return TrainResult(bundle, candidates, p_val, test_scores)


def leakage_impact(train: pd.DataFrame, val: pd.DataFrame, seed: int) -> dict:
    """Train the same model with and without the leaky columns and compare on validation."""
    honest = select_features(train)
    with_leaky = select_features(
        train, numeric=list(NUMERIC_COLUMNS), categorical=list(CATEGORICAL_COLUMNS)
    )
    results = {}
    for name, spec in (("with_leaky", with_leaky), ("without_leaky", honest)):
        pipeline = build_pipeline(spec, "lightgbm", seed).fit(
            prepare_features(train, spec), train[TARGET].to_numpy(dtype=int)
        )
        scores = pipeline.predict_proba(prepare_features(val, spec))[:, 1]
        metrics = evaluate(val[TARGET], scores)
        results[name] = {
            "roc_auc": metrics["roc_auc"],
            "capture_at_20": metrics["capture_at_20"],
            "features": spec.columns,
        }
    return results
