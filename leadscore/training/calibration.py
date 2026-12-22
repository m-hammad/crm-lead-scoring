"""Probability calibration (Platt scaling) and the decision whether to use it.

A score of 0.7 should mean "about 70% of leads like this convert". Platt scaling fits a
logistic curve on the validation set's raw scores. It's monotonic, so it never changes the
ranking (or capture@k); it only fixes what the numbers mean. Platt is used instead of
isotonic regression because some tenants have small validation sets, where isotonic overfits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    slope: float
    intercept: float

    @classmethod
    def fit(cls, raw: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        model = LogisticRegression(alpha=1e-6, max_iter=1000)  # (almost) no regularization
        model.fit(_logit(raw).reshape(-1, 1), np.asarray(y, dtype=int))
        return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))

    def transform(self, raw: np.ndarray) -> np.ndarray:
        z = self.slope * _logit(raw) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))


def choose_calibration(
    raw: np.ndarray, y: np.ndarray, seed: int, min_gain: float = 0.001
) -> tuple[PlattCalibrator | None, dict[str, float]]:
    """Decide on held-out data whether calibration helps, then fit it on all of it.

    The validation set is split in two: fit on one half, score the other, and swap. Judging
    the calibrator on rows it was fitted on would always make it look helpful.
    """
    raw = np.asarray(raw, dtype=float)
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng([seed, 0xCA1])
    half = rng.random(len(y)) < 0.5
    calibrated = np.empty_like(raw)
    for fit_mask, score_mask in ((half, ~half), (~half, half)):
        if len(np.unique(y[fit_mask])) < 2:
            return None, {"brier_raw": float(brier_score_loss(y, raw)), "used": 0.0}
        calibrated[score_mask] = PlattCalibrator.fit(raw[fit_mask], y[fit_mask]).transform(
            raw[score_mask]
        )
    brier_raw = float(brier_score_loss(y, raw))
    brier_cal = float(brier_score_loss(y, calibrated))
    use = brier_raw - brier_cal > min_gain
    info = {"brier_raw": brier_raw, "brier_calibrated_cv": brier_cal, "used": float(use)}
    return (PlattCalibrator.fit(raw, y) if use else None), info
