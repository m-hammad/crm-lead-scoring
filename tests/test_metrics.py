"""Business metric, standard metrics and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from leadscore.training.calibration import choose_calibration
from leadscore.training.metrics import capture_at, evaluate


def test_capture_counts_conversions_in_the_top_share():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    # Top 20% = the two highest scores: one of the three conversions.
    assert capture_at(y, scores, 0.2) == pytest.approx(1 / 3)
    assert capture_at(y, scores, 0.3) == pytest.approx(2 / 3)


def test_perfect_ranking_reaches_the_ceiling():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.4).astype(int)
    assert capture_at(y, y + rng.random(1000) * 0.1, 0.2) == pytest.approx(0.2 * 1000 / y.sum())
    assert evaluate(y, y * 0.9 + 0.05)["capture_ceiling_at_20"] == pytest.approx(
        min(1.0, 0.2 / y.mean())
    )


def test_random_ranking_captures_about_its_share():
    rng = np.random.default_rng(1)
    y = (rng.random(20_000) < 0.4).astype(int)
    assert capture_at(y, rng.random(20_000), 0.2) == pytest.approx(0.2, abs=0.02)


def test_evaluate_returns_every_reported_metric():
    rng = np.random.default_rng(2)
    y = (rng.random(500) < 0.4).astype(int)
    metrics = evaluate(y, np.clip(y * 0.6 + rng.random(500) * 0.4, 0, 1))
    for key in (
        "roc_auc",
        "pr_auc",
        "brier",
        "log_loss",
        "capture_at_10",
        "capture_at_20",
        "capture_at_30",
        "capture_ceiling_at_20",
        "lift_at_20",
        "base_rate",
        "n",
    ):
        assert key in metrics
    assert metrics["lift_at_20"] == pytest.approx(metrics["capture_at_20"] / 0.2)


def test_calibration_is_skipped_when_scores_are_already_calibrated():
    rng = np.random.default_rng(3)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(int)
    calibrator, info = choose_calibration(p, y, seed=0)
    assert calibrator is None
    assert info["used"] == 0.0


def test_calibration_is_used_when_it_clearly_helps():
    rng = np.random.default_rng(4)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(int)
    overconfident = p**4  # far too low for most leads
    calibrator, info = choose_calibration(overconfident, y, seed=0)
    assert calibrator is not None
    assert info["used"] == 1.0
    assert np.mean((calibrator.transform(overconfident) - y) ** 2) < np.mean(
        (overconfident - y) ** 2
    )
