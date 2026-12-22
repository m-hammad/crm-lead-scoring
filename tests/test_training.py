"""Model selection, score bands and the saved bundle."""

from __future__ import annotations

import numpy as np
import pytest

from leadscore.data.schema import TARGET
from leadscore.training.bundle import ModelBundle
from leadscore.training.train import perturb_training_data


def test_the_model_is_chosen_by_validation_capture(trained):
    candidates = {c.kind: c.validation for c in trained.candidates}
    assert set(candidates) == {"logreg", "lightgbm"}
    best = max(candidates, key=lambda k: (candidates[k]["capture_at_20"], candidates[k]["pr_auc"]))
    assert trained.bundle.kind == best
    assert trained.bundle.metrics["selected_by"].startswith("validation capture@20%")


def test_the_model_beats_random_ranking(trained):
    test = trained.bundle.metrics["test"]
    assert test["roc_auc"] > 0.7
    assert test["capture_at_20"] > 0.3  # random ranking would capture about 0.2


def test_bands_split_validation_leads_20_30_50(trained):
    bands = trained.bundle.bands(trained.validation_scores)
    shares = {b: bands.count(b) / len(bands) for b in ("hot", "warm", "cold")}
    assert shares["hot"] == pytest.approx(0.2, abs=0.02)
    assert shares["warm"] == pytest.approx(0.3, abs=0.02)
    assert trained.bundle.band_thresholds["hot"] > trained.bundle.band_thresholds["warm"]


def test_bundle_round_trips_through_disk(trained, tmp_path):
    path = tmp_path / "bundle.joblib"
    trained.bundle.save(path)
    loaded = ModelBundle.load(path)
    sample = trained.bundle.reference_sample.head(20)
    np.testing.assert_allclose(
        loaded.predict_proba_prepared(sample), trained.bundle.predict_proba_prepared(sample)
    )
    assert len(loaded.reference_sample) <= 2000


def test_loading_something_that_is_not_a_bundle_fails(tmp_path):
    import joblib

    path = tmp_path / "not-a-bundle.joblib"
    joblib.dump({"hello": "world"}, path)
    with pytest.raises(TypeError):
        ModelBundle.load(path)


def test_demo_perturbations_shrink_data_and_flip_labels(splits):
    train = splits[0]
    smaller = perturb_training_data(train, seed=1, train_fraction=0.25)
    assert len(smaller) == pytest.approx(len(train) * 0.25, abs=1)
    noisy = perturb_training_data(train, seed=1, label_noise=0.3)
    flipped = (noisy[TARGET] != train[TARGET]).mean()
    assert flipped == pytest.approx(0.3, abs=0.04)
    assert perturb_training_data(train, seed=1) is train
