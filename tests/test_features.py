"""Preprocessing: the same code prepares training data and API inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from leadscore.features.pipeline import prepare_features, select_features
from leadscore.scoring import LEAD_FIELDS


def test_near_constant_and_empty_columns_are_not_used(splits):
    train = splits[0].copy()
    train["magazine"] = "No"
    train["newspaper"] = np.nan
    spec = select_features(train)
    assert "magazine" not in spec.columns
    assert "newspaper" not in spec.columns
    assert "lead_origin" in spec.columns


def test_only_known_lead_fields_can_be_features(trained):
    assert set(trained.bundle.spec.columns) <= set(LEAD_FIELDS)
    for leaky in ("tags", "lead_quality", "last_notable_activity", "last_activity"):
        assert leaky not in trained.bundle.spec.columns


def test_prepare_adds_missing_columns_and_cleans_values(trained):
    spec = trained.bundle.spec
    prepared = prepare_features(
        pd.DataFrame([{"lead_origin": "API", "lead_source": "google", "total_visits": "4"}]), spec
    )
    assert list(prepared.columns) == spec.columns
    assert prepared.loc[0, "lead_source"] == "Google"
    assert prepared.loc[0, "total_visits"] == 4.0
    assert pd.isna(prepared.loc[0, "specialization"])


def test_never_empty_training_columns_are_filled_with_a_typical_value(trained):
    bundle = trained.bundle
    assert "do_not_email" in bundle.spec.complete
    assert bundle.fill_values["do_not_email"] == "No"
    lead = {"lead_origin": "Landing Page Submission", "total_time_spent_on_website": 500}
    without = bundle.predict_proba(pd.DataFrame([lead]))[0]
    with_typical = bundle.predict_proba(pd.DataFrame([{**lead, "do_not_email": "No"}]))[0]
    assert without == pytest.approx(with_typical)


@pytest.mark.parametrize("kind_fixture", ["trained_logreg", "trained_lightgbm"])
def test_unseen_categories_and_empty_leads_can_be_scored(kind_fixture, request):
    bundle = request.getfixturevalue(kind_fixture).bundle
    frame = pd.DataFrame(
        [{"lead_origin": "A brand new channel", "city": "Atlantis"}, {}], columns=LEAD_FIELDS
    )
    probabilities = bundle.predict_proba(frame)
    assert np.all((probabilities > 0) & (probabilities < 1))


def test_feature_origins_map_every_model_column_to_an_input(trained):
    bundle = trained.bundle
    n_columns = (
        bundle.pipeline.named_steps["prep"].transform(bundle.reference_sample.head(2)).shape[1]
    )
    assert len(bundle.feature_origins) == n_columns
    assert set(bundle.feature_origins) <= set(bundle.spec.columns)
