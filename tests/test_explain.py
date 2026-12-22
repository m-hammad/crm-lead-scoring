"""Explanations: SHAP contributions that add up, and sentences a sales rep can read."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from leadscore.explain.explainer import WEBSITE, contributions, describe, top_reasons
from leadscore.scoring import LEAD_FIELDS

SENTENCE = re.compile(r"^[A-Z].+, which (raises|lowers) the score\.$")


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


@pytest.mark.parametrize("kind_fixture", ["trained_logreg", "trained_lightgbm"])
def test_contributions_add_up_to_the_model_output(kind_fixture, request):
    bundle = request.getfixturevalue(kind_fixture).bundle
    prepared = bundle.reference_sample.head(50)
    totals, base = contributions(bundle, prepared)
    raw = bundle.raw_proba_prepared(prepared)
    np.testing.assert_allclose(totals.sum(axis=1) + base, _logit(raw), atol=1e-6)


@pytest.mark.parametrize("kind_fixture", ["trained_logreg", "trained_lightgbm"])
def test_scoring_transforms_once_with_the_same_result(kind_fixture, request, splits):
    """score_records reuses one preprocessed matrix for the probability and the reasons; the
    result must equal the two separate paths (pipeline.predict_proba and top_reasons)."""
    from leadscore.scoring import clean_attributes, score_records

    bundle = request.getfixturevalue(kind_fixture).bundle
    records = [clean_attributes(r) for r in splits[2].head(40).to_dict(orient="records")]
    scored = score_records(bundle, records)

    prepared = bundle.prepare(pd.DataFrame.from_records(records, columns=LEAD_FIELDS))
    np.testing.assert_allclose(
        [s.probability for s in scored], bundle.predict_proba_prepared(prepared), rtol=1e-12
    )
    assert [s.reasons for s in scored] == top_reasons(bundle, prepared)


def test_three_reasons_ordered_by_strength_written_as_sentences(trained):
    bundle = trained.bundle
    prepared = bundle.reference_sample.head(30)
    for reasons in top_reasons(bundle, prepared):
        assert 1 <= len(reasons) <= 3
        strengths = [abs(r["contribution"]) for r in reasons]
        assert strengths == sorted(strengths, reverse=True)
        for reason in reasons:
            assert SENTENCE.match(reason["text"]), reason["text"]
            assert reason["direction"] == ("raises" if reason["contribution"] > 0 else "lowers")
            assert "_" not in reason["text"].split(",")[0]  # no raw column names


def test_website_columns_are_explained_as_one_reason(trained):
    bundle = trained.bundle
    lead = pd.DataFrame(
        [
            {
                "lead_origin": "Landing Page Submission",
                "total_visits": 0,
                "total_time_spent_on_website": 0,
                "page_views_per_visit": 0,
            }
        ],
        columns=LEAD_FIELDS,
    )
    reasons = top_reasons(bundle, bundle.prepare(lead), k=len(bundle.spec.columns))[0]
    features = [r["feature"] for r in reasons]
    assert "total_visits" not in features
    assert "page_views_per_visit" not in features
    website = [r for r in reasons if r["feature"] == WEBSITE]
    assert len(website) == 1
    assert website[0]["text"].startswith("The lead hasn't spent time on the website")


def _row(bundle, **values) -> pd.Series:
    return bundle.prepare(pd.DataFrame([values], columns=LEAD_FIELDS)).iloc[0]


def test_wording_for_categories_missing_values_and_yes_no(trained):
    bundle = trained.bundle
    row = _row(bundle, lead_origin="API", do_not_email="Yes")
    assert describe(bundle, "lead_origin", row) == "Came in through “API”"
    assert describe(bundle, "current_occupation", row) == "Occupation is unknown"
    assert describe(bundle, "do_not_email", row) == "The lead opted out of email"


def test_wording_when_a_field_the_model_always_had_is_missing(trained):
    bundle = trained.bundle
    row = _row(bundle, lead_origin="API")
    assert describe(bundle, "do_not_email", row) == (
        "Email opt-out wasn't provided, so the model assumed “No”"
    )


def test_wording_for_time_on_the_website(trained):
    bundle = trained.bundle
    high = float(np.percentile(bundle.numeric_percentiles["total_time_spent_on_website"], 99))
    assert describe(
        bundle, WEBSITE, _row(bundle, total_time_spent_on_website=high, total_visits=5)
    ) == ("Spent more time on the website than 90% of leads")
    assert describe(
        bundle, WEBSITE, _row(bundle, total_time_spent_on_website=0, total_visits=0)
    ) == ("The lead hasn't spent time on the website")
