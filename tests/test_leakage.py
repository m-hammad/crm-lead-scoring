"""The leakage audit excludes post-outcome columns and flags suspicious ones."""

from __future__ import annotations

from leadscore.data.leakage import audit_columns


def _decisions(frame):
    return {a.column: a for a in audit_columns(frame, seed=0)}


def test_known_leaky_columns_are_excluded(splits):
    train, _, _ = splits
    audits = _decisions(train)
    for column in ("tags", "lead_quality", "last_notable_activity", "asym_activity_index"):
        assert audits[column].decision == "exclude"
        assert audits[column].reason.startswith("Leakage:")


def test_identifiers_are_excluded(splits):
    audits = _decisions(splits[0])
    assert audits["prospect_id"].decision == "exclude"
    assert audits["lead_number"].decision == "exclude"


def test_a_column_that_predicts_the_outcome_alone_is_flagged_for_review(splits):
    train = splits[0].copy()
    # Simulate a column filled in after the sale ("city" now says whether it converted).
    train["city"] = train["converted"].map({1: "Closed won", 0: "Lost"})
    audit = _decisions(train)["city"]
    assert audit.decision == "review"
    assert audit.single_feature_auc > 0.95


def test_near_constant_columns_are_excluded(splits):
    train = splits[0].copy()
    train["magazine"] = "No"
    assert _decisions(train)["magazine"].decision == "exclude"


def test_ordinary_columns_are_kept(splits):
    audits = _decisions(splits[0])
    for column in ("lead_origin", "lead_source", "total_time_spent_on_website"):
        assert audits[column].decision == "keep"
