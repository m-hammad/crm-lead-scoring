"""Cleaning, splitting, synthetic data and tenant simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from leadscore.data.clean import clean_leads, normalize_values, rename_raw_columns
from leadscore.data.schema import RAW_TO_SNAKE, SNAKE_COLUMNS, TARGET
from leadscore.data.split import assign_split, split_frame, split_of
from leadscore.data.synthetic import generate_leads
from leadscore.data.tenants import ALL_TENANTS, NEW_TENANT, assign_tenants


def test_select_placeholder_becomes_missing():
    frame = pd.DataFrame({"specialization": ["Select", " Finance Management ", None, ""]})
    cleaned = normalize_values(frame)
    assert cleaned["specialization"].isna().tolist() == [True, False, True, True]
    assert cleaned["specialization"].iloc[1] == "Finance Management"


def test_lead_source_spellings_are_merged():
    cleaned = normalize_values(pd.DataFrame({"lead_source": ["google", "Google", "Olark Chat"]}))
    assert cleaned["lead_source"].tolist() == ["Google", "Google", "Olark Chat"]


def test_impossible_numbers_become_missing():
    frame = pd.DataFrame({"total_visits": [3, -1, "abc"], "page_views_per_visit": [1.5, 2, -3]})
    cleaned = normalize_values(frame)
    assert cleaned["total_visits"].tolist()[0] == 3.0
    assert cleaned["total_visits"].iloc[1:].isna().all()
    assert np.isnan(cleaned["page_views_per_visit"].iloc[2])


def test_raw_headers_are_renamed_and_unknown_columns_dropped():
    raw = pd.DataFrame({"Lead Origin": ["API"], "Converted": [1], "Unrelated": [0]})
    renamed = rename_raw_columns(raw)
    assert list(renamed.columns) == ["lead_origin", "converted"]


def test_synthetic_data_has_the_raw_schema_and_is_reproducible():
    a, b = generate_leads(500, seed=3), generate_leads(500, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.columns) == set(RAW_TO_SNAKE)
    cleaned = clean_leads(a)
    assert set(cleaned.columns) == set(SNAKE_COLUMNS)
    assert set(cleaned[TARGET].unique()) == {0, 1}


def test_synthetic_conversion_rate_is_close_to_the_real_dataset():
    rate = clean_leads(generate_leads(9240, seed=42))[TARGET].mean()
    assert 0.35 < rate < 0.42  # the real Leads.csv converts at about 38.5%


def test_split_is_deterministic_and_about_60_20_20():
    keys = pd.Series([f"lead-{i}" for i in range(10_000)])
    first, second = assign_split(keys), assign_split(keys)
    assert first.equals(second)
    shares = first.value_counts(normalize=True)
    assert abs(shares["train"] - 0.6) < 0.02
    assert abs(shares["val"] - 0.2) < 0.02
    assert abs(shares["test"] - 0.2) < 0.02
    assert all(split_of(k) == s for k, s in zip(keys[:200], first[:200], strict=True))


def test_split_of_existing_leads_does_not_change_when_data_grows():
    old = pd.DataFrame({"external_id": [f"lead-{i}" for i in range(1000)], TARGET: 0})
    grown = pd.concat(
        [old, pd.DataFrame({"external_id": [f"new-{i}" for i in range(500)], TARGET: 0})]
    )
    _, _, old_test = split_frame(old, key="external_id")
    _, _, new_test = split_frame(grown, key="external_id")
    assert set(old_test["external_id"]) <= set(new_test["external_id"])


def test_tenants_are_assigned_reproducibly_with_a_small_new_tenant(leads_frame):
    first = assign_tenants(leads_frame, seed=42)
    assert first.equals(assign_tenants(leads_frame, seed=42))
    counts = first.value_counts()
    assert set(counts.index) == {t.slug for t in ALL_TENANTS}
    assert counts[NEW_TENANT.slug] == 150


def test_tenant_is_not_determined_by_lead_origin(leads_frame):
    # Regression test: tenant assignment once reused the generator's random stream, so every
    # origin ended up in exactly one tenant.
    tenants = assign_tenants(leads_frame, seed=42)
    per_origin = pd.crosstab(leads_frame["lead_origin"], tenants)
    common = per_origin[per_origin.sum(axis=1) >= 100]
    assert ((common > 0).sum(axis=1) >= 3).all()
