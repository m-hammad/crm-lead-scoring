"""Synthetic leads with the same columns and quirks as the Kaggle Leads.csv file.

Used for tests, CI and demos when the real file isn't available. It deliberately copies the
problems of the real data:
- "Select" placeholders meaning "nothing chosen";
- missing values that cluster together (occupation and "what matters most");
- near-constant yes/no columns;
- mixed spellings ("Google" vs "google");
- *leaky* columns (tags, lead quality, last activity, ...) generated from the outcome, so the
  leakage audit has something real to catch.

The marginal distributions are approximations, not copies of the real data. Numbers produced
from synthetic data are always labelled "synthetic" in reports.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from leadscore.data.schema import RAW_COLUMNS


@dataclass(frozen=True)
class DriftSpec:
    """Changes to the generating process, used to simulate data drift."""

    origin_weights: dict[str, float] | None = None
    source_weights: dict[str, float] | None = None
    time_multiplier: float = 1.0
    visits_multiplier: float = 1.0
    # How much website engagement still predicts conversion (1 = as in training). Lowering it
    # simulates "concept drift": the inputs look similar but mean something different.
    engagement_effect: float = 1.0


ORIGINS = {
    "Landing Page Submission": 0.53,
    "API": 0.39,
    "Lead Add Form": 0.075,
    "Lead Import": 0.006,
    "Quick Add Form": 0.001,
}
SOURCES_BY_ORIGIN = {
    "Landing Page Submission": {
        "Google": 0.40,
        "Direct Traffic": 0.45,
        "Organic Search": 0.10,
        "Referral Sites": 0.03,
        "Facebook": 0.005,
        "bing": 0.005,
        "Pay per Click Ads": 0.003,
        "google": 0.007,
    },
    "API": {
        "Olark Chat": 0.47,
        "Google": 0.27,
        "Organic Search": 0.17,
        "Direct Traffic": 0.06,
        "Referral Sites": 0.02,
        "Facebook": 0.01,
    },
    "Lead Add Form": {
        "Reference": 0.75,
        "Welingak Website": 0.20,
        "Click2call": 0.01,
        "Social Media": 0.01,
        "Live Chat": 0.01,
        "Direct Traffic": 0.02,
    },
    "Lead Import": {"Facebook": 0.95, "Google": 0.05},
    "Quick Add Form": {"Direct Traffic": 1.0},
}
COUNTRIES = {
    "India": 0.70,
    None: 0.266,
    "United States": 0.0075,
    "United Arab Emirates": 0.0058,
    "Singapore": 0.0026,
    "Saudi Arabia": 0.0022,
    "United Kingdom": 0.0016,
    "Australia": 0.0014,
    "Qatar": 0.001,
    "Bahrain": 0.0008,
    "Hong Kong": 0.0007,
    "Oman": 0.0006,
}
SPECIALIZATIONS = {
    "Select": 0.21,
    None: 0.156,
    "Finance Management": 0.106,
    "Human Resource Management": 0.092,
    "Marketing Management": 0.091,
    "Operations Management": 0.054,
    "Business Administration": 0.044,
    "IT Projects Management": 0.04,
    "Supply Chain Management": 0.038,
    "Banking, Investment And Insurance": 0.037,
    "Travel and Tourism": 0.022,
    "Media and Advertising": 0.022,
    "International Business": 0.019,
    "Healthcare Management": 0.017,
    "Hospitality Management": 0.012,
    "E-COMMERCE": 0.012,
    "Retail Management": 0.011,
    "Rural and Agribusiness": 0.008,
    "E-Business": 0.006,
    "Services Excellence": 0.004,
}
HEARD_ABOUT = {
    "Select": 0.546,
    None: 0.239,
    "Online Search": 0.087,
    "Word Of Mouth": 0.038,
    "Student of SomeSchool": 0.034,
    "Other": 0.02,
    "Multiple Sources": 0.017,
    "Advertisements": 0.008,
    "Social Media": 0.007,
    "Email": 0.003,
    "SMS": 0.002,
}
OCCUPATIONS = {
    None: 0.291,
    "Unemployed": 0.606,
    "Working Professional": 0.076,
    "Student": 0.023,
    "Other": 0.002,
    "Housewife": 0.001,
    "Businessman": 0.001,
}
CITIES = {
    "Select": 0.243,
    None: 0.153,
    "Mumbai": 0.349,
    "Thane & Outskirts": 0.081,
    "Other Cities": 0.074,
    "Other Cities of Maharashtra": 0.049,
    "Other Metro Cities": 0.041,
    "Tier II Cities": 0.008,
}

# Effects on the log-odds of converting. Only "honest" features (known when a lead arrives)
# drive the outcome; leaky columns are generated *from* the outcome afterwards.
ORIGIN_EFFECT = {
    "Landing Page Submission": 0.0,
    "API": -0.15,
    "Lead Add Form": 2.0,
    "Lead Import": -0.5,
    "Quick Add Form": 0.5,
}
SOURCE_EFFECT = {
    "Google": 0.1,
    "google": 0.1,
    "Direct Traffic": -0.15,
    "Olark Chat": -0.4,
    "Organic Search": 0.0,
    "Reference": 1.2,
    "Welingak Website": 2.5,
    "Referral Sites": -0.3,
    "Facebook": -0.4,
}
OCCUPATION_EFFECT = {
    "Unemployed": 0.0,
    "Working Professional": 2.2,
    "Student": 0.1,
    "Other": 0.3,
    "Housewife": 2.0,
    "Businessman": 0.6,
}

TARGET_BASE_RATE = 0.385


def _choice(rng: np.random.Generator, options: dict, n: int) -> np.ndarray:
    keys = list(options)
    probs = np.array([options[k] for k in keys], dtype=float)
    probs /= probs.sum()
    idx = rng.choice(len(keys), size=n, p=probs)
    return np.array(keys, dtype=object)[idx]


def _choice_by_group(
    rng: np.random.Generator, groups: np.ndarray, table: dict[str, dict], default: dict
) -> np.ndarray:
    out = np.empty(len(groups), dtype=object)
    for group in pd.unique(groups):
        mask = groups == group
        out[mask] = _choice(rng, table.get(group, default), int(mask.sum()))
    return out


def _yes(rng: np.random.Generator, p: float, n: int) -> np.ndarray:
    return np.where(rng.random(n) < p, "Yes", "No").astype(object)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _intercept_for_rate(logits: np.ndarray, target: float) -> float:
    """Find the constant shift that makes the mean conversion probability hit `target`."""
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logits + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_leads(n: int = 9240, seed: int = 42, drift: DriftSpec | None = None) -> pd.DataFrame:
    """Return `n` synthetic leads with exactly the raw Leads.csv columns."""
    drift = drift or DriftSpec()
    rng = np.random.default_rng(seed)

    origin = _choice(rng, drift.origin_weights or ORIGINS, n)
    if drift.source_weights:
        source = _choice(rng, drift.source_weights, n)
    else:
        source = _choice_by_group(rng, origin, SOURCES_BY_ORIGIN, {"Direct Traffic": 1.0})

    # Website behaviour: form-based origins rarely visit the site before converting to a lead.
    zero_visit_p = np.select(
        [origin == "Lead Add Form", (origin == "API") & (source == "Olark Chat"), origin == "API"],
        [0.97, 0.6, 0.05],
        default=0.02,
    )
    zero_visits = rng.random(n) < zero_visit_p
    visits = (1 + rng.negative_binomial(2, 0.4, n)).astype(float) * drift.visits_multiplier
    visits = np.round(visits)
    outliers = rng.random(n) < 0.002
    visits[outliers] = rng.integers(30, 252, int(outliers.sum()))
    visits[zero_visits] = 0.0

    time_on_site = rng.lognormal(mean=6.0, sigma=0.9, size=n) * drift.time_multiplier
    time_on_site = np.clip(np.round(time_on_site), 1, 2272 * max(1.0, drift.time_multiplier))
    time_on_site[zero_visits] = 0.0

    page_views = np.round(1 + rng.gamma(2.0, 0.8, n), 2)
    page_views = np.clip(page_views, 1, 55)
    page_views[zero_visits] = 0.0

    occupation = _choice(rng, OCCUPATIONS, n)
    occupation_missing = pd.isna(occupation)
    what_matters = np.where(
        occupation_missing & (rng.random(n) < 0.98),
        None,
        _choice(
            rng,
            {"Better Career Prospects": 0.998, "Flexibility & Convenience": 0.001, "Other": 0.001},
            n,
        ),
    ).astype(object)

    country = _choice(rng, COUNTRIES, n)
    form_origin = np.isin(origin, ["Lead Add Form", "Lead Import"])
    country[form_origin & (rng.random(n) < 0.6)] = None
    specialization = _choice(rng, SPECIALIZATIONS, n)
    heard = _choice(rng, HEARD_ABOUT, n)
    city = _choice(rng, CITIES, n)
    do_not_email = _yes(rng, 0.079, n)
    do_not_call = _yes(rng, 0.0002, n)
    free_guide = np.where(
        origin == "Landing Page Submission", _yes(rng, 0.5, n), _yes(rng, 0.05, n)
    ).astype(object)

    # --- Outcome, from honest features only -------------------------------------------------
    # Engagement only matters for leads who visited the site; form leads usually never do.
    visited = ~zero_visits
    log_time = np.log1p(time_on_site)
    log_visits = np.log1p(visits)
    time_z = (log_time - log_time[visited].mean()) / (log_time[visited].std() + 1e-9)
    visits_z = (log_visits - log_visits[visited].mean()) / (log_visits[visited].std() + 1e-9)
    engagement = np.where(visited, drift.engagement_effect * (1.1 * time_z + 0.15 * visits_z), -0.6)
    logits = (
        np.array([ORIGIN_EFFECT.get(o, 0.0) for o in origin], dtype=float)
        + np.array([SOURCE_EFFECT.get(s, 0.0) for s in source], dtype=float)
        + np.array([OCCUPATION_EFFECT.get(o, -1.2) for o in occupation], dtype=float)
        + np.where(do_not_email == "Yes", -1.0, 0.0)
        + engagement
        + np.where(pd.isna(what_matters), -0.3, 0.0)
        + np.where(np.isin(specialization, ["Select", None]), -0.3, 0.0)
        + rng.normal(0.0, 0.8, n)
    )
    # Solve the intercept so the overall conversion rate is ~38.5%, close to the real file.
    shift = _intercept_for_rate(logits, TARGET_BASE_RATE)
    converted = (rng.random(n) < _sigmoid(logits + shift)).astype(int)
    won = converted == 1

    # --- Leaky columns: generated from the outcome -------------------------------------------
    tags = np.where(
        won,
        _choice(
            rng,
            {
                "Will revert after reading the email": 0.70,
                "Closed by sales team": 0.12,
                None: 0.15,
                "Busy": 0.03,
            },
            n,
        ),
        _choice(
            rng,
            {
                "Ringing": 0.20,
                "Interested in other courses": 0.10,
                "Already a student": 0.08,
                "switched off": 0.04,
                "Lost to another provider": 0.03,
                "Not doing further education": 0.03,
                "Will revert after reading the email": 0.05,
                None: 0.47,
            },
            n,
        ),
    ).astype(object)
    lead_quality = np.where(
        won,
        _choice(
            rng,
            {
                None: 0.35,
                "High in Relevance": 0.15,
                "Might be": 0.35,
                "Not Sure": 0.12,
                "Low in Relevance": 0.03,
            },
            n,
        ),
        _choice(
            rng,
            {
                None: 0.60,
                "Might be": 0.12,
                "Not Sure": 0.12,
                "Worst": 0.08,
                "Low in Relevance": 0.07,
                "High in Relevance": 0.01,
            },
            n,
        ),
    ).astype(object)
    last_activity = np.where(
        won,
        _choice(
            rng,
            {
                "SMS Sent": 0.45,
                "Email Opened": 0.35,
                "Page Visited on Website": 0.06,
                "Olark Chat Conversation": 0.03,
                "Converted to Lead": 0.02,
                "Email Link Clicked": 0.03,
                "Had a Phone Conversation": 0.02,
                "Form Submitted on Website": 0.02,
                "Unreachable": 0.01,
                "Email Bounced": 0.01,
            },
            n,
        ),
        _choice(
            rng,
            {
                "Email Opened": 0.37,
                "SMS Sent": 0.12,
                "Olark Chat Conversation": 0.14,
                "Page Visited on Website": 0.07,
                "Converted to Lead": 0.06,
                "Email Bounced": 0.05,
                "Email Link Clicked": 0.03,
                "Form Submitted on Website": 0.01,
                "Unreachable": 0.01,
                "Unsubscribed": 0.01,
                None: 0.01,
            },
            n,
        ),
    ).astype(object)
    notable = last_activity.copy()
    to_modified = ~np.isin(last_activity, ["SMS Sent", "Email Opened"]) & (rng.random(n) < 0.6)
    notable[to_modified] = "Modified"
    lead_profile = np.where(
        won,
        _choice(
            rng,
            {
                "Select": 0.35,
                None: 0.25,
                "Potential Lead": 0.30,
                "Other Leads": 0.05,
                "Student of SomeSchool": 0.02,
                "Lateral Student": 0.02,
                "Dual Specialization Student": 0.01,
            },
            n,
        ),
        _choice(
            rng,
            {
                "Select": 0.50,
                None: 0.30,
                "Potential Lead": 0.08,
                "Other Leads": 0.05,
                "Student of SomeSchool": 0.05,
                "Lateral Student": 0.01,
                "Dual Specialization Student": 0.01,
            },
            n,
        ),
    ).astype(object)
    asym_missing = rng.random(n) < 0.46
    activity_score = np.round(rng.normal(14.3, 1.4, n) + 0.3 * converted)
    profile_score = np.round(rng.normal(16.3, 1.8, n) + 0.6 * converted)

    def _index(score: np.ndarray, high: float, low: float) -> np.ndarray:
        return np.select([score >= high, score <= low], ["01.High", "03.Low"], "02.Medium").astype(
            object
        )

    activity_index = _index(activity_score, 16, 12)
    profile_index = _index(profile_score, 18, 14)
    for arr in (activity_score, profile_score):
        arr[asym_missing] = np.nan
    activity_index[asym_missing] = None
    profile_index[asym_missing] = None

    # Website counts are occasionally missing together, as in the real file.
    visits_missing = rng.random(n) < 0.015
    visits[visits_missing] = np.nan
    page_views[visits_missing] = np.nan

    lead_numbers = 579533 + np.cumsum(rng.integers(1, 18, n))
    prospect_ids = [str(uuid.UUID(bytes=rng.bytes(16), version=4)) for _ in range(n)]

    frame = pd.DataFrame(
        {
            "Prospect ID": prospect_ids,
            "Lead Number": lead_numbers,
            "Lead Origin": origin,
            "Lead Source": source,
            "Do Not Email": do_not_email,
            "Do Not Call": do_not_call,
            "Converted": converted,
            "TotalVisits": visits,
            "Total Time Spent on Website": time_on_site.astype(int),
            "Page Views Per Visit": page_views,
            "Last Activity": last_activity,
            "Country": country,
            "Specialization": specialization,
            "How did you hear about X Education": heard,
            "What is your current occupation": occupation,
            "What matters most to you in choosing a course": what_matters,
            "Search": _yes(rng, 0.0015, n),
            "Magazine": "No",
            "Newspaper Article": _yes(rng, 0.0002, n),
            "X Education Forums": _yes(rng, 0.0001, n),
            "Newspaper": _yes(rng, 0.0001, n),
            "Digital Advertisement": _yes(rng, 0.0004, n),
            "Through Recommendations": _yes(rng, 0.0008, n),
            "Receive More Updates About Our Courses": "No",
            "Tags": tags,
            "Lead Quality": lead_quality,
            "Update me on Supply Chain Content": "No",
            "Get updates on DM Content": "No",
            "Lead Profile": lead_profile,
            "City": city,
            "Asymmetrique Activity Index": activity_index,
            "Asymmetrique Profile Index": profile_index,
            "Asymmetrique Activity Score": activity_score,
            "Asymmetrique Profile Score": profile_score,
            "I agree to pay the amount through cheque": "No",
            "A free copy of Mastering The Interview": free_guide,
            "Last Notable Activity": notable,
        }
    )
    return frame[RAW_COLUMNS]
