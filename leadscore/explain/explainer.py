"""Turn SHAP values into short sentences a sales rep can act on.

- LightGBM: TreeSHAP via LightGBM's own `pred_contrib=True`. It is the same algorithm as the
  `shap` package's TreeExplainer, without that package's heavy dependencies (numba, llvmlite).
- Logistic regression: coefficient x (value - training mean), which is exactly the SHAP value
  of a linear model when features are treated as independent.

Contributions are in log-odds of the *uncalibrated* model. Calibration is monotonic, so the
direction and order of the reasons are the same for the calibrated score.

One-hot columns and missing-value indicators are added back together, so each input feature
gets one contribution. The three website-activity columns are also added together: they are
strongly correlated, and explaining them separately produced contradictory reasons ("zero time
lowers the score, zero page views raise it").
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from leadscore.data.schema import YES_NO_PHRASES, label_for
from leadscore.training.bundle import ModelBundle

WEBSITE = "website_activity"
TIME = "total_time_spent_on_website"
GROUPS: dict[str, tuple[str, ...]] = {
    WEBSITE: (TIME, "total_visits", "page_views_per_visit"),
}
GROUP_LABELS = {WEBSITE: "Website activity"}

CATEGORY_TEMPLATES = {
    "lead_origin": "Came in through “{value}”",
    "lead_source": "Lead source is “{value}”",
    "current_occupation": "Occupation is “{value}”",
    "specialization": "Specialization is “{value}”",
    "what_matters_most": "Says what matters most is “{value}”",
    "how_did_you_hear": "Heard about the courses through “{value}”",
}
MISSING_TEMPLATES = {
    "current_occupation": "Occupation is unknown",
    "what_matters_most": "Didn't say what matters most to them",
    "specialization": "Specialization was not provided",
    "how_did_you_hear": "Didn't say how they heard about the courses",
    "city": "City is unknown",
    "country": "Country is unknown",
}


def contributions(
    bundle: ModelBundle, prepared: pd.DataFrame, transformed: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per-input-feature contributions [n x features] and the base value [n].

    contributions.sum(axis=1) + base equals the model's raw log-odds output. Pass
    `transformed` (bundle.transform(prepared)) if the caller already computed it.
    """
    clf = bundle.pipeline.named_steps["clf"]
    if transformed is None:
        transformed = bundle.transform(prepared)

    if bundle.kind == "lightgbm":
        raw = np.asarray(clf.booster_.predict(transformed, pred_contrib=True))
        per_column, base = raw[:, :-1], raw[:, -1]
    else:
        coef = clf.coef_[0]
        mean = bundle.transformed_mean
        per_column = (transformed - mean) * coef
        base = np.full(len(transformed), clf.intercept_[0] + float(coef @ mean))

    features = bundle.spec.columns
    index = {name: i for i, name in enumerate(features)}
    totals = np.zeros((len(transformed), len(features)))
    for j, origin in enumerate(bundle.feature_origins):
        totals[:, index[origin]] += per_column[:, j]
    return totals, base


def reason_units(features: list[str]) -> list[tuple[str, list[int]]]:
    """The units reasons are given for: feature groups first, then the remaining features."""
    units: list[tuple[str, list[int]]] = []
    used: set[int] = set()
    for name, members in GROUPS.items():
        idx = [features.index(m) for m in members if m in features]
        if idx:
            units.append((name, idx))
            used.update(idx)
    units += [(f, [j]) for j, f in enumerate(features) if j not in used]
    return units


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _percentile(bundle: ModelBundle, column: str, value: float) -> float | None:
    points = bundle.numeric_percentiles.get(column)
    if not points:
        return None
    return float(np.searchsorted(np.asarray(points), value, side="left"))


def _describe_website(bundle: ModelBundle, row: pd.Series) -> str:
    time = row.get(TIME)
    visits = row.get("total_visits")
    if _is_missing(time) and TIME in bundle.fill_values:
        return "Time on the website wasn't provided, so the model assumed a typical value"
    if _is_missing(time) and _is_missing(visits):
        return "Website activity is unknown"
    if (not _is_missing(time) and float(time) == 0) or (
        not _is_missing(visits) and float(visits) == 0
    ):
        return "The lead hasn't spent time on the website"
    pct = _percentile(bundle, TIME, float(time)) if not _is_missing(time) else None
    if pct is None:
        return f"Visited the website {float(visits):g} times"
    if pct >= 90:
        return "Spent more time on the website than 90% of leads"
    if pct >= 75:
        return "Spent more time on the website than 75% of leads"
    if pct <= 25:
        return "Spent less time on the website than 75% of leads"
    return "Spent an average amount of time on the website"


def describe(bundle: ModelBundle, unit: str, row: pd.Series) -> str:
    """One plain-language sentence about a feature (or feature group) of this lead."""
    if unit == WEBSITE:
        return _describe_website(bundle, row)
    value = row.get(unit)
    label = label_for(unit)
    if _is_missing(value) and unit in bundle.fill_values:
        fill = bundle.fill_values[unit]
        assumed = f"{fill:g}" if isinstance(fill, float) else f"“{fill}”"
        return f"{label} wasn't provided, so the model assumed {assumed}"
    if unit in bundle.spec.numeric:
        if _is_missing(value):
            return f"{label} is unknown"
        number = float(value)
        pct = _percentile(bundle, unit, number)
        if number == 0 or pct is None:
            return f"{label} is {number:g}"
        if pct >= 90:
            return f"{label} is in the top 10% of leads"
        if pct >= 75:
            return f"{label} is in the top 25% of leads"
        if pct <= 25:
            return f"{label} is in the bottom 25% of leads"
        return f"{label} is about average"
    if unit in YES_NO_PHRASES and value in ("Yes", "No"):
        yes, no = YES_NO_PHRASES[unit]
        return yes if value == "Yes" else no
    if _is_missing(value):
        return MISSING_TEMPLATES.get(unit, f"{label} was not provided")
    template = CATEGORY_TEMPLATES.get(unit, label + " is “{value}”")
    return template.format(value=value)


def _json_value(value: object) -> object:
    if _is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def top_reasons(
    bundle: ModelBundle,
    prepared: pd.DataFrame,
    k: int = 3,
    transformed: np.ndarray | None = None,
) -> list[list[dict]]:
    """For each lead, the k features that moved its score the most, as sentences."""
    totals, _ = contributions(bundle, prepared, transformed)
    units = reason_units(bundle.spec.columns)
    unit_totals = np.column_stack([totals[:, idx].sum(axis=1) for _, idx in units])
    all_reasons: list[list[dict]] = []
    for i in range(len(prepared)):
        row = prepared.iloc[i]
        reasons = []
        for u in np.argsort(-np.abs(unit_totals[i]), kind="stable")[:k]:
            contribution = float(unit_totals[i, u])
            if abs(contribution) < 1e-6:
                continue
            name = units[u][0]
            direction = "raises" if contribution > 0 else "lowers"
            reasons.append(
                {
                    "feature": name,
                    "label": GROUP_LABELS.get(name) or label_for(name),
                    "value": _json_value(row.get(TIME if name == WEBSITE else name)),
                    "direction": direction,
                    "contribution": round(contribution, 4),
                    "text": f"{describe(bundle, name, row)}, which {direction} the score.",
                }
            )
        all_reasons.append(reasons)
    return all_reasons
