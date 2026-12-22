"""Cleaning shared by training and serving, so the two can never disagree."""

from __future__ import annotations

import numpy as np
import pandas as pd

from leadscore.data.schema import (
    CATEGORICAL_COLUMNS,
    KNOWN_LEAD_SOURCES,
    NUMERIC_COLUMNS,
    RAW_TO_SNAKE,
    SNAKE_COLUMNS,
    TARGET,
)

PLACEHOLDERS = {"Select", "select", ""}
_CANONICAL_SOURCES = {s.lower(): s for s in KNOWN_LEAD_SOURCES}
# "google" and "Google" are the same source in the raw data.
_CANONICAL_SOURCES["google"] = "Google"


def rename_raw_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the long Kaggle headers to snake_case and keep only known columns."""
    renamed = raw.rename(columns=RAW_TO_SNAKE)
    known = [c for c in SNAKE_COLUMNS if c in renamed.columns]
    return renamed[known].copy()


def _clean_category(value: object) -> object:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if text in PLACEHOLDERS:
        return np.nan
    return text


def normalize_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply value-level cleaning to whatever known columns are present.

    - "Select" means nothing was chosen, so it becomes missing.
    - Lead sources are mapped to one spelling.
    - Numbers are coerced; negative counts or times are impossible, so they become missing.
    """
    df = frame.copy()
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_clean_category).astype(object)
    if "lead_source" in df.columns:
        df["lead_source"] = df["lead_source"].map(
            lambda v: _CANONICAL_SOURCES.get(v.lower(), v) if isinstance(v, str) else v
        )
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").astype(float)
            df[col] = values.where(values >= 0)
    return df


def clean_leads(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Leads.csv frame -> clean snake_case frame (target as 0/1 int)."""
    df = normalize_values(rename_raw_columns(raw))
    if "prospect_id" in df.columns:
        df["prospect_id"] = df["prospect_id"].astype(str)
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int)
    return df
