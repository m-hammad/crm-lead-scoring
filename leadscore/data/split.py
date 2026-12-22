"""Deterministic train/validation/test assignment by hashing each lead's ID.

Why not a random split with a seed? A seeded random split depends on the whole dataset: add
one lead and every assignment can move. Hashing the ID keeps each lead in the same split
forever, so as new leads arrive the test set (which the promotion gate relies on) never leaks
into training. Class balance stays close to the overall rate at these sizes; a test checks it.
"""

from __future__ import annotations

import hashlib

import pandas as pd

SALT = "leadscore-split-v1"


def hash_fraction(key: str, salt: str = SALT) -> float:
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / float(16**12)


TRAIN_SHARE = 0.6
VALIDATION_SHARE = 0.2


def split_of(key: str) -> str:
    fraction = hash_fraction(str(key))
    if fraction < TRAIN_SHARE:
        return "train"
    return "val" if fraction < TRAIN_SHARE + VALIDATION_SHARE else "test"


def assign_split(
    keys: pd.Series, train: float = TRAIN_SHARE, validation: float = VALIDATION_SHARE
) -> pd.Series:
    fractions = keys.astype(str).map(hash_fraction)
    split = pd.Series("test", index=keys.index, dtype=object)
    split[fractions < train + validation] = "val"
    split[fractions < train] = "train"
    return split


def split_frame(
    frame: pd.DataFrame, key: str = "prospect_id"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = assign_split(frame[key])
    return (
        frame[split == "train"].copy(),
        frame[split == "val"].copy(),
        frame[split == "test"].copy(),
    )
