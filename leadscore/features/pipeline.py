"""One preprocessing pipeline, stored inside the model, used for both training and scoring.

Keeping preprocessing inside the saved sklearn Pipeline means the API can't accidentally
transform inputs differently from how the model was trained ("training/serving skew").

Missing values are handled in two ways, decided per column from the training data:
- columns that were sometimes empty in training keep "missing" as information (a "missing"
  category, or LightGBM's own handling of empty numbers), because being empty can mean
  something (e.g. no occupation given);
- columns that were never empty in training (e.g. the email opt-out) are filled with the
  training median or most common value. Otherwise an API call that leaves one out would hit a
  state the model never saw: an empty opt-out flag would look like "opted out".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from leadscore.data.clean import normalize_values
from leadscore.data.schema import CANDIDATE_CATEGORICAL, CANDIDATE_NUMERIC

NEAR_CONSTANT_SHARE = 0.995
MODEL_KINDS = ("logreg", "lightgbm")


@dataclass(frozen=True)
class FeatureSpec:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    complete: tuple[str, ...] = ()  # columns that were never empty in the training data

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    def split(self, columns: tuple[str, ...]) -> tuple[list[str], list[str]]:
        """(sometimes-empty columns, never-empty columns), keeping the order."""
        return (
            [c for c in columns if c not in self.complete],
            [c for c in columns if c in self.complete],
        )


def select_features(
    train: pd.DataFrame,
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
) -> FeatureSpec:
    """Candidate features minus anything near-constant in the training data."""
    numeric = CANDIDATE_NUMERIC if numeric is None else numeric
    categorical = CANDIDATE_CATEGORICAL if categorical is None else categorical
    cleaned = normalize_values(train)

    def usable(col: str) -> bool:
        if col not in cleaned.columns or cleaned[col].notna().sum() == 0:
            return False
        top_share = cleaned[col].value_counts(dropna=False, normalize=True).iloc[0]
        return bool(top_share < NEAR_CONSTANT_SHARE)

    kept_numeric = tuple(c for c in numeric if usable(c))
    kept_categorical = tuple(c for c in categorical if usable(c))
    complete = tuple(c for c in (*kept_numeric, *kept_categorical) if cleaned[c].notna().all())
    return FeatureSpec(kept_numeric, kept_categorical, complete)


def prepare_features(frame: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Clean values and return exactly the model's input columns (missing ones as NaN)."""
    df = normalize_values(frame)
    for col in spec.columns:
        if col not in df.columns:
            df[col] = np.nan
    out = df[spec.columns].copy()
    for col in spec.numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in spec.categorical:
        out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
    return out


def _one_hot() -> OneHotEncoder:
    # Categories seen in <0.5% of training rows are grouped as "infrequent"; categories never
    # seen in training are treated the same way at scoring time.
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=0.005, sparse_output=False
    )


def build_preprocessor(spec: FeatureSpec, kind: str) -> ColumnTransformer:
    numeric_gaps, numeric_full = spec.split(spec.numeric)
    categorical_gaps, categorical_full = spec.split(spec.categorical)
    log_scale = [
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ]
    if kind == "logreg":
        # A linear model needs complete, scaled numbers; counts and times are skewed, so log1p.
        numeric = Pipeline([("impute", SimpleImputer(strategy="median")), *log_scale])
        numeric_filled = Pipeline([("impute", SimpleImputer(strategy="median")), *log_scale])
    else:
        numeric = "passthrough"  # LightGBM learns where empty values should go.
        numeric_filled = SimpleImputer(strategy="median")
    blocks = [
        ("num", numeric, numeric_gaps),
        ("numfull", numeric_filled, numeric_full),
        ("miss", MissingIndicator(features="all"), numeric_gaps),
        (
            "cat",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", _one_hot()),
                ]
            ),
            categorical_gaps,
        ),
        (
            "catfull",
            Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _one_hot())]),
            categorical_full,
        ),
    ]
    return ColumnTransformer(
        [block for block in blocks if block[2]], remainder="drop", verbose_feature_names_out=True
    )


def build_classifier(kind: str, seed: int):
    if kind == "logreg":
        # alpha is the L2 penalty strength (scikit-learn 1.10 replaced C with alpha = 1 / C).
        return LogisticRegression(max_iter=2000, alpha=2.0)
    if kind == "lightgbm":
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Unknown model kind: {kind}")


def build_pipeline(spec: FeatureSpec, kind: str, seed: int) -> Pipeline:
    return Pipeline(
        [("prep", build_preprocessor(spec, kind)), ("clf", build_classifier(kind, seed))]
    )


def feature_origins(preprocessor: ColumnTransformer, spec: FeatureSpec) -> list[str]:
    """For each column the preprocessor outputs, the input feature it came from.

    Used to add up one-hot and missing-indicator contributions into one reason per feature.
    """
    categorical = sorted(spec.categorical, key=len, reverse=True)
    origins: list[str] = []
    for name in preprocessor.get_feature_names_out():
        block, _, rest = name.partition("__")
        if block in ("num", "numfull"):
            origins.append(rest)
        elif block == "miss":
            origins.append(rest.removeprefix("missingindicator_"))
        elif block in ("cat", "catfull"):
            origins.append(next(c for c in categorical if rest.startswith(c + "_")))
        else:
            raise ValueError(f"Unexpected feature name: {name}")
    return origins


def fill_values(train_prepared: pd.DataFrame, spec: FeatureSpec) -> dict[str, object]:
    """The values the pipeline fills in for never-empty columns (for explanations)."""
    values: dict[str, object] = {}
    for col in spec.complete:
        if col in spec.numeric:
            values[col] = float(train_prepared[col].median())
        else:
            values[col] = str(train_prepared[col].mode().iloc[0])
    return values
