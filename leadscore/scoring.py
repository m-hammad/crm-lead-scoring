"""Load champion models and score leads. Shared by the API and the batch worker."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
from sqlalchemy import update
from sqlalchemy.orm import Session

from leadscore.data.clean import PLACEHOLDERS
from leadscore.data.schema import CANDIDATE_CATEGORICAL, CANDIDATE_NUMERIC
from leadscore.db.models import Lead, utcnow
from leadscore.db.repo import insert_predictions
from leadscore.explain.explainer import top_reasons
from leadscore.registry.base import CHAMPION, GLOBAL_SCOPE, ModelStore
from leadscore.training.bundle import ModelBundle

log = logging.getLogger(__name__)

# The only fields a lead can carry into scoring: never IDs, the outcome or leaky columns.
LEAD_FIELDS: list[str] = [*CANDIDATE_NUMERIC, *CANDIDATE_CATEGORICAL]


class NoModelAvailable(RuntimeError):
    pass


def clean_attributes(attributes: dict) -> dict:
    """Keep known lead fields with a real value, in a canonical form (numbers as floats)."""
    out: dict = {}
    for key in LEAD_FIELDS:
        value = attributes.get(key)
        if value is None:
            continue
        if key in CANDIDATE_NUMERIC:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isnan(number):
                continue
            out[key] = number
        else:
            if isinstance(value, float) and math.isnan(value):
                continue
            text = str(value).strip()
            if text in PLACEHOLDERS:
                continue
            out[key] = text
    return out


def input_hash(attributes: dict) -> str:
    """Same inputs -> same hash. Part of the key that makes batch rescoring idempotent."""
    canonical = json.dumps(clean_attributes(attributes), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ScoredLead:
    probability: float
    band: str
    reasons: list[dict]
    model_scope: str
    model_version: str
    input_hash: str
    features: dict

    @property
    def model_label(self) -> str:
        return f"{self.model_scope} v{self.model_version}"


def score_records(bundle: ModelBundle, records: list[dict]) -> list[ScoredLead]:
    cleaned = [clean_attributes(r) for r in records]
    frame = pd.DataFrame.from_records(cleaned, columns=LEAD_FIELDS)
    prepared = bundle.prepare(frame)
    transformed = bundle.transform(prepared)  # once, for both the probability and the reasons
    probabilities = bundle.predict_proba_transformed(transformed)
    reasons = top_reasons(bundle, prepared, transformed=transformed)
    return [
        ScoredLead(
            probability=float(p),
            band=bundle.band(float(p)),
            reasons=r,
            model_scope=bundle.scope,
            model_version=bundle.version,
            input_hash=input_hash(c),
            features=c,
        )
        for p, r, c in zip(probabilities, reasons, cleaned, strict=True)
    ]


def record_scores(
    session: Session,
    tenant_id: int,
    scored: list[ScoredLead],
    lead_ids: list[int | None],
    latency_ms: float | None,
    batch_job_id: int | None = None,
    now: datetime | None = None,
) -> None:
    """Save predictions and update each stored lead's latest score. Every score made through
    the API is saved; a batch job skips leads a batch job already scored with the same model
    and inputs (see insert_predictions)."""
    now = now or utcnow()
    insert_predictions(
        session,
        [
            {
                "tenant_id": tenant_id,
                "lead_id": lead_id,
                "batch_job_id": batch_job_id,
                "model_scope": s.model_scope,
                "model_version": s.model_version,
                "input_hash": s.input_hash,
                "features": s.features,
                "probability": s.probability,
                "band": s.band,
                "reasons": s.reasons,
                "latency_ms": latency_ms,
                "created_at": now,
            }
            for s, lead_id in zip(scored, lead_ids, strict=True)
        ],
    )
    updates = [
        {
            "id": lead_id,
            "latest_score": s.probability,
            "latest_band": s.band,
            "latest_model": s.model_label,
            "scored_at": now,
        }
        for s, lead_id in zip(scored, lead_ids, strict=True)
        if lead_id is not None
    ]
    if updates:
        session.execute(update(Lead), updates)


@dataclass
class _Cached:
    bundle: ModelBundle | None
    version: str | None
    checked_at: float


class ScoringService:
    """Keeps each scope's champion in memory and checks the store for a new one every
    `refresh_seconds`. A promotion or rollback therefore reaches every API worker without a
    restart; `reload()` makes this worker check immediately."""

    def __init__(self, store: ModelStore, refresh_seconds: float = 30.0):
        self.store = store
        self.refresh_seconds = refresh_seconds
        self._cache: dict[str, _Cached] = {}
        self._lock = threading.Lock()

    def _fresh(self, cached: _Cached | None) -> bool:
        return cached is not None and time.monotonic() - cached.checked_at < self.refresh_seconds

    def champion(self, scope: str, force: bool = False) -> ModelBundle | None:
        cached = self._cache.get(scope)
        if not force and self._fresh(cached):
            return cached.bundle
        with self._lock:
            cached = self._cache.get(scope)
            if not force and self._fresh(cached):  # another thread refreshed it meanwhile
                return cached.bundle
            try:
                version = self.store.get_alias(scope, CHAMPION)
                if version is None:
                    bundle = None
                elif cached is not None and cached.version == version:
                    bundle = cached.bundle
                else:
                    bundle = self.store.load(scope, version)
                    log.info("Loaded the %s champion, version %s", scope, version)
            except Exception:
                # The model store is unreachable: keep serving the model we have.
                log.exception("Could not check the %s champion; keeping the cached model", scope)
                bundle = cached.bundle if cached else None
                version = cached.version if cached else None
            self._cache[scope] = _Cached(bundle, version, time.monotonic())
            return bundle

    def bundle_for_scope(self, model_scope: str) -> ModelBundle:
        """The tenant's own champion if it has one, otherwise the global champion."""
        if model_scope != GLOBAL_SCOPE:
            bundle = self.champion(model_scope)
            if bundle is not None:
                return bundle
        bundle = self.champion(GLOBAL_SCOPE)
        if bundle is None:
            raise NoModelAvailable(
                "No trained model is registered yet. Run the training command first "
                "(see the README)."
            )
        return bundle

    def reload(self) -> dict[str, str | None]:
        scopes = sorted(set(self._cache) | {GLOBAL_SCOPE})
        loaded = {scope: self.champion(scope, force=True) for scope in scopes}
        return {scope: (b.version if b else None) for scope, b in loaded.items()}
