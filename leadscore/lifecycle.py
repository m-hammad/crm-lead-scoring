"""Model lifecycle: per-tenant models, retraining through the gate, rollback, manual promotion.

Every change of a champion (and every refused change) is written to the `promotions` table
with its reasons and the metrics both models scored on the same validation leads.

Decisions use the validation split; the test split is only reported. The split is fixed by a
hash of each lead's ID and reused by every retrain, so a gate that decided on the test leads
would slowly tune itself to them, and the test numbers it reports would no longer be honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from leadscore.config import Settings
from leadscore.data.schema import TARGET
from leadscore.data.split import split_frame
from leadscore.db.models import Promotion, utcnow
from leadscore.db.repo import all_tenants, labeled_leads_frame, tenant_by_slug
from leadscore.registry.base import CHALLENGER, CHAMPION, GLOBAL_SCOPE, ModelStore
from leadscore.registry.gate import evaluate_promotion, tenant_model_wins
from leadscore.training.bundle import ModelBundle
from leadscore.training.metrics import capture_at, evaluate
from leadscore.training.train import train_scope

SPLIT_KEY = "external_id"


class LifecycleError(RuntimeError):
    pass


def promotion_dict(p: Promotion) -> dict:
    return {
        "id": p.id,
        "scope": p.scope,
        "action": p.action,
        "accepted": p.accepted,
        "challenger_version": p.challenger_version,
        "champion_before": p.champion_before,
        "champion_after": p.champion_after,
        "reasons": p.reasons,
        "metrics": p.metrics,
        "note": p.note,
        "created_at": p.created_at.isoformat() if p.created_at else None,
    }


def scope_frame(session: Session, scope: str) -> tuple[pd.DataFrame, str]:
    """Labeled leads for a scope (every tenant's, for the global model) and their source."""
    if scope == GLOBAL_SCOPE:
        tenants = all_tenants(session)
        frame = labeled_leads_frame(session)
    else:
        tenant = tenant_by_slug(session, scope)
        if tenant is None:
            raise LifecycleError(f"Unknown scope '{scope}'.")
        tenants = [tenant]
        frame = labeled_leads_frame(session, [tenant.id])
    if frame.empty:
        raise LifecycleError(f"No labeled leads for '{scope}'. Seed the database first.")
    sources = sorted({t.data_source or "unknown" for t in tenants})
    return frame, "+".join(sources)


def _metrics_on(bundle: ModelBundle, leads: pd.DataFrame) -> dict:
    return evaluate(leads[TARGET].to_numpy(), bundle.predict_proba(leads))


def _metric_label(metric: str) -> str:
    """'capture_at_20' -> 'capture@20%'."""
    return metric.replace("capture_at_", "capture@") + "%"


def gate_and_record(
    session: Session,
    store: ModelStore,
    settings: Settings,
    challenger: ModelBundle,
    validation: pd.DataFrame,
    force: bool = False,
    note: str | None = None,
) -> Promotion:
    """Register the challenger, compare it with the champion on the same validation leads,
    and promote it only if the gate accepts (or --force is used, which is recorded as such).

    The validation leads are not new to either model. Each model's weights were fitted on
    training leads, but its training also used the validation leads to choose its type, decide
    on its calibration and set its band cut-offs. Both models were built that way, so the
    comparison is fair, though its numbers are a little optimistic. The test leads are never
    used here: each model's test metrics are only reported, so they stay an honest estimate."""
    scope = challenger.scope
    version = store.register(challenger)
    store.set_alias(scope, CHALLENGER, version)
    champion_version = store.get_alias(scope, CHAMPION)

    challenger_metrics = _metrics_on(challenger, validation)
    champion_metrics = None
    if champion_version is not None:
        champion_metrics = _metrics_on(store.load(scope, champion_version), validation)

    decision = evaluate_promotion(
        champion_metrics,
        challenger_metrics,
        metric=settings.gate_metric,
        min_improvement=settings.gate_min_improvement,
        max_brier_increase=settings.gate_max_brier_increase,
    )
    accepted = decision.accepted or force
    reasons = list(decision.reasons)
    action = "gate"
    if force and not decision.accepted:
        action = "manual"
        reasons.append("The gate rejected it, but it was promoted anyway because --force was used.")
    if accepted:
        store.set_alias(scope, CHAMPION, version)

    promotion = Promotion(
        scope=scope,
        action=action,
        accepted=accepted,
        challenger_version=version,
        champion_before=champion_version,
        champion_after=version if accepted else champion_version,
        reasons=reasons,
        metrics={
            "decided_on": "validation",
            "held_out_leads": int(len(validation)),
            "gate_passed": decision.accepted,
            "champion": champion_metrics,
            "challenger": challenger_metrics,
            "challenger_kind": challenger.kind,
            "train_fraction": challenger.notes.get("train_fraction"),
            "label_noise": challenger.notes.get("label_noise"),
            "data_source": challenger.data_source,
        },
        note=note,
    )
    session.add(promotion)
    session.flush()
    return promotion


def retrain(
    session: Session,
    store: ModelStore,
    settings: Settings,
    scope: str,
    train_fraction: float = 1.0,
    label_noise: float = 0.0,
    force: bool = False,
    note: str | None = None,
) -> Promotion:
    """Train a challenger on the latest labeled data and run it through the gate."""
    if scope != GLOBAL_SCOPE:
        tenant = tenant_by_slug(session, scope)
        if tenant is None:
            raise LifecycleError(f"Unknown scope '{scope}'.")
        if tenant.model_scope != scope:
            raise LifecycleError(
                f"Tenant '{scope}' is served by the global model, so it has no champion of its "
                "own to replace. Retrain 'global', or run `leadscore train-tenants`."
            )
    frame, source = scope_frame(session, scope)
    train, val, test = split_frame(frame, key=SPLIT_KEY)
    result = train_scope(
        scope,
        train,
        val,
        test,
        source,
        settings,
        train_fraction=train_fraction,
        label_noise=label_noise,
    )
    # The test split only fills in the challenger's reported test metrics (in train_scope).
    return gate_and_record(session, store, settings, result.bundle, val, force=force, note=note)


def rollback(session: Session, store: ModelStore, scope: str, note: str | None = None) -> Promotion:
    """Restore the champion that was in place before the current one was promoted."""
    current = store.get_alias(scope, CHAMPION)
    if current is None:
        raise LifecycleError(f"'{scope}' has no champion to roll back.")
    # The change that made the current version champion (rollbacks themselves are skipped,
    # so rolling back twice walks further back instead of undoing the first rollback).
    change = session.scalar(
        select(Promotion)
        .where(
            Promotion.scope == scope,
            Promotion.accepted.is_(True),
            Promotion.action != "rollback",
            Promotion.champion_after == current,
            Promotion.champion_before.is_not(None),
        )
        .order_by(Promotion.id.desc())
    )
    if change is None or change.champion_before == current:
        raise LifecycleError(f"No earlier champion is recorded for '{scope}'.")
    previous = change.champion_before
    store.set_alias(scope, CHAMPION, previous)
    promotion = Promotion(
        scope=scope,
        action="rollback",
        accepted=True,
        challenger_version=None,
        champion_before=current,
        champion_after=previous,
        reasons=[
            f"Rolled back from version {current} to version {previous}, the champion before "
            f"promotion #{change.id}."
        ],
        metrics=None,
        note=note,
    )
    session.add(promotion)
    session.flush()
    return promotion


def promote(
    session: Session, store: ModelStore, scope: str, version: str, note: str | None = None
) -> Promotion:
    """Make a specific registered version the champion, without the gate (recorded as manual)."""
    if version not in store.versions(scope):
        raise LifecycleError(f"'{scope}' has no version {version}.")
    current = store.get_alias(scope, CHAMPION)
    store.set_alias(scope, CHAMPION, version)
    promotion = Promotion(
        scope=scope,
        action="manual",
        accepted=True,
        challenger_version=version,
        champion_before=current,
        champion_after=version,
        reasons=[f"Version {version} promoted manually; the gate was not applied."],
        metrics=None,
        note=note,
    )
    session.add(promotion)
    session.flush()
    return promotion


def paired_bootstrap_gain(
    y: np.ndarray, own: np.ndarray, other: np.ndarray, share: float = 0.2, n: int = 1000
) -> tuple[float, float]:
    """90% interval of capture(own) - capture(other), resampling the same held-out leads for
    both models. It shows how much of a difference could be noise on a small set of leads."""
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        gains.append(capture_at(y[idx], own[idx], share) - capture_at(y[idx], other[idx], share))
    return float(np.percentile(gains, 5)), float(np.percentile(gains, 95))


def _evaluate_if_both_classes(y: np.ndarray, p: np.ndarray) -> dict | None:
    return evaluate(y, p) if len(np.unique(y)) == 2 else None


def train_tenant_models(session: Session, store: ModelStore, settings: Settings) -> list[dict]:
    """Phase 2: give each tenant its own model only where the data says it helps.

    The choice is made on the tenant's validation leads: its own model must beat the global
    model by more than the margin, and the 90% bootstrap interval of the gain must lie above
    zero. The tenant's test leads are scored by both models for the report only."""
    global_bundle = store.load_alias(GLOBAL_SCOPE, CHAMPION)
    if global_bundle is None:
        raise LifecycleError("Train the global model first (`leadscore train-baseline`).")
    metric = settings.gate_metric
    label = _metric_label(metric)
    share = int(metric.removeprefix("capture_at_")) / 100
    rows: list[dict] = []
    for tenant in all_tenants(session):
        frame = labeled_leads_frame(session, [tenant.id])
        if frame.empty:
            continue
        train, val, test = split_frame(frame, key=SPLIT_KEY)
        y_val, y_test = val[TARGET].to_numpy(), test[TARGET].to_numpy()
        p_global_val = global_bundle.predict_proba(val)
        row: dict = {
            "tenant": tenant.slug,
            "name": tenant.name,
            "labeled_leads": int(len(frame)),
            "train": int(len(train)),
            "validation": int(len(val)),
            "test": int(len(test)),
            "validation_conversions": int(y_val.sum()),
            "test_conversions": int(y_test.sum()),
            "global_model_version": global_bundle.version,
            "decided_on": "validation",
            "global_validation": _evaluate_if_both_classes(y_val, p_global_val),
            "global_test": _evaluate_if_both_classes(y_test, global_bundle.predict_proba(test)),
            "own_validation": None,
            "own_test": None,
        }
        if len(frame) < settings.min_tenant_labeled_leads:
            scope = GLOBAL_SCOPE
            reason = (
                f"Only {len(frame)} labeled leads, below the minimum of "
                f"{settings.min_tenant_labeled_leads}: uses the global model."
            )
        else:
            result = train_scope(
                tenant.slug, train, val, test, tenant.data_source or "unknown", settings
            )
            own = result.bundle.metrics["validation"]
            glob = row["global_validation"]
            row["own_validation"] = own
            row["own_test"] = result.bundle.metrics["test"]
            row["own_kind"] = result.bundle.kind
            gain = own[metric] - glob[metric]
            low, high = paired_bootstrap_gain(y_val, result.validation_scores, p_global_val, share)
            row["gain"] = gain
            row["gain_90_interval"] = [low, high]
            version = store.register(result.bundle)
            row["own_model_version"] = version
            comparison = (
                f"{label} {own[metric]:.1%} vs {glob[metric]:.1%} on its validation leads, "
                f"a gain of {gain:+.3f} (90% interval {low:+.3f} to {high:+.3f})"
            )
            if tenant_model_wins(gain, low, settings.tenant_model_min_gain):
                before = store.get_alias(tenant.slug, CHAMPION)
                store.set_alias(tenant.slug, CHAMPION, version)
                scope = tenant.slug
                reason = (
                    f"Its own model beats the global model: {comparison}. The whole interval "
                    "is above zero, so the gain is unlikely to be noise."
                )
                session.add(
                    Promotion(
                        scope=tenant.slug,
                        action="gate",
                        accepted=True,
                        challenger_version=version,
                        champion_before=before,
                        champion_after=version,
                        reasons=[reason],
                        metrics={"decided_on": "validation", "global": glob, "challenger": own},
                        note="Phase 2: tenant model vs global model.",
                    )
                )
            else:
                store.set_alias(tenant.slug, CHALLENGER, version)
                scope = GLOBAL_SCOPE
                margin = settings.tenant_model_min_gain
                if gain <= 0:
                    why = "it doesn't score higher than the global model"
                elif gain <= margin:
                    why = f"the gain is not more than the margin of {margin}"
                else:
                    why = "the interval includes zero, so the gain could be noise"
                reason = (
                    f"Its own model is not clearly better: {comparison}; {why}. "
                    "Uses the global model."
                )
        tenant.model_scope = scope
        tenant.model_decision = {
            "scope": scope,
            "reason": reason,
            "decided_at": utcnow().isoformat(),
        }
        row["decision"] = scope
        row["reason"] = reason
        rows.append(row)
    session.flush()
    return rows
