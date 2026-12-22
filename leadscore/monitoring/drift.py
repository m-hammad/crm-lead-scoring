"""Monitoring: input drift (Evidently) and the business metric once outcomes are known.

For each tenant, a run compares the inputs scored through the API since the previous run with
the tenant's training data. Rows written by batch rescoring jobs are left out: a rescore writes
a prediction for every lead the tenant already had, mostly the leads the model was trained on,
and those rows would dilute real drift. A run saves Evidently's HTML report, stores a summary,
and raises an alert when the share of drifted columns crosses the threshold. It also checks
capture@20% on leads whose outcome arrived after they were scored.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from leadscore.config import Settings
from leadscore.data.split import split_of
from leadscore.db.models import Alert, DriftRun, Lead, Prediction, Tenant, utcnow
from leadscore.features.pipeline import FeatureSpec
from leadscore.scoring import LEAD_FIELDS, ScoringService
from leadscore.training.bundle import ModelBundle
from leadscore.training.metrics import capture_at

log = logging.getLogger(__name__)
REFERENCE_ROWS = 2000


@dataclass
class DriftResult:
    share: float
    drifted: list[str]
    columns: list[dict] = field(default_factory=list)
    snapshot: object | None = None


def _fill_categories(frame: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    out = frame.copy()
    for col in spec.categorical:
        out[col] = out[col].astype(object).where(out[col].notna(), "missing").astype(str)
    return out


def compute_drift(
    reference: pd.DataFrame, current: pd.DataFrame, spec: FeatureSpec, drift_share: float
) -> DriftResult:
    # Imported here: Evidently is heavy and only the monitoring job needs it.
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=list(spec.numeric), categorical_columns=list(spec.categorical)
    )
    columns = spec.columns
    ref = Dataset.from_pandas(
        _fill_categories(reference[columns], spec), data_definition=definition
    )
    cur = Dataset.from_pandas(_fill_categories(current[columns], spec), data_definition=definition)
    # SciPy's chi-square test warns "divide by zero" when a category appears in the recent leads
    # but never in the reference. The verdict is still right (p-value 0: that column drifted),
    # so the warning would only repeat in the logs on every run.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning)
        snapshot = Report([DataDriftPreset(drift_share=drift_share)]).run(
            current_data=cur, reference_data=ref
        )

    share = 0.0
    per_column: list[dict] = []
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        kind = str(config.get("type", ""))
        value = metric.get("value")
        if kind.endswith("DriftedColumnsCount") and isinstance(value, dict):
            share = float(value.get("share", 0.0))
        elif kind.endswith("ValueDrift") and value is not None:
            method = str(config.get("method", ""))
            threshold = float(config.get("threshold", 0.05))
            # p-value tests drift when the p-value is small; distances when they are large.
            is_p_value = "p_value" in method
            drifted = value < threshold if is_p_value else value >= threshold
            per_column.append(
                {
                    "column": config.get("column"),
                    "method": method,
                    "score": float(value),
                    "threshold": threshold,
                    "drifted": bool(drifted),
                }
            )
    drifted_columns = [c["column"] for c in per_column if c["drifted"]]
    return DriftResult(share, drifted_columns, per_column, snapshot)


def tenant_reference(
    session: Session, tenant: Tenant, bundle: ModelBundle, settings: Settings
) -> tuple[pd.DataFrame, str]:
    """The tenant's own training data: its labeled training-split leads that existed when the
    model was trained. Comparing with the global model's training sample instead would flag
    every tenant whose lead mix differs from the average (all of them, by design)."""
    trained_at = datetime.fromisoformat(bundle.trained_at)
    rows = session.execute(
        select(Lead.external_id, Lead.attributes).where(
            Lead.tenant_id == tenant.id,
            Lead.converted.is_not(None),
            Lead.created_at <= trained_at,
        )
    ).all()
    train_rows = [attrs for external_id, attrs in rows if split_of(external_id) == "train"]
    if len(train_rows) >= settings.drift_min_rows:
        frame = pd.DataFrame.from_records(train_rows, columns=LEAD_FIELDS)
        if len(frame) > REFERENCE_ROWS:
            frame = frame.sample(n=REFERENCE_ROWS, random_state=settings.random_seed)
        return bundle.prepare(frame), f"{tenant.slug} training leads"
    # A brand-new tenant has too little history: compare with the model's own training sample.
    return bundle.reference_sample, f"{bundle.scope} model training sample"


def _window_start(session: Session, tenant: Tenant, settings: Settings, now: datetime) -> datetime:
    """Check what was scored since the previous (non-skipped) run, within the window."""
    oldest = now - timedelta(days=settings.drift_window_days)
    last = session.scalar(
        select(DriftRun.created_at)
        .where(DriftRun.tenant_id == tenant.id, DriftRun.status != "skipped")
        .order_by(DriftRun.created_at.desc())
        .limit(1)
    )
    if last is None:
        return oldest
    if last.tzinfo is None and oldest.tzinfo is not None:  # SQLite returns naive datetimes
        last = last.replace(tzinfo=oldest.tzinfo)
    return max(last, oldest)


def performance_check(
    session: Session, tenant: Tenant, bundle: ModelBundle, settings: Settings, now: datetime
) -> dict:
    """capture@20% on leads whose outcome arrived (within the window) after they were scored
    by the current model, compared with the model's capture@20% on its test set."""
    rows = session.execute(
        select(Prediction.lead_id, Prediction.created_at, Prediction.probability, Lead.converted)
        .join(Lead, Lead.id == Prediction.lead_id)
        .where(
            Prediction.tenant_id == tenant.id,
            Prediction.model_scope == bundle.scope,
            Prediction.model_version == bundle.version,
            Lead.converted.is_not(None),
            Lead.outcome_at >= now - timedelta(days=settings.drift_window_days),
            Prediction.created_at < Lead.outcome_at,
        )
    ).all()
    reference = (bundle.metrics.get("test") or {}).get("capture_at_20")
    result: dict = {"labeled_leads": 0, "reference_capture_at_20": reference, "status": "skipped"}
    if not rows:
        result["reason"] = "No leads have received an outcome since they were scored."
        return result
    frame = pd.DataFrame(rows, columns=["lead_id", "created_at", "probability", "converted"])
    latest = frame.sort_values("created_at").groupby("lead_id").tail(1)
    y = latest["converted"].to_numpy(dtype=int)
    result["labeled_leads"] = int(len(latest))
    if len(latest) < settings.performance_min_labeled or y.sum() == 0:
        result["reason"] = (
            f"Only {len(latest)} newly labeled leads; at least "
            f"{settings.performance_min_labeled} are needed for a stable estimate."
        )
        return result
    capture = capture_at(y, latest["probability"].to_numpy(), 0.20)
    base_rate = float(y.mean())
    result.update(
        {
            "capture_at_20": capture,
            "base_rate": base_rate,
            "capture_ceiling_at_20": min(1.0, 0.2 / base_rate),
            "alert_below": None if reference is None else reference - settings.capture_alert_drop,
        }
    )
    if reference is not None and capture < reference - settings.capture_alert_drop:
        result["status"] = "alert"
    else:
        result["status"] = "ok"
    return result


def run_monitoring(
    session: Session,
    scoring: ScoringService,
    settings: Settings,
    tenant: Tenant,
    now: datetime | None = None,
) -> DriftRun:
    now = now or utcnow()
    bundle = scoring.bundle_for_scope(tenant.model_scope)
    window_start = _window_start(session, tenant, settings, now)
    # Only scores made through the API: leads scored as they arrive or change. A batch job
    # rescores leads the tenant already had (after a promotion, every one of them), which are
    # mostly the training leads; counting them would hide drift in the new leads.
    features = session.scalars(
        select(Prediction.features)
        .where(
            Prediction.tenant_id == tenant.id,
            Prediction.created_at > window_start,
            Prediction.batch_job_id.is_(None),
        )
        .order_by(Prediction.created_at.desc())
        .limit(settings.drift_max_rows)
    ).all()
    performance = performance_check(session, tenant, bundle, settings, now)

    run = DriftRun(
        tenant_id=tenant.id,
        model_scope=bundle.scope,
        model_version=bundle.version,
        n_current=len(features),
        window_start=window_start,
        created_at=now,
    )
    if len(features) < settings.drift_min_rows:
        run.status = "skipped"
        run.n_reference = 0
        run.drifted_columns = []
        run.summary = {
            "reason": f"Only {len(features)} leads scored through the API since the last check "
            f"(batch rescores don't count); at least {settings.drift_min_rows} are needed.",
            "performance": performance,
        }
    else:
        reference, reference_name = tenant_reference(session, tenant, bundle, settings)
        current = bundle.prepare(pd.DataFrame.from_records(list(features), columns=LEAD_FIELDS))
        result = compute_drift(reference, current, bundle.spec, settings.drift_share_threshold)
        run.status = "drift" if result.share >= settings.drift_share_threshold else "ok"
        run.n_reference = len(reference)
        run.drift_share = result.share
        run.drifted_columns = result.drifted
        run.summary = {
            "reference": reference_name,
            "threshold": settings.drift_share_threshold,
            "columns": result.columns,
            "performance": performance,
        }
        relative = Path("drift") / tenant.slug / f"{now.strftime('%Y%m%dT%H%M%S')}.html"
        target = settings.reports_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        result.snapshot.save_html(str(target))
        run.report_path = relative.as_posix()
    session.add(run)
    session.flush()

    if run.status == "drift":
        session.add(
            Alert(
                tenant_id=tenant.id,
                kind="data_drift",
                severity="warning",
                message=(
                    f"{run.drift_share:.0%} of the model's input columns drifted "
                    f"({len(run.drifted_columns)} of {len(bundle.spec.columns)}: "
                    f"{', '.join(run.drifted_columns)}). The alert threshold is "
                    f"{settings.drift_share_threshold:.0%}."
                ),
                details={"drift_share": run.drift_share, "drifted_columns": run.drifted_columns},
                drift_run_id=run.id,
                created_at=now,
            )
        )
    if performance["status"] == "alert":
        session.add(
            Alert(
                tenant_id=tenant.id,
                kind="performance",
                severity="critical",
                message=(
                    f"Capture@20% on {performance['labeled_leads']} newly labeled leads is "
                    f"{performance['capture_at_20']:.1%}, below the alert level of "
                    f"{performance['alert_below']:.1%} (the model reached "
                    f"{performance['reference_capture_at_20']:.1%} on its test set)."
                ),
                details=performance,
                drift_run_id=run.id,
                created_at=now,
            )
        )
    session.flush()
    return run


def drift_run_dict(run: DriftRun) -> dict:
    return {
        "id": run.id,
        "tenant_id": run.tenant_id,
        "model_scope": run.model_scope,
        "model_version": run.model_version,
        "status": run.status,
        "n_reference": run.n_reference,
        "n_current": run.n_current,
        "drift_share": run.drift_share,
        "drifted_columns": run.drifted_columns,
        "report_path": run.report_path,
        "summary": run.summary,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }
