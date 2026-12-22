"""Admin endpoints (X-Admin-Key): model reload, monitoring results and the promotion log."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy import select

from leadscore.api.deps import ApiError, ScoringDep, SessionDep, SettingsDep, require_admin
from leadscore.api.public import alert_out
from leadscore.api.schemas import AlertOut, DriftRunOut, ModelRef, PromotionOut, TenantOut
from leadscore.db.models import Alert, DriftRun, Promotion, Tenant
from leadscore.db.repo import all_tenants
from leadscore.monitoring.drift import run_monitoring

router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])


def drift_run_out(run: DriftRun, slug: str) -> DriftRunOut:
    return DriftRunOut(
        id=run.id,
        tenant=slug,
        model=ModelRef(scope=run.model_scope, version=run.model_version),
        status=run.status,
        n_reference=run.n_reference,
        n_current=run.n_current,
        drift_share=run.drift_share,
        drifted_columns=run.drifted_columns or [],
        has_report=bool(run.report_path),
        summary=run.summary,
        created_at=run.created_at,
    )


@router.post("/reload")
def reload_models(scoring: ScoringDep, settings: SettingsDep) -> dict:
    """Check the model store for new champions now, instead of waiting for the refresh."""
    return {
        "champions": scoring.reload(),
        "note": "This API worker checked now. Other workers check every "
        f"{settings.model_refresh_seconds:g} seconds.",
    }


@router.get("/tenants", response_model=list[TenantOut])
def tenants(session: SessionDep) -> list[TenantOut]:
    return [
        TenantOut(
            slug=t.slug, name=t.name, model_scope=t.model_scope, model_decision=t.model_decision
        )
        for t in all_tenants(session)
    ]


@router.get("/alerts", response_model=list[AlertOut])
def alerts(session: SessionDep) -> list[AlertOut]:
    rows = session.execute(
        select(Alert, Tenant.slug)
        .join(Tenant, Tenant.id == Alert.tenant_id, isouter=True)
        .order_by(Alert.id.desc())
        .limit(100)
    ).all()
    return [alert_out(alert, slug) for alert, slug in rows]


@router.get("/drift-runs", response_model=list[DriftRunOut])
def drift_runs(session: SessionDep) -> list[DriftRunOut]:
    rows = session.execute(
        select(DriftRun, Tenant.slug)
        .join(Tenant, Tenant.id == DriftRun.tenant_id)
        .order_by(DriftRun.id.desc())
        .limit(100)
    ).all()
    return [drift_run_out(run, slug) for run, slug in rows]


@router.post("/drift-runs", response_model=list[DriftRunOut])
def run_drift_checks(
    session: SessionDep, scoring: ScoringDep, settings: SettingsDep
) -> list[DriftRunOut]:
    """Run the monitoring checks for every tenant now (the scheduler also runs them)."""
    results = []
    for tenant in all_tenants(session):
        if tenant.slug == "benchmark":
            continue
        run = run_monitoring(session, scoring, settings, tenant)
        results.append(drift_run_out(run, tenant.slug))
    session.commit()
    return results


@router.get("/drift-runs/{run_id}/report", response_class=FileResponse)
def drift_report(run_id: int, session: SessionDep, settings: SettingsDep) -> FileResponse:
    run = session.get(DriftRun, run_id)
    if run is None or not run.report_path:
        raise ApiError(404, "report_not_found", "This drift run has no report.")
    root = (settings.reports_dir / "drift").resolve()
    path = (settings.reports_dir / run.report_path).resolve()
    if root not in path.parents or not path.is_file():
        raise ApiError(404, "report_not_found", "The report file is missing.")
    return FileResponse(path, media_type="text/html")


@router.get("/promotions", response_model=list[PromotionOut])
def promotions(session: SessionDep) -> list[PromotionOut]:
    rows = session.scalars(select(Promotion).order_by(Promotion.id.desc()).limit(100)).all()
    return [
        PromotionOut(
            id=p.id,
            scope=p.scope,
            action=p.action,
            accepted=p.accepted,
            challenger_version=p.challenger_version,
            champion_before=p.champion_before,
            champion_after=p.champion_after,
            reasons=p.reasons or [],
            metrics=p.metrics,
            note=p.note,
            created_at=p.created_at,
        )
        for p in rows
    ]
