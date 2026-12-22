"""Tenant endpoints. Every query is filtered by the tenant taken from the API key."""

from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import APIRouter, Path, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from leadscore.api.deps import ApiError, ScoringDep, SessionDep, TenantDep
from leadscore.api.schemas import (
    AlertOut,
    Band,
    BatchJobOut,
    LeadDetail,
    LeadList,
    LeadOut,
    LeadUpsert,
    ModelOut,
    ModelRef,
    PredictionOut,
    ScoreRequest,
    ScoreResponse,
    TenantOut,
)
from leadscore.batch import active_job, create_job
from leadscore.db.models import Alert, BatchJob, Lead, Prediction, Tenant, utcnow
from leadscore.db.repo import lead_by_external_id
from leadscore.registry.base import GLOBAL_SCOPE
from leadscore.scoring import clean_attributes, record_scores, score_records

log = logging.getLogger(__name__)
router = APIRouter()

ExternalId = Annotated[str, Path(min_length=1, max_length=100, description="The CRM's lead ID")]


def lead_out(lead: Lead) -> LeadOut:
    return LeadOut(
        external_id=lead.external_id,
        display_name=lead.display_name,
        attributes=lead.attributes,
        converted=lead.converted,
        latest_score=lead.latest_score,
        latest_band=lead.latest_band,
        latest_model=lead.latest_model,
        scored_at=lead.scored_at,
        created_at=lead.created_at,
    )


def job_out(job: BatchJob) -> BatchJobOut:
    return BatchJobOut(
        id=job.id,
        status=job.status,
        total=job.total,
        processed=job.processed,
        progress=round(job.processed / job.total, 4) if job.total else 0.0,
        failed_leads=job.failed_leads,
        chunks_total=job.chunks_total,
        chunks_done=job.chunks_done,
        chunks_failed=job.chunks_failed,
        retries=job.retries,
        runs=job.runs,
        model=ModelRef(scope=job.model_scope, version=job.model_version)
        if job.model_version
        else None,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def alert_out(alert: Alert, tenant_slug: str | None) -> AlertOut:
    return AlertOut(
        id=alert.id,
        tenant=tenant_slug,
        kind=alert.kind,
        severity=alert.severity,
        message=alert.message,
        details=alert.details,
        drift_run_id=alert.drift_run_id,
        created_at=alert.created_at,
    )


def _upsert_lead(
    session: SessionDep,
    tenant: Tenant,
    external_id: str,
    attributes: dict,
    display_name: str | None = None,
    converted: int | None = None,
) -> Lead:
    lead = lead_by_external_id(session, tenant.id, external_id)
    now = utcnow()
    if lead is None:
        lead = Lead(
            tenant_id=tenant.id,
            external_id=external_id,
            attributes=attributes,
            created_at=now,
            updated_at=now,
        )
        session.add(lead)
    else:
        lead.attributes = attributes
    if display_name is not None:
        lead.display_name = display_name
    if converted is not None and lead.converted != converted:
        lead.converted = converted
        lead.outcome_at = now
    session.flush()
    return lead


def _score(
    session: SessionDep,
    scoring: ScoringDep,
    tenant: Tenant,
    attributes: dict,
    lead: Lead | None,
) -> ScoreResponse:
    bundle = scoring.bundle_for_scope(tenant.model_scope)
    started = time.perf_counter()
    result = score_records(bundle, [attributes])[0]
    latency_ms = (time.perf_counter() - started) * 1000
    record_scores(session, tenant.id, [result], [lead.id if lead else None], latency_ms)
    session.commit()
    return ScoreResponse(
        probability=result.probability,
        band=result.band,
        reasons=result.reasons,
        model=ModelRef(scope=result.model_scope, version=result.model_version),
        latency_ms=round(latency_ms, 2),
        external_id=lead.external_id if lead else None,
    )


@router.get("/v1/me", response_model=TenantOut, tags=["tenant"])
def me(tenant: TenantDep) -> TenantOut:
    return TenantOut(
        slug=tenant.slug,
        name=tenant.name,
        model_scope=tenant.model_scope,
        model_decision=tenant.model_decision,
    )


@router.post("/v1/score", response_model=ScoreResponse, tags=["scoring"])
def score(
    body: ScoreRequest, tenant: TenantDep, session: SessionDep, scoring: ScoringDep
) -> ScoreResponse:
    """Score one lead: probability, band, the top 3 reasons and the model version."""
    attributes = clean_attributes(body.lead.model_dump(exclude_none=True))
    lead = _upsert_lead(session, tenant, body.external_id, attributes) if body.external_id else None
    return _score(session, scoring, tenant, attributes, lead)


@router.get("/v1/leads", response_model=LeadList, tags=["leads"])
def list_leads(
    tenant: TenantDep,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    band: Band | None = None,
) -> LeadList:
    """The tenant's leads, highest score first."""
    query = select(Lead).where(Lead.tenant_id == tenant.id)
    if band:
        query = query.where(Lead.latest_band == band)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    leads = session.scalars(
        query.order_by(Lead.latest_score.desc().nulls_last(), Lead.id).limit(limit).offset(offset)
    ).all()
    counts = dict(
        session.execute(
            select(Lead.latest_band, func.count())
            .where(Lead.tenant_id == tenant.id)
            .group_by(Lead.latest_band)
        ).all()
    )
    band_counts = {b: int(counts.get(b, 0)) for b in ("hot", "warm", "cold")}
    band_counts["unscored"] = int(counts.get(None, 0))
    return LeadList(
        total=total,
        limit=limit,
        offset=offset,
        band_counts=band_counts,
        items=[lead_out(lead) for lead in leads],
    )


@router.get("/v1/leads/{external_id}", response_model=LeadDetail, tags=["leads"])
def get_lead(external_id: ExternalId, tenant: TenantDep, session: SessionDep) -> LeadDetail:
    lead = lead_by_external_id(session, tenant.id, external_id)
    if lead is None:
        # Same answer whether the lead doesn't exist or belongs to another tenant.
        raise ApiError(404, "lead_not_found", "No lead with this ID exists for your company.")
    prediction = session.scalar(
        select(Prediction)
        .where(Prediction.lead_id == lead.id, Prediction.tenant_id == tenant.id)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .limit(1)
    )
    latest = None
    if prediction is not None:
        latest = PredictionOut(
            probability=prediction.probability,
            band=prediction.band,
            reasons=prediction.reasons,
            model=ModelRef(scope=prediction.model_scope, version=prediction.model_version),
            latency_ms=prediction.latency_ms,
            created_at=prediction.created_at,
        )
    return LeadDetail(**lead_out(lead).model_dump(), latest_prediction=latest)


@router.put("/v1/leads/{external_id}", response_model=LeadOut, tags=["leads"])
def put_lead(
    external_id: ExternalId, body: LeadUpsert, tenant: TenantDep, session: SessionDep
) -> LeadOut:
    """Create or replace a lead (the CRM pushes new and changed leads here)."""
    attributes = clean_attributes(body.lead.model_dump(exclude_none=True))
    lead = _upsert_lead(session, tenant, external_id, attributes, body.display_name, body.converted)
    session.commit()
    return lead_out(lead)


@router.post("/v1/leads/{external_id}/score", response_model=ScoreResponse, tags=["scoring"])
def score_lead(
    external_id: ExternalId, tenant: TenantDep, session: SessionDep, scoring: ScoringDep
) -> ScoreResponse:
    """Score a stored lead now with the tenant's current champion model."""
    lead = lead_by_external_id(session, tenant.id, external_id)
    if lead is None:
        raise ApiError(404, "lead_not_found", "No lead with this ID exists for your company.")
    return _score(session, scoring, tenant, lead.attributes, lead)


@router.post("/v1/batch-jobs", response_model=BatchJobOut, status_code=202, tags=["batch"])
def create_batch_job(
    request: Request, response: Response, tenant: TenantDep, session: SessionDep
) -> BatchJobOut:
    """Queue a job that rescores all of this tenant's leads. If one is already queued or
    running, that job is returned instead of starting a second one."""
    active = active_job(session, tenant.id)
    if active is not None:
        response.status_code = 200
        return job_out(active)
    try:
        job = create_job(session, tenant)
        session.commit()
    except IntegrityError:
        # Another request created a job between the check above and this insert; the
        # database's unique index refused the second one. Return the job that won.
        session.rollback()
        active = active_job(session, tenant.id)
        if active is None:
            raise
        response.status_code = 200
        return job_out(active)
    try:
        request.app.state.batch_runner.submit(job.id)
    except Exception as exc:
        log.exception("Could not queue batch job %s", job.id)
        job.status = "failed"
        job.error = "The job could not be queued."
        session.commit()
        raise ApiError(
            503, "queue_unavailable", "The job queue is not reachable. Try again."
        ) from exc
    session.refresh(job)
    return job_out(job)


@router.get("/v1/batch-jobs", response_model=list[BatchJobOut], tags=["batch"])
def list_batch_jobs(tenant: TenantDep, session: SessionDep) -> list[BatchJobOut]:
    jobs = session.scalars(
        select(BatchJob)
        .where(BatchJob.tenant_id == tenant.id)
        .order_by(BatchJob.id.desc())
        .limit(10)
    ).all()
    return [job_out(job) for job in jobs]


@router.get("/v1/batch-jobs/{job_id}", response_model=BatchJobOut, tags=["batch"])
def get_batch_job(job_id: int, tenant: TenantDep, session: SessionDep) -> BatchJobOut:
    job = session.scalar(
        select(BatchJob).where(BatchJob.id == job_id, BatchJob.tenant_id == tenant.id)
    )
    if job is None:
        raise ApiError(404, "job_not_found", "No batch job with this ID exists for your company.")
    return job_out(job)


@router.get("/v1/model", response_model=ModelOut, tags=["tenant"])
def model_info(tenant: TenantDep, scoring: ScoringDep) -> ModelOut:
    """The model that currently scores this tenant's leads."""
    bundle = scoring.bundle_for_scope(tenant.model_scope)
    because = (tenant.model_decision or {}).get("reason")
    if tenant.model_scope != GLOBAL_SCOPE and bundle.scope == GLOBAL_SCOPE:
        because = "The tenant's own model is unavailable, so the global model is used."
    return ModelOut(
        scope=bundle.scope,
        version=bundle.version,
        kind=bundle.kind,
        trained_at=bundle.trained_at,
        data_source=bundle.data_source,
        calibrated=bundle.calibrator is not None,
        band_thresholds=bundle.band_thresholds,
        features=bundle.spec.columns,
        test_metrics=bundle.metrics.get("test"),
        served_because=because,
    )


@router.get("/v1/alerts", response_model=list[AlertOut], tags=["tenant"])
def tenant_alerts(tenant: TenantDep, session: SessionDep) -> list[AlertOut]:
    alerts = session.scalars(
        select(Alert).where(Alert.tenant_id == tenant.id).order_by(Alert.id.desc()).limit(50)
    ).all()
    return [alert_out(a, tenant.slug) for a in alerts]
