"""Batch rescoring: score all of one tenant's leads in chunks.

Safe to repeat. Running the same job again (an RQ retry, a crashed worker) can't create
duplicate predictions, because each batch prediction is keyed by (lead, model version, input
hash) and inserted with "ON CONFLICT DO NOTHING". The database also allows only one queued or
running job per tenant, so two clicks on "Rescore all leads" can't start two jobs.
A chunk that fails is retried with backoff; if it keeps failing, it is recorded and the job
moves on, so one bad chunk can't fail the whole job.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from leadscore.config import Settings
from leadscore.db.models import BatchJob, Lead, Tenant, utcnow
from leadscore.db.session import session_scope
from leadscore.scoring import ScoredLead, ScoringService, record_scores, score_records
from leadscore.training.bundle import ModelBundle

log = logging.getLogger(__name__)

ACTIVE_STATUSES = ("queued", "running")
# A job still queued or running this long after it was created was abandoned: its worker
# crashed, or its queue entry was lost when Redis restarted.
STALE_AFTER = timedelta(minutes=30)
ChunkScorer = Callable[[ModelBundle, list[dict]], list[ScoredLead]]


class BatchRunner:
    """Something that starts a batch job: RQ in production, inline in tests and the CLI."""

    def submit(self, job_id: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class BatchSummary:
    job_id: int
    status: str
    total: int
    chunks: int
    seconds: float
    retries: int
    failed_chunks: int
    chunk_seconds: list[float] = field(default_factory=list)

    @property
    def leads_per_second(self) -> float:
        return self.total / self.seconds if self.seconds > 0 else 0.0


def _process_chunk(
    session: Session,
    job_id: int,
    tenant_id: int,
    bundle: ModelBundle,
    lead_ids: list[int],
    score_chunk: ChunkScorer,
) -> None:
    rows = session.execute(
        select(Lead.id, Lead.attributes).where(Lead.id.in_(lead_ids), Lead.tenant_id == tenant_id)
    ).all()
    started = time.perf_counter()
    scored = score_chunk(bundle, [attributes for _, attributes in rows])
    per_lead_ms = (time.perf_counter() - started) * 1000 / max(len(rows), 1)
    record_scores(session, tenant_id, scored, [lead_id for lead_id, _ in rows], per_lead_ms, job_id)
    # Progress is updated in the same transaction as the predictions, so it never runs ahead.
    session.execute(
        update(BatchJob)
        .where(BatchJob.id == job_id)
        .values(processed=BatchJob.processed + len(rows), chunks_done=BatchJob.chunks_done + 1)
    )


def run_batch_job(
    job_id: int,
    session_factory: sessionmaker[Session],
    scoring: ScoringService,
    settings: Settings,
    score_chunk: ChunkScorer = score_records,
) -> BatchSummary:
    started = time.perf_counter()
    with session_scope(session_factory) as session:
        job = session.get(BatchJob, job_id)
        if job is None:
            raise ValueError(f"Batch job {job_id} does not exist")
        tenant = session.get(Tenant, job.tenant_id)
        # One model for the whole job, even if a promotion happens halfway through.
        bundle = scoring.bundle_for_scope(tenant.model_scope)
        lead_ids = list(
            session.scalars(select(Lead.id).where(Lead.tenant_id == tenant.id).order_by(Lead.id))
        )
        size = settings.batch_chunk_size
        chunks = [lead_ids[i : i + size] for i in range(0, len(lead_ids), size)]
        tenant_id = tenant.id
        job.status = "running"
        job.started_at = utcnow()
        job.finished_at = None
        job.runs += 1
        job.total = len(lead_ids)
        job.processed = job.chunks_done = job.chunks_failed = job.failed_leads = 0
        job.chunks_total = len(chunks)
        job.model_scope, job.model_version = bundle.scope, bundle.version
        job.error = None

    retries = failed = 0
    chunk_seconds: list[float] = []
    errors: list[str] = []
    for index, chunk in enumerate(chunks):
        attempt = 0
        chunk_started = time.perf_counter()
        while True:
            try:
                with session_scope(session_factory) as session:
                    _process_chunk(session, job_id, tenant_id, bundle, chunk, score_chunk)
                break
            except Exception as exc:  # noqa: BLE001 - any failure is retried, then recorded
                attempt += 1
                if attempt > settings.batch_max_retries:
                    failed += 1
                    errors.append(f"chunk {index + 1}: {type(exc).__name__}: {exc}"[:500])
                    log.error("Batch job %s: chunk %s failed for good: %s", job_id, index + 1, exc)
                    with session_scope(session_factory) as session:
                        session.execute(
                            update(BatchJob)
                            .where(BatchJob.id == job_id)
                            .values(
                                chunks_failed=BatchJob.chunks_failed + 1,
                                failed_leads=BatchJob.failed_leads + len(chunk),
                                error="\n".join(errors[-5:]),
                            )
                        )
                    break
                retries += 1
                log.warning("Batch job %s: chunk %s failed (%s), retrying", job_id, index + 1, exc)
                with session_scope(session_factory) as session:
                    session.execute(
                        update(BatchJob)
                        .where(BatchJob.id == job_id)
                        .values(retries=BatchJob.retries + 1)
                    )
                time.sleep(settings.batch_retry_backoff_seconds * 2 ** (attempt - 1))
        chunk_seconds.append(time.perf_counter() - chunk_started)

    if failed == 0:
        status = "succeeded"
    elif failed == len(chunks):
        status = "failed"
    else:
        status = "completed_with_errors"
    with session_scope(session_factory) as session:
        job = session.get(BatchJob, job_id)
        job.status = status
        job.finished_at = utcnow()

    return BatchSummary(
        job_id=job_id,
        status=status,
        total=len(lead_ids),
        chunks=len(chunks),
        seconds=time.perf_counter() - started,
        retries=retries,
        failed_chunks=failed,
        chunk_seconds=chunk_seconds,
    )


class InlineBatchRunner(BatchRunner):
    """Runs the job immediately, in this process. Used by tests and command-line tools."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        scoring: ScoringService,
        settings: Settings,
        score_chunk: ChunkScorer = score_records,
    ):
        self.session_factory = session_factory
        self.scoring = scoring
        self.settings = settings
        self.score_chunk = score_chunk
        self.summaries: list[BatchSummary] = []

    def submit(self, job_id: int) -> None:
        self.summaries.append(
            run_batch_job(
                job_id, self.session_factory, self.scoring, self.settings, self.score_chunk
            )
        )


def active_job(session: Session, tenant_id: int) -> BatchJob | None:
    """The tenant's queued or running job, unless it was created more than STALE_AFTER ago."""
    return session.scalar(
        select(BatchJob)
        .where(
            BatchJob.tenant_id == tenant_id,
            BatchJob.status.in_(ACTIVE_STATUSES),
            BatchJob.created_at > utcnow() - STALE_AFTER,
        )
        .order_by(BatchJob.id.desc())
        .limit(1)
    )


def create_job(session: Session, tenant: Tenant) -> BatchJob:
    """Add a queued job for the tenant.

    The database allows one queued or running job per tenant (a partial unique index). If two
    requests race, the second insert raises IntegrityError, and the API returns the job the
    first request created. An abandoned job (queued or running for longer than STALE_AFTER) is
    marked failed first, so it can't block rescoring for good.
    """
    now = utcnow()
    session.execute(
        update(BatchJob)
        .where(
            BatchJob.tenant_id == tenant.id,
            BatchJob.status.in_(ACTIVE_STATUSES),
            BatchJob.created_at <= now - STALE_AFTER,
        )
        .values(
            status="failed",
            finished_at=now,
            error="Abandoned: still queued or running 30 minutes after it was created.",
        )
        .execution_options(synchronize_session=False)
    )
    total = session.query(Lead).filter(Lead.tenant_id == tenant.id).count()
    job = BatchJob(tenant_id=tenant.id, status="queued", total=total)
    session.add(job)
    session.flush()  # raises IntegrityError if the tenant already has an active job
    return job
