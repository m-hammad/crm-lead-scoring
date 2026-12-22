"""Database tables (SQLAlchemy 2 ORM). Every schema change goes through an Alembic migration."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# JSONB on PostgreSQL, plain JSON on SQLite (used by the tests).
JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC)


# Conditions of the two partial unique indexes below (migration 0002 creates the same ones).
BATCH_ROWS = "batch_job_id IS NOT NULL"
ACTIVE_JOBS = "status IN ('queued', 'running')"


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    """A client company using the CRM."""

    __tablename__ = "tenants"

    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    # SHA-256 of the tenant's API key. The key itself is never stored.
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    # Which model scores this tenant: "global" or the tenant's own slug.
    model_scope: Mapped[str] = mapped_column(String(64), default="global")
    model_decision: Mapped[dict | None] = mapped_column(JSONType)  # why that scope was chosen
    data_source: Mapped[str | None] = mapped_column(String(32))  # "kaggle" or "synthetic"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Lead(Base):
    """A lead as the scoring service knows it: only fields that exist when it is scored."""

    __tablename__ = "leads"
    __table_args__ = (
        UniqueConstraint("tenant_id", "external_id", name="uq_leads_tenant_external_id"),
        Index("ix_leads_tenant_latest_score", "tenant_id", "latest_score"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    external_id: Mapped[str] = mapped_column(String(100))  # the CRM's own ID for the lead
    display_name: Mapped[str | None] = mapped_column(String(200))
    attributes: Mapped[dict] = mapped_column(JSONType)
    converted: Mapped[int | None] = mapped_column(Integer)  # the outcome, once known
    outcome_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Denormalized latest score, so the CRM can sort thousands of leads cheaply.
    latest_score: Mapped[float | None] = mapped_column(Float)
    latest_band: Mapped[str | None] = mapped_column(String(8))
    latest_model: Mapped[str | None] = mapped_column(String(100))
    scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class BatchJob(Base):
    """A request to rescore all of one tenant's leads, processed in chunks by the worker."""

    __tablename__ = "batch_jobs"
    __table_args__ = (
        # At most one queued or running job per tenant, enforced by the database: when two
        # "Rescore all leads" requests race, the second insert fails (see batch.create_job).
        Index(
            "uq_batch_jobs_one_active_per_tenant",
            "tenant_id",
            unique=True,
            postgresql_where=text(ACTIVE_JOBS),
            sqlite_where=text(ACTIVE_JOBS),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    # queued -> running -> succeeded | completed_with_errors | failed
    status: Mapped[str] = mapped_column(String(32), default="queued")
    total: Mapped[int] = mapped_column(Integer, default=0)
    processed: Mapped[int] = mapped_column(Integer, default=0)
    failed_leads: Mapped[int] = mapped_column(Integer, default=0)
    chunks_total: Mapped[int] = mapped_column(Integer, default=0)
    chunks_done: Mapped[int] = mapped_column(Integer, default=0)
    chunks_failed: Mapped[int] = mapped_column(Integer, default=0)
    retries: Mapped[int] = mapped_column(Integer, default=0)
    runs: Mapped[int] = mapped_column(Integer, default=0)  # how many times the job was started
    model_scope: Mapped[str | None] = mapped_column(String(64))
    model_version: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Prediction(Base):
    """Every score the system produced, with its inputs, reasons, model and latency.

    Scores made through the API are all kept, even exact repeats. Rows written by batch jobs
    are unique per (lead, model, input), so rerunning a job inserts nothing new."""

    __tablename__ = "predictions"
    __table_args__ = (
        Index(
            "uq_predictions_batch_lead_model_input",
            "lead_id",
            "model_scope",
            "model_version",
            "input_hash",
            unique=True,
            postgresql_where=text(BATCH_ROWS),
            sqlite_where=text(BATCH_ROWS),
        ),
        Index("ix_predictions_tenant_created", "tenant_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    # Empty for one-off scores of leads the service doesn't store.
    lead_id: Mapped[int | None] = mapped_column(
        ForeignKey("leads.id", ondelete="CASCADE"), index=True
    )
    # Set when a batch job wrote the row; empty for scores made through the API.
    batch_job_id: Mapped[int | None] = mapped_column(
        ForeignKey("batch_jobs.id", ondelete="SET NULL")
    )
    model_scope: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    input_hash: Mapped[str] = mapped_column(String(64))
    features: Mapped[dict] = mapped_column(JSONType)  # the inputs, kept for drift monitoring
    probability: Mapped[float] = mapped_column(Float)
    band: Mapped[str] = mapped_column(String(8))
    reasons: Mapped[list] = mapped_column(JSONType)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Promotion(Base):
    """Every change (or refused change) of a scope's champion model, with the reasons."""

    __tablename__ = "promotions"

    id: Mapped[int] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(64), index=True)
    action: Mapped[str] = mapped_column(String(16))  # gate | manual | rollback
    accepted: Mapped[bool] = mapped_column(Boolean)
    challenger_version: Mapped[str | None] = mapped_column(String(32))
    champion_before: Mapped[str | None] = mapped_column(String(32))
    champion_after: Mapped[str | None] = mapped_column(String(32))
    reasons: Mapped[list] = mapped_column(JSONType)
    metrics: Mapped[dict | None] = mapped_column(JSONType)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DriftRun(Base):
    """One drift check for one tenant: recent scoring inputs vs the model's training data."""

    __tablename__ = "drift_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"), index=True)
    model_scope: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))  # ok | drift | skipped
    n_reference: Mapped[int] = mapped_column(Integer, default=0)
    n_current: Mapped[int] = mapped_column(Integer, default=0)
    drift_share: Mapped[float | None] = mapped_column(Float)
    drifted_columns: Mapped[list] = mapped_column(JSONType, default=list)
    report_path: Mapped[str | None] = mapped_column(String(300))
    summary: Mapped[dict | None] = mapped_column(JSONType)
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int | None] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(32))  # data_drift | performance
    severity: Mapped[str] = mapped_column(String(16), default="warning")
    message: Mapped[str] = mapped_column(Text)
    details: Mapped[dict | None] = mapped_column(JSONType)
    drift_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("drift_runs.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
