"""Queries shared by the API, the worker and the command line."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import pandas as pd
from sqlalchemy import insert, select, text
from sqlalchemy.orm import Session

from leadscore.db.models import BATCH_ROWS, Lead, Prediction, Tenant


def hash_api_key(key: str) -> str:
    """API keys are long random strings, so a plain SHA-256 is enough (no salt or slow hash
    needed, unlike passwords, which are short and guessable)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def tenant_by_key(session: Session, key: str) -> Tenant | None:
    return session.scalar(select(Tenant).where(Tenant.api_key_hash == hash_api_key(key)))


def tenant_by_slug(session: Session, slug: str) -> Tenant | None:
    return session.scalar(select(Tenant).where(Tenant.slug == slug))


def all_tenants(session: Session) -> list[Tenant]:
    return list(session.scalars(select(Tenant).order_by(Tenant.slug)))


def lead_by_external_id(session: Session, tenant_id: int, external_id: str) -> Lead | None:
    """Every lead lookup includes the tenant: there is no way to fetch a lead by ID alone."""
    return session.scalar(
        select(Lead).where(Lead.tenant_id == tenant_id, Lead.external_id == external_id)
    )


def labeled_leads_frame(session: Session, tenant_ids: Sequence[int] | None = None) -> pd.DataFrame:
    """Leads with a known outcome, as a training frame: attributes + external_id, tenant,
    converted."""
    query = (
        select(Lead.external_id, Lead.attributes, Lead.converted, Tenant.slug)
        .join(Tenant, Tenant.id == Lead.tenant_id)
        .where(Lead.converted.is_not(None))
        .order_by(Lead.id)
    )
    if tenant_ids is not None:
        query = query.where(Lead.tenant_id.in_(list(tenant_ids)))
    rows = session.execute(query).all()
    records = [
        {**attributes, "external_id": external_id, "converted": int(converted), "tenant": slug}
        for external_id, attributes, converted, slug in rows
    ]
    return pd.DataFrame.from_records(records)


def insert_predictions(session: Session, rows: list[dict]) -> None:
    """Insert predictions.

    Every score made through the API is recorded, even an exact repeat: the predictions table
    is the log of what the system answered, with each call's latency and time. Rows written by
    a batch job skip any (lead, model, input) a batch job already recorded, so rerunning a job
    adds nothing. That uses the database's own "ON CONFLICT DO NOTHING" on a unique index that
    covers batch rows only, so it stays correct even when two workers process the same chunk.
    """
    api_rows = [row for row in rows if row.get("batch_job_id") is None]
    batch_rows = [row for row in rows if row.get("batch_job_id") is not None]
    if api_rows:
        session.execute(insert(Prediction), api_rows)
    if not batch_rows:
        return
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
    else:  # pragma: no cover - only the two databases above are supported
        raise RuntimeError(f"Unsupported database: {dialect}")
    statement = dialect_insert(Prediction).on_conflict_do_nothing(
        index_elements=["lead_id", "model_scope", "model_version", "input_hash"],
        index_where=text(BATCH_ROWS),
    )
    session.execute(statement, batch_rows)
