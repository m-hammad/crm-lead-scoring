"""Create the simulated tenants and load the demo leads into the database."""

from __future__ import annotations

from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from leadscore.config import Settings
from leadscore.data.load import LeadDataset
from leadscore.data.tenants import ALL_TENANTS, assign_tenants, tenant_summary, write_tenant_report
from leadscore.db.models import Lead, Tenant, utcnow
from leadscore.db.repo import hash_api_key, tenant_by_slug
from leadscore.registry.base import GLOBAL_SCOPE
from leadscore.scoring import clean_attributes


class SeedError(RuntimeError):
    pass


def sync_tenants(session: Session, settings: Settings, data_source: str) -> dict[str, Tenant]:
    """Create the demo tenants, or update their key hashes if the keys in .env changed."""
    keys = settings.tenant_keys()
    missing = [t.slug for t in ALL_TENANTS if t.slug not in keys]
    if missing:
        raise SeedError(
            "TENANT_API_KEYS has no key for: "
            + ", ".join(missing)
            + ". Create .env with `uv run leadscore init-env` (it generates random keys)."
        )
    tenants: dict[str, Tenant] = {}
    for spec in ALL_TENANTS:
        key_hash = hash_api_key(keys[spec.slug])
        tenant = tenant_by_slug(session, spec.slug)
        if tenant is None:
            tenant = Tenant(
                slug=spec.slug,
                name=spec.name,
                api_key_hash=key_hash,
                model_scope=GLOBAL_SCOPE,
                data_source=data_source,
            )
            session.add(tenant)
        else:
            tenant.api_key_hash = key_hash
            tenant.name = spec.name
        tenants[spec.slug] = tenant
    session.flush()
    return tenants


def seed_leads(
    session: Session, tenants: dict[str, Tenant], dataset: LeadDataset, settings: Settings
) -> dict:
    existing = session.scalar(select(func.count()).select_from(Lead)) or 0
    if existing:
        return {"seeded": 0, "note": f"{existing} leads already exist; nothing added."}
    frame = dataset.frame
    assignment = assign_tenants(frame, seed=settings.random_seed)
    now = utcnow()
    rows = []
    for record, slug in zip(frame.to_dict(orient="records"), assignment, strict=True):
        number = record.get("lead_number")
        rows.append(
            {
                "tenant_id": tenants[slug].id,
                "external_id": str(record["prospect_id"]),
                "display_name": f"Lead {int(number)}" if number == number and number else None,
                "attributes": clean_attributes(record),
                "converted": int(record["converted"]),
                "outcome_at": now,  # historical leads: the outcome is already known
                "created_at": now,
                "updated_at": now,
            }
        )
    session.execute(insert(Lead), rows)
    summary = tenant_summary(frame, assignment)
    write_tenant_report(summary, settings.reports_dir / "phase2", dataset.source)
    return {"seeded": len(rows), "tenants": summary}
