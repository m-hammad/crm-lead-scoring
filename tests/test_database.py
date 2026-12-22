"""Migrations match the models; seeding is idempotent and needs the keys from .env."""

from __future__ import annotations

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import func, select, text

from leadscore.config import PROJECT_ROOT
from leadscore.data.load import LeadDataset
from leadscore.db.models import Base, Lead
from leadscore.db.session import make_engine
from leadscore.seed import SeedError, seed_leads, sync_tenants


def test_migrations_create_exactly_the_model_schema(settings):
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = settings.database_url
    command.upgrade(config, "head")
    engine = make_engine(settings.database_url)
    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    engine.dispose()
    assert diff == []


def test_migration_0002_keeps_the_newest_active_job_and_allows_repeated_api_scores(settings):
    """Upgrading a database that already has data: two active jobs for one tenant (a crashed
    worker left one behind) would block the new unique index, so the older one is failed."""
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = settings.database_url
    command.upgrade(config, "0001")
    engine = make_engine(settings.database_url)
    job_columns = (
        "tenant_id, status, total, processed, failed_leads, chunks_total, chunks_done, "
        "chunks_failed, retries, runs, created_at"
    )
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO tenants (slug, name, api_key_hash, model_scope, created_at) "
                "VALUES ('client-a', 'A', 'hash', 'global', '2026-12-18 10:00:00')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO leads (tenant_id, external_id, attributes, created_at, updated_at) "
                "VALUES (1, 'crm-1', '{}', '2026-12-18 10:00:00', '2026-12-18 10:00:00')"
            )
        )
        for status in ("running", "queued", "succeeded"):
            connection.execute(
                text(
                    f"INSERT INTO batch_jobs ({job_columns}) "
                    f"VALUES (1, '{status}', 0, 0, 0, 0, 0, 0, 0, 0, '2026-12-18 10:00:00')"
                )
            )
    command.upgrade(config, "head")
    prediction = (
        "INSERT INTO predictions (tenant_id, lead_id, model_scope, model_version, input_hash, "
        "features, probability, band, reasons, created_at) VALUES (1, 1, 'global', '1', 'h', "
        "'{}', 0.5, 'warm', '[]', '2026-12-18 10:00:00')"
    )
    with engine.begin() as connection:
        statuses = connection.execute(text("SELECT status FROM batch_jobs ORDER BY id")).all()
        assert [s for (s,) in statuses] == ["failed", "queued", "succeeded"]
        # The same stored lead, model and inputs twice, from the API: 0001 refused this.
        connection.execute(text(prediction))
        connection.execute(text(prediction))
    command.downgrade(config, "0001")  # the way back keeps the first of the two
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM predictions")).scalar() == 1
    engine.dispose()


def test_seeding_needs_a_key_for_every_tenant(settings, session_factory):
    incomplete = settings.model_copy(update={"tenant_api_keys": "client-a:only-one"})
    with session_factory() as session, pytest.raises(SeedError, match="init-env"):
        sync_tenants(session, incomplete, "synthetic")


def test_seeding_twice_adds_the_leads_once(settings, session_factory, leads_frame):
    dataset = LeadDataset(leads_frame, "synthetic", None)
    with session_factory() as session:
        tenants = sync_tenants(session, settings, "synthetic")
        first = seed_leads(session, tenants, dataset, settings)
        session.commit()
    with session_factory() as session:
        tenants = sync_tenants(session, settings, "synthetic")
        second = seed_leads(session, tenants, dataset, settings)
        count = session.scalar(select(func.count()).select_from(Lead))
    assert first["seeded"] == len(leads_frame) == count
    assert second["seeded"] == 0
    assert (settings.reports_dir / "phase2" / "tenants.json").is_file()
