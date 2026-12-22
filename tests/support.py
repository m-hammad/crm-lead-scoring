"""Helpers shared by the tests (fixtures are in conftest.py)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import insert
from sqlalchemy.orm import Session, sessionmaker

from leadscore.batch import InlineBatchRunner
from leadscore.config import Settings
from leadscore.db.models import Lead, utcnow
from leadscore.registry.local import LocalModelStore
from leadscore.scoring import ScoringService, clean_attributes

TENANT_KEYS = {
    "client-a": "test-key-a",
    "client-b": "test-key-b",
    "client-c": "test-key-c",
    "client-d": "test-key-d",
}
ADMIN_KEY = "test-admin-key"
ADMIN_HEADERS = {"X-Admin-Key": ADMIN_KEY}

EXAMPLE_LEAD = {
    "lead_origin": "Landing Page Submission",
    "lead_source": "Google",
    "do_not_email": "No",
    "total_visits": 5,
    "total_time_spent_on_website": 1200,
    "page_views_per_visit": 2.5,
    "current_occupation": "Working Professional",
    "what_matters_most": "Better Career Prospects",
    "city": "Mumbai",
}


def headers(slug: str) -> dict[str, str]:
    return {"X-API-Key": TENANT_KEYS[slug]}


def make_settings(root: Path, **overrides) -> Settings:
    values: dict = {
        "_env_file": None,  # never read the developer's .env in tests
        "database_url": f"sqlite:///{(root / 'test.db').as_posix()}",
        "artifacts_dir": root / "artifacts",
        "reports_dir": root / "reports",
        "data_path": root / "no-such-dir" / "Leads.csv",
        "synthetic_data_path": root / "synthetic.csv",
        "model_store": "local",
        "tenant_api_keys": ",".join(f"{slug}:{key}" for slug, key in TENANT_KEYS.items()),
        "admin_api_key": ADMIN_KEY,
        "batch_chunk_size": 100,
        "batch_retry_backoff_seconds": 0.0,
        "model_refresh_seconds": 0.0,
    }
    values.update(overrides)
    return Settings(**values)


def add_leads(
    session: Session, tenant_id: int, frame: pd.DataFrame, labeled: bool = True, prefix: str = ""
) -> None:
    now = utcnow()
    session.execute(
        insert(Lead),
        [
            {
                "tenant_id": tenant_id,
                "external_id": prefix + str(record["prospect_id"]),
                "display_name": f"Lead {i}",
                "attributes": clean_attributes(record),
                "converted": int(record["converted"]) if labeled else None,
                "outcome_at": now if labeled else None,
                "created_at": now,
                "updated_at": now,
            }
            for i, record in enumerate(frame.to_dict(orient="records"))
        ],
    )


@dataclass
class Env:
    settings: Settings
    factory: sessionmaker[Session]
    store: LocalModelStore
    scoring: ScoringService
    runner: InlineBatchRunner
    client: TestClient
    tenant_ids: dict[str, int]
