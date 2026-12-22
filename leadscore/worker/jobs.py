"""Functions the RQ worker runs. They build their own dependencies from the environment."""

from __future__ import annotations

import logging
from dataclasses import asdict
from functools import lru_cache

from sqlalchemy.orm import Session, sessionmaker

from leadscore.batch import run_batch_job as _run_batch_job
from leadscore.config import Settings, get_settings
from leadscore.db.session import make_session_factory
from leadscore.registry.factory import make_store
from leadscore.scoring import ScoringService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@lru_cache
def _context() -> tuple[Settings, sessionmaker[Session], ScoringService]:
    # Built once per worker process and reused across jobs (models stay in memory).
    settings = get_settings()
    return (
        settings,
        make_session_factory(settings.database_url),
        ScoringService(make_store(settings), settings.model_refresh_seconds),
    )


def run_batch_job(job_id: int) -> dict:
    settings, session_factory, scoring = _context()
    summary = _run_batch_job(job_id, session_factory, scoring, settings)
    result = asdict(summary)
    result.pop("chunk_seconds")
    return result
