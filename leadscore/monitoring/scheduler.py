"""A deliberately simple scheduler: run the monitoring checks for every tenant, then sleep.

A cron container or a workflow tool would also work; a loop is enough for one job and is
easy to read. Each tenant is checked in its own transaction, so one failure doesn't stop the
others.
"""

from __future__ import annotations

import logging
import time

from sqlalchemy.orm import Session, sessionmaker

from leadscore.config import Settings
from leadscore.db.models import Tenant
from leadscore.db.repo import all_tenants
from leadscore.db.session import session_scope
from leadscore.monitoring.drift import drift_run_dict, run_monitoring
from leadscore.scoring import NoModelAvailable, ScoringService

log = logging.getLogger(__name__)


def run_once(
    session_factory: sessionmaker[Session], scoring: ScoringService, settings: Settings
) -> list[dict]:
    with session_scope(session_factory) as session:
        tenant_ids = [t.id for t in all_tenants(session) if t.slug != "benchmark"]
    results = []
    for tenant_id in tenant_ids:
        try:
            with session_scope(session_factory) as session:
                tenant = session.get(Tenant, tenant_id)
                run = run_monitoring(session, scoring, settings, tenant)
                results.append({"tenant": tenant.slug, **drift_run_dict(run)})
                log.info(
                    "Monitoring %s: %s (drift share %s, %s rows)",
                    tenant.slug,
                    run.status,
                    run.drift_share,
                    run.n_current,
                )
        except NoModelAvailable:
            log.warning("No model available yet; skipping monitoring")
            break
        except Exception:
            log.exception("Monitoring failed for tenant %s", tenant_id)
    return results


def run_forever(
    session_factory: sessionmaker[Session], scoring: ScoringService, settings: Settings
) -> None:
    log.info("Scheduler started: checks every %s seconds", settings.scheduler_interval_seconds)
    while True:
        run_once(session_factory, scoring, settings)
        time.sleep(settings.scheduler_interval_seconds)
