"""Drift demo: new leads arrive from a changed market, get scored, and later get outcomes.

The simulated change (all synthetic, see DEMO_DRIFT):
- the lead mix shifts towards chat and social-media leads;
- a new auto-opening chat widget keeps visitors on the page longer, so time on site and
  visits go up. Long visits now mostly come from people who can't find what they need, so
  more time on the site slightly *lowers* the chance to convert (engagement_effect = -0.5).
The first change is pure *data drift*. The second is *concept drift*: it hurts the model
because the meaning of an input changed, which only shows up once outcomes are known.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import insert, select, update
from sqlalchemy.orm import Session

from leadscore.config import Settings
from leadscore.data.clean import clean_leads
from leadscore.data.synthetic import DriftSpec, generate_leads
from leadscore.db.models import Lead, utcnow
from leadscore.db.repo import tenant_by_slug
from leadscore.monitoring.drift import drift_run_dict, run_monitoring
from leadscore.scoring import ScoringService, clean_attributes, record_scores, score_records

DEMO_DRIFT = DriftSpec(
    origin_weights={
        "API": 0.60,
        "Landing Page Submission": 0.35,
        "Lead Add Form": 0.04,
        "Lead Import": 0.01,
    },
    source_weights={
        "Olark Chat": 0.40,
        "Facebook": 0.20,
        "Google": 0.15,
        "Direct Traffic": 0.15,
        "Organic Search": 0.10,
    },
    time_multiplier=2.5,
    visits_multiplier=1.5,
    engagement_effect=-0.5,
)


def simulate_drift(
    session: Session,
    scoring: ScoringService,
    settings: Settings,
    tenant_slug: str,
    n: int = 600,
    with_outcomes: bool = True,
    seed: int = 2026,
    now: datetime | None = None,
) -> dict:
    tenant = tenant_by_slug(session, tenant_slug)
    if tenant is None:
        raise ValueError(f"Unknown tenant '{tenant_slug}'.")
    now = now or utcnow()
    frame = clean_leads(generate_leads(n, seed=seed, drift=DEMO_DRIFT))
    stamp = now.strftime("%Y%m%d%H%M%S")

    # 1. New leads arrive. Their outcome is unknown.
    external_ids = [f"sim-{stamp}-{i:04d}" for i in range(len(frame))]
    session.execute(
        insert(Lead),
        [
            {
                "tenant_id": tenant.id,
                "external_id": external_id,
                "display_name": f"New lead {stamp[-6:]}-{i:04d} (drift demo)",
                "attributes": clean_attributes(record),
                "converted": None,
                "outcome_at": None,
                "created_at": now,
                "updated_at": now,
            }
            for i, (external_id, record) in enumerate(
                zip(external_ids, frame.to_dict(orient="records"), strict=True)
            )
        ],
    )
    rows = session.execute(
        select(Lead.id, Lead.external_id, Lead.attributes).where(
            Lead.tenant_id == tenant.id, Lead.external_id.in_(external_ids)
        )
    ).all()
    by_external = {external_id: (lead_id, attrs) for lead_id, external_id, attrs in rows}
    ordered = [by_external[e] for e in external_ids]

    # 2. They are scored as they arrive (as the CRM would via the API).
    bundle = scoring.bundle_for_scope(tenant.model_scope)
    scored = score_records(bundle, [attrs for _, attrs in ordered])
    record_scores(session, tenant.id, scored, [lead_id for lead_id, _ in ordered], None, now=now)

    # 3. Weeks later, the sales team records the outcomes.
    later = now + timedelta(seconds=1)
    outcomes = frame["converted"].to_numpy(dtype=int)
    if with_outcomes:
        session.execute(
            update(Lead),
            [
                {"id": lead_id, "converted": int(y), "outcome_at": later}
                for (lead_id, _), y in zip(ordered, outcomes, strict=True)
            ],
        )
    session.flush()

    # 4. The monitoring job runs.
    run = run_monitoring(session, scoring, settings, tenant, now=later + timedelta(seconds=1))
    probabilities = np.array([s.probability for s in scored])
    return {
        "tenant": tenant.slug,
        "new_leads": len(frame),
        "with_outcomes": with_outcomes,
        "drift": {
            "origin_weights": DEMO_DRIFT.origin_weights,
            "source_weights": DEMO_DRIFT.source_weights,
            "time_multiplier": DEMO_DRIFT.time_multiplier,
            "visits_multiplier": DEMO_DRIFT.visits_multiplier,
            "engagement_effect": DEMO_DRIFT.engagement_effect,
        },
        "new_leads_conversion_rate": float(outcomes.mean()),
        "new_leads_mean_score": float(probabilities.mean()),
        "model": {"scope": bundle.scope, "version": bundle.version},
        "run": drift_run_dict(run),
    }
