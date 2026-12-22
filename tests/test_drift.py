"""Monitoring: Evidently drift, the business-metric check and the alerts they raise."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

from sqlalchemy import func, select
from support import add_leads

from leadscore.batch import create_job, run_batch_job
from leadscore.data.clean import clean_leads
from leadscore.data.synthetic import generate_leads
from leadscore.db.models import Alert, DriftRun, Lead, Prediction, Tenant, utcnow
from leadscore.monitoring.drift import compute_drift, run_monitoring
from leadscore.monitoring.simulate import DEMO_DRIFT, simulate_drift
from leadscore.registry.base import CHAMPION
from leadscore.scoring import LEAD_FIELDS, record_scores, score_records


def test_same_distribution_shows_no_drift(trained):
    bundle = trained.bundle
    fresh = clean_leads(generate_leads(800, seed=123))
    result = compute_drift(
        bundle.reference_sample, bundle.prepare(fresh[LEAD_FIELDS]), bundle.spec, 0.3
    )
    assert result.share < 0.3


def test_a_shifted_lead_mix_is_detected(trained):
    bundle = trained.bundle
    drifted = clean_leads(generate_leads(800, seed=123, drift=DEMO_DRIFT))
    result = compute_drift(
        bundle.reference_sample, bundle.prepare(drifted[LEAD_FIELDS]), bundle.spec, 0.3
    )
    assert result.share >= 0.3
    assert {"lead_origin", "lead_source", "total_time_spent_on_website"} <= set(result.drifted)
    assert all(
        {"column", "method", "score", "threshold", "drifted"} <= set(c) for c in result.columns
    )


def test_too_few_new_leads_skips_the_check_without_alerts(env):
    with env.factory() as session:
        tenant = session.get(Tenant, env.tenant_ids["client-d"])
        run = run_monitoring(session, env.scoring, env.settings, tenant)
        session.commit()
        assert run.status == "skipped"
        assert "at least" in run.summary["reason"]
        assert session.scalars(select(Alert)).all() == []


def test_simulated_drift_raises_drift_and_performance_alerts(env):
    with env.factory() as session:
        result = simulate_drift(session, env.scoring, env.settings, "client-a", n=600)
        session.commit()
    run = result["run"]
    assert run["status"] == "drift"
    assert result["new_leads"] == 600
    with env.factory() as session:
        kinds = {
            a.kind for a in session.scalars(select(Alert).where(Alert.drift_run_id == run["id"]))
        }
        stored = session.get(DriftRun, run["id"])
        assert (env.settings.reports_dir / stored.report_path).is_file()
    assert kinds == {"data_drift", "performance"}
    performance = run["summary"]["performance"]
    assert performance["labeled_leads"] == 600
    assert performance["capture_at_20"] < performance["alert_below"]


def test_a_full_rescore_after_a_promotion_does_not_hide_drift(env, trained):
    """Rescoring every lead writes a new prediction for each old, training-like lead. Those
    rows say nothing about the leads arriving now, so they must not dilute the drifted ones."""
    tenant_id = env.tenant_ids["client-a"]
    with env.factory() as session:
        # The company's history: many leads like the training data.
        add_leads(session, tenant_id, clean_leads(generate_leads(900, seed=5)), prefix="old-")
        # New leads from a changed market, scored through the API as they arrive.
        drifted = clean_leads(generate_leads(150, seed=6, drift=DEMO_DRIFT))
        add_leads(session, tenant_id, drifted, labeled=False, prefix="new-")
        new_leads = session.execute(
            select(Lead.id, Lead.attributes).where(Lead.external_id.like("new-%"))
        ).all()
        bundle = env.scoring.bundle_for_scope("global")
        scored = score_records(bundle, [attributes for _, attributes in new_leads])
        record_scores(session, tenant_id, scored, [lead_id for lead_id, _ in new_leads], 1.0)
        session.commit()

    # A new champion is promoted, and "Rescore all leads" writes a prediction for every lead.
    version = env.store.register(dataclasses.replace(trained.bundle))
    env.store.set_alias("global", CHAMPION, version)
    with env.factory() as session:
        job_id = create_job(session, session.get(Tenant, tenant_id)).id
        session.commit()
    run_batch_job(job_id, env.factory, env.scoring, env.settings)
    with env.factory() as session:
        rescored = session.scalar(
            select(func.count()).select_from(Prediction).where(Prediction.batch_job_id == job_id)
        )
    assert rescored == 60 + 900 + 150  # every lead, old and new

    with env.factory() as session:
        run = run_monitoring(session, env.scoring, env.settings, session.get(Tenant, tenant_id))
        session.commit()
        assert run.status == "drift"
        assert run.n_current == 150  # only the leads scored as they arrived


def test_the_next_run_only_looks_at_leads_scored_since_the_last_one(env):
    with env.factory() as session:
        simulate_drift(session, env.scoring, env.settings, "client-a", n=300)
        session.commit()
    with env.factory() as session:
        tenant = session.get(Tenant, env.tenant_ids["client-a"])
        later = run_monitoring(
            session, env.scoring, env.settings, tenant, now=utcnow() + timedelta(hours=1)
        )
        assert later.status == "skipped"
        assert later.n_current == 0
