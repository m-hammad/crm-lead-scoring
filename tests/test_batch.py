"""Batch rescoring: idempotent, retries failed chunks, survives a chunk that keeps failing, and
runs at most one job per tenant at a time."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from support import add_leads, headers

from leadscore.api import public
from leadscore.batch import active_job, create_job, run_batch_job
from leadscore.data.clean import clean_leads
from leadscore.data.synthetic import generate_leads
from leadscore.db.models import BatchJob, Lead, Prediction, Tenant, utcnow
from leadscore.db.repo import insert_predictions
from leadscore.scoring import score_records


def _new_job(env, slug: str = "client-a") -> int:
    with env.factory() as session:
        job_id = create_job(session, session.get(Tenant, env.tenant_ids[slug])).id
        session.commit()
    return job_id


def _count(env, model) -> int:
    with env.factory() as session:
        return session.scalar(select(func.count()).select_from(model))


def test_running_the_same_job_twice_creates_no_duplicates(env):
    job_id = _new_job(env)
    first = run_batch_job(job_id, env.factory, env.scoring, env.settings)
    after_first = _count(env, Prediction)
    second = run_batch_job(job_id, env.factory, env.scoring, env.settings)
    assert first.status == second.status == "succeeded"
    assert after_first == 60
    assert _count(env, Prediction) == after_first
    with env.factory() as session:
        job = session.get(BatchJob, job_id)
        assert job.runs == 2
        assert job.processed == job.total == 60


def test_inserting_the_same_predictions_again_is_a_no_op(env):
    job_id = _new_job(env)
    run_batch_job(job_id, env.factory, env.scoring, env.settings)
    with env.factory() as session:
        rows = [
            {
                c: getattr(p, c)
                for c in (
                    "tenant_id",
                    "lead_id",
                    "batch_job_id",
                    "model_scope",
                    "model_version",
                    "input_hash",
                    "features",
                    "probability",
                    "band",
                    "reasons",
                    "latency_ms",
                    "created_at",
                )
            }
            for p in session.scalars(select(Prediction))
        ]
        insert_predictions(session, rows)
        session.commit()
    assert _count(env, Prediction) == 60


def test_a_failed_chunk_is_retried(env):
    calls = {"n": 0}

    def flaky(bundle, records):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("database connection dropped")
        return score_records(bundle, records)

    summary = run_batch_job(_new_job(env), env.factory, env.scoring, env.settings, flaky)
    assert summary.status == "succeeded"
    assert summary.retries == 1
    assert _count(env, Prediction) == 60


def test_a_chunk_that_keeps_failing_does_not_fail_the_whole_job(env):
    # 160 leads with a chunk size of 100: chunks of 100 and 60. The first one always fails.
    with env.factory() as session:
        extra = clean_leads(generate_leads(100, seed=99))
        add_leads(session, env.tenant_ids["client-a"], extra, prefix="extra-")
        session.commit()

    def first_chunk_broken(bundle, records):
        if len(records) == 100:
            raise ValueError("bad data in this chunk")
        return score_records(bundle, records)

    job_id = _new_job(env)
    summary = run_batch_job(job_id, env.factory, env.scoring, env.settings, first_chunk_broken)
    assert summary.status == "completed_with_errors"
    assert summary.failed_chunks == 1
    assert summary.retries == env.settings.batch_max_retries
    with env.factory() as session:
        job = session.get(BatchJob, job_id)
        assert job.chunks_failed == 1
        assert job.failed_leads == 100
        assert job.processed == 60
        assert "bad data in this chunk" in job.error
    assert _count(env, Prediction) == 60


def test_a_job_where_every_chunk_fails_is_marked_failed(env):
    def always_broken(bundle, records):
        raise RuntimeError("model crashed")

    summary = run_batch_job(_new_job(env), env.factory, env.scoring, env.settings, always_broken)
    assert summary.status == "failed"
    assert _count(env, Prediction) == 0


def test_batch_endpoint_returns_the_running_job_instead_of_starting_another(env):
    with env.factory() as session:
        running = create_job(session, session.get(Tenant, env.tenant_ids["client-a"]))
        running.status = "running"
        session.commit()
        running_id = running.id
    response = env.client.post("/v1/batch-jobs", headers={"X-API-Key": "test-key-a"})
    assert response.status_code == 200
    assert response.json()["id"] == running_id


def test_batch_endpoint_reports_progress(env):
    body = env.client.post("/v1/batch-jobs", headers={"X-API-Key": "test-key-a"}).json()
    assert body["status"] == "succeeded"
    assert body["progress"] == 1.0
    assert body["model"] == {"scope": "global", "version": "1"}
    with env.factory() as session:
        unscored = session.scalar(
            select(func.count())
            .select_from(Lead)
            .where(Lead.tenant_id == env.tenant_ids["client-a"], Lead.latest_score.is_(None))
        )
    assert unscored == 0


def test_a_rerun_after_api_scores_still_adds_nothing(env):
    """Scores made through the API and rows written by batch jobs are kept apart: a job still
    stores its own prediction for a lead the API just scored, and rerunning it adds nothing."""
    with env.factory() as session:
        external_id = session.scalar(
            select(Lead.external_id).where(Lead.tenant_id == env.tenant_ids["client-a"]).limit(1)
        )
    for _ in range(2):
        response = env.client.post(f"/v1/leads/{external_id}/score", headers=headers("client-a"))
        assert response.status_code == 200
    job_id = _new_job(env)
    run_batch_job(job_id, env.factory, env.scoring, env.settings)
    run_batch_job(job_id, env.factory, env.scoring, env.settings)
    assert _count(env, Prediction) == 2 + 60


def test_the_database_allows_one_active_job_per_tenant(env):
    with env.factory() as session:
        client_a = session.get(Tenant, env.tenant_ids["client-a"])
        first = create_job(session, client_a)
        session.commit()
        with pytest.raises(IntegrityError):
            create_job(session, client_a)
        session.rollback()
        # Another tenant can rescore at the same time.
        create_job(session, session.get(Tenant, env.tenant_ids["client-b"]))
        session.commit()
        # Once the first job has finished, client-a can start a new one.
        session.get(BatchJob, first.id).status = "succeeded"
        session.commit()
        create_job(session, session.get(Tenant, env.tenant_ids["client-a"]))
        session.commit()


def test_two_simultaneous_rescore_requests_start_one_job(env, monkeypatch):
    """The race the check alone can't prevent: request B looks for an active job before
    request A has committed its new one, finds none, and tries to insert a second job."""
    with env.factory() as session:
        running = create_job(session, session.get(Tenant, env.tenant_ids["client-a"]))
        running.status = "running"
        session.commit()
        running_id = running.id
    real_active_job = active_job
    checks = {"n": 0}

    def too_early_then_real(session, tenant_id):
        checks["n"] += 1
        return None if checks["n"] == 1 else real_active_job(session, tenant_id)

    monkeypatch.setattr(public, "active_job", too_early_then_real)
    response = env.client.post("/v1/batch-jobs", headers=headers("client-a"))
    assert response.status_code == 200
    assert response.json()["id"] == running_id
    assert _count(env, BatchJob) == 1


def test_an_abandoned_job_does_not_block_rescoring(env):
    with env.factory() as session:
        stuck = create_job(session, session.get(Tenant, env.tenant_ids["client-a"]))
        stuck.status = "running"
        stuck.created_at = utcnow() - timedelta(minutes=31)
        session.commit()
        stuck_id = stuck.id
    response = env.client.post("/v1/batch-jobs", headers=headers("client-a"))
    assert response.status_code == 202
    assert response.json()["id"] != stuck_id
    with env.factory() as session:
        stuck = session.get(BatchJob, stuck_id)
        assert stuck.status == "failed"
        assert "Abandoned" in stuck.error
