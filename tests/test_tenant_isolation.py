"""One company can never see or change another company's data."""

from __future__ import annotations

from sqlalchemy import func, select
from support import EXAMPLE_LEAD, TENANT_KEYS, headers

from leadscore.db.models import Lead, Prediction, Tenant
from leadscore.db.repo import hash_api_key


def _first_external_id(env, slug: str) -> str:
    with env.factory() as session:
        return session.scalar(
            select(Lead.external_id).where(Lead.tenant_id == env.tenant_ids[slug]).limit(1)
        )


def test_a_tenant_cannot_read_or_score_another_tenants_lead(env):
    lead_of_a = _first_external_id(env, "client-a")
    assert env.client.get(f"/v1/leads/{lead_of_a}", headers=headers("client-a")).status_code == 200
    # Same 404 as for a lead that doesn't exist: no hint that the ID is used elsewhere.
    assert env.client.get(f"/v1/leads/{lead_of_a}", headers=headers("client-b")).status_code == 404
    assert (
        env.client.post(f"/v1/leads/{lead_of_a}/score", headers=headers("client-b")).status_code
        == 404
    )


def test_listing_shows_only_the_tenants_own_leads(env):
    with env.factory() as session:
        own = set(
            session.scalars(
                select(Lead.external_id).where(Lead.tenant_id == env.tenant_ids["client-b"])
            )
        )
    body = env.client.get("/v1/leads?limit=500", headers=headers("client-b")).json()
    assert body["total"] == len(own) == 60
    assert {lead["external_id"] for lead in body["items"]} == own


def test_the_tenant_comes_from_the_key_not_the_request(env):
    # A body field naming another tenant is rejected...
    response = env.client.post(
        "/v1/score", json={"lead": EXAMPLE_LEAD, "tenant": "client-b"}, headers=headers("client-a")
    )
    assert response.status_code == 422
    # ...and a query parameter is simply ignored.
    body = env.client.get("/v1/leads?tenant=client-b&limit=500", headers=headers("client-a")).json()
    with env.factory() as session:
        own = set(
            session.scalars(
                select(Lead.external_id).where(Lead.tenant_id == env.tenant_ids["client-a"])
            )
        )
    assert {lead["external_id"] for lead in body["items"]} == own


def test_the_same_crm_id_in_two_tenants_is_two_separate_leads(env):
    env.client.put(
        "/v1/leads/shared-id",
        json={"lead": {**EXAMPLE_LEAD, "city": "Mumbai"}},
        headers=headers("client-a"),
    )
    env.client.put(
        "/v1/leads/shared-id",
        json={"lead": {**EXAMPLE_LEAD, "city": "Pune"}},
        headers=headers("client-b"),
    )
    a = env.client.get("/v1/leads/shared-id", headers=headers("client-a")).json()
    b = env.client.get("/v1/leads/shared-id", headers=headers("client-b")).json()
    assert a["attributes"]["city"] == "Mumbai"
    assert b["attributes"]["city"] == "Pune"


def test_batch_jobs_are_private_and_only_score_the_owners_leads(env):
    job = env.client.post("/v1/batch-jobs", headers=headers("client-a")).json()
    assert (
        env.client.get(f"/v1/batch-jobs/{job['id']}", headers=headers("client-b")).status_code
        == 404
    )
    assert env.client.get("/v1/batch-jobs", headers=headers("client-b")).json() == []
    with env.factory() as session:
        scored_b = session.scalar(
            select(func.count())
            .select_from(Lead)
            .where(Lead.tenant_id == env.tenant_ids["client-b"], Lead.latest_score.is_not(None))
        )
        tenants_with_predictions = set(session.scalars(select(Prediction.tenant_id).distinct()))
    assert scored_b == 0
    assert tenants_with_predictions == {env.tenant_ids["client-a"]}


def test_api_keys_are_stored_only_as_hashes(env):
    with env.factory() as session:
        stored = {t.slug: t.api_key_hash for t in session.scalars(select(Tenant))}
    for slug, key in TENANT_KEYS.items():
        assert stored[slug] == hash_api_key(key)
        assert key not in stored[slug]
