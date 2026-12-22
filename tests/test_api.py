"""The scoring API: valid and invalid input, authentication, errors and lead endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from support import ADMIN_HEADERS, EXAMPLE_LEAD, headers

from leadscore.api.main import create_app
from leadscore.api.schemas import LeadFeatures
from leadscore.batch import InlineBatchRunner
from leadscore.db.models import Lead, Prediction
from leadscore.registry.local import LocalModelStore
from leadscore.scoring import LEAD_FIELDS, ScoringService


def test_health_reports_database_and_model(env):
    body = env.client.get("/health").json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["global_model_version"] == "1"


def test_score_returns_probability_band_reasons_and_model_version(env):
    response = env.client.post(
        "/v1/score", json={"lead": EXAMPLE_LEAD}, headers=headers("client-a")
    )
    assert response.status_code == 200
    body = response.json()
    assert 0 < body["probability"] < 1
    assert body["band"] in ("hot", "warm", "cold")
    assert 1 <= len(body["reasons"]) <= 3
    assert all(r["text"].endswith("the score.") for r in body["reasons"])
    assert body["model"] == {"scope": "global", "version": "1"}
    assert body["latency_ms"] >= 0


def test_json_responses_name_their_charset(env):
    """Windows PowerShell 5.1 decodes JSON without a charset as Latin-1 (garbled quotes)."""
    scored = env.client.post("/v1/score", json={"lead": EXAMPLE_LEAD}, headers=headers("client-a"))
    error = env.client.get("/v1/leads/does-not-exist", headers=headers("client-a"))
    for response in (scored, error, env.client.get("/health")):
        assert response.headers["content-type"] == "application/json; charset=utf-8"


def test_invalid_input_gets_a_clear_error_for_each_field(env):
    lead = {**EXAMPLE_LEAD, "total_visits": -1, "do_not_email": "maybe", "tags": "Will revert"}
    response = env.client.post("/v1/score", json={"lead": lead}, headers=headers("client-a"))
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "invalid_request"
    fields = {d["field"] for d in body["details"]}
    # "tags" is a leaky column: the API refuses it instead of silently ignoring it.
    assert fields == {"lead.total_visits", "lead.do_not_email", "lead.tags"}
    assert all(d["message"] for d in body["details"])


def test_body_must_be_a_lead_object(env):
    response = env.client.post("/v1/score", json={"total_visits": 3}, headers=headers("client-a"))
    assert response.status_code == 422
    assert {d["field"] for d in response.json()["details"]} >= {"lead"}


def test_requests_need_a_valid_api_key(env):
    missing = env.client.post("/v1/score", json={"lead": EXAMPLE_LEAD})
    assert missing.status_code == 401
    assert missing.json()["error"] == "missing_api_key"
    wrong = env.client.post("/v1/score", json={"lead": EXAMPLE_LEAD}, headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    assert wrong.json()["error"] == "invalid_api_key"


def test_without_a_trained_model_scoring_returns_503(settings, session_factory, env):
    empty = LocalModelStore(settings.artifacts_dir / "empty-store")
    scoring = ScoringService(empty, 0)
    app = create_app(
        settings,
        store=empty,
        session_factory=session_factory,
        batch_runner=InlineBatchRunner(session_factory, scoring, settings),
    )
    response = TestClient(app).post(
        "/v1/score", json={"lead": EXAMPLE_LEAD}, headers=headers("client-a")
    )
    assert response.status_code == 503
    assert response.json()["error"] == "model_unavailable"


def test_put_score_and_read_a_lead(env):
    client, h = env.client, headers("client-a")
    put = client.put(
        "/v1/leads/crm-123", json={"lead": EXAMPLE_LEAD, "display_name": "Jo"}, headers=h
    )
    assert put.status_code == 200
    assert put.json()["latest_score"] is None
    scored = client.post("/v1/leads/crm-123/score", headers=h)
    assert scored.status_code == 200
    detail = client.get("/v1/leads/crm-123", headers=h).json()
    assert detail["display_name"] == "Jo"
    assert detail["latest_score"] == scored.json()["probability"]
    assert detail["latest_prediction"]["reasons"] == scored.json()["reasons"]


def test_every_score_made_through_the_api_is_recorded_even_an_exact_repeat(env):
    """The predictions table logs every answer, with its latency and time. Only batch jobs
    skip a (lead, model, input) they already recorded, so that reruns are safe."""
    h = headers("client-a")
    env.client.put("/v1/leads/crm-7", json={"lead": EXAMPLE_LEAD}, headers=h)
    first = env.client.post("/v1/leads/crm-7/score", headers=h).json()
    second = env.client.post("/v1/leads/crm-7/score", headers=h).json()
    third = env.client.post(
        "/v1/score", json={"lead": EXAMPLE_LEAD, "external_id": "crm-7"}, headers=h
    ).json()
    assert first["probability"] == second["probability"] == third["probability"]
    with env.factory() as session:
        rows = session.scalars(
            select(Prediction)
            .join(Lead, Lead.id == Prediction.lead_id)
            .where(Lead.external_id == "crm-7")
            .order_by(Prediction.id)
        ).all()
    assert len(rows) == 3
    assert all(row.batch_job_id is None and row.latency_ms is not None for row in rows)
    assert len({row.input_hash for row in rows}) == 1  # same model, same inputs, three rows


def test_score_with_an_external_id_saves_the_lead(env):
    h = headers("client-a")
    env.client.post("/v1/score", json={"lead": EXAMPLE_LEAD, "external_id": "web-1"}, headers=h)
    assert env.client.get("/v1/leads/web-1", headers=h).json()["latest_band"] is not None


def test_recording_an_outcome(env):
    h = headers("client-a")
    env.client.put("/v1/leads/crm-9", json={"lead": EXAMPLE_LEAD}, headers=h)
    response = env.client.put(
        "/v1/leads/crm-9", json={"lead": EXAMPLE_LEAD, "converted": 1}, headers=h
    )
    assert response.json()["converted"] == 1


def test_leads_are_listed_highest_score_first(env):
    h = headers("client-a")
    assert env.client.post("/v1/batch-jobs", headers=h).status_code == 202
    body = env.client.get("/v1/leads?limit=100", headers=h).json()
    scores = [lead["latest_score"] for lead in body["items"]]
    assert scores == sorted(scores, reverse=True)
    assert sum(body["band_counts"][b] for b in ("hot", "warm", "cold")) == body["total"] == 60
    hot = env.client.get("/v1/leads?band=hot", headers=h).json()
    assert all(lead["latest_band"] == "hot" for lead in hot["items"])


def test_unknown_lead_is_404(env):
    response = env.client.get("/v1/leads/does-not-exist", headers=headers("client-a"))
    assert response.status_code == 404
    assert response.json()["error"] == "lead_not_found"


def test_model_endpoint_describes_the_serving_model(env):
    body = env.client.get("/v1/model", headers=headers("client-a")).json()
    assert body["scope"] == "global"
    assert body["version"] == "1"
    assert body["band_thresholds"]["hot"] > body["band_thresholds"]["warm"]


def test_admin_endpoints_need_the_admin_key(env):
    assert env.client.post("/v1/admin/reload").status_code == 401
    # A tenant key is not an admin key.
    assert (
        env.client.post("/v1/admin/reload", headers={"X-Admin-Key": "test-key-a"}).status_code
        == 401
    )
    ok = env.client.post("/v1/admin/reload", headers=ADMIN_HEADERS)
    assert ok.status_code == 200
    assert ok.json()["champions"]["global"] == "1"


def test_admin_endpoints_are_off_without_an_admin_key(settings, session_factory, store, env):
    no_admin = settings.model_copy(update={"admin_api_key": ""})
    app = create_app(
        no_admin, store=store, session_factory=session_factory, batch_runner=env.runner
    )
    response = TestClient(app).get("/v1/admin/tenants", headers=ADMIN_HEADERS)
    assert response.status_code == 403
    assert response.json()["error"] == "admin_disabled"


def test_request_schema_matches_the_model_inputs():
    assert set(LeadFeatures.model_fields) == set(LEAD_FIELDS)
