"""Retraining through the gate, forced promotion, rollback and per-tenant models."""

from __future__ import annotations

import pytest
from sqlalchemy import select
from support import add_leads

from leadscore.data.split import split_frame
from leadscore.db.models import Promotion, Tenant
from leadscore.db.repo import labeled_leads_frame
from leadscore.lifecycle import (
    SPLIT_KEY,
    LifecycleError,
    promote,
    retrain,
    rollback,
    train_tenant_models,
)
from leadscore.registry.base import CHAMPION
from leadscore.seed import sync_tenants


@pytest.fixture
def labeled_db(settings, session_factory, leads_frame):
    """2,400 labeled leads: client-a 1,500, client-b 900, others none."""
    with session_factory() as session:
        tenants = sync_tenants(session, settings, "synthetic")
        add_leads(session, tenants["client-a"].id, leads_frame.iloc[:1500])
        add_leads(session, tenants["client-b"].id, leads_frame.iloc[1500:2400])
        session.commit()
    return session_factory


def test_first_model_becomes_champion_then_the_gate_decides(settings, labeled_db, store):
    with labeled_db() as session:
        first = retrain(session, store, settings, "global")
        session.commit()
    assert first.accepted and first.champion_after == "1"

    # A model trained on 5% of the data is forced in: recorded as a manual promotion.
    with labeled_db() as session:
        weak = retrain(session, store, settings, "global", train_fraction=0.05, force=True)
        session.commit()
    assert weak.accepted and weak.action == "manual"
    assert not weak.metrics["gate_passed"]
    assert store.get_alias("global", CHAMPION) == "2"

    # A full retrain clearly beats the weak champion: the gate accepts it.
    with labeled_db() as session:
        full = retrain(session, store, settings, "global")
        session.commit()
    assert full.accepted and full.action == "gate"
    assert full.metrics["challenger"]["capture_at_20"] > full.metrics["champion"]["capture_at_20"]
    # The gate judged both models on the validation leads, never on the test leads.
    with labeled_db() as session:
        _, val, test = split_frame(labeled_leads_frame(session), key=SPLIT_KEY)
    assert full.metrics["decided_on"] == "validation"
    assert full.metrics["held_out_leads"] == full.metrics["challenger"]["n"] == len(val)
    assert len(val) != len(test)  # so the check above can tell the two apart

    # Corrupted labels: the gate refuses, and the champion stays.
    with labeled_db() as session:
        noisy = retrain(session, store, settings, "global", label_noise=0.4)
        session.commit()
    assert not noisy.accepted
    assert noisy.champion_after == full.challenger_version
    assert store.get_alias("global", CHAMPION) == full.challenger_version


def test_rollback_walks_back_through_the_promotion_history(settings, labeled_db, store):
    with labeled_db() as session:
        retrain(session, store, settings, "global")  # v1
        retrain(session, store, settings, "global", train_fraction=0.5, force=True)  # v2
        retrain(session, store, settings, "global", train_fraction=0.3, force=True)  # v3
        session.commit()
    assert store.get_alias("global", CHAMPION) == "3"
    with labeled_db() as session:
        assert rollback(session, store, "global").champion_after == "2"
        session.commit()
    with labeled_db() as session:
        # A second rollback goes further back; it doesn't undo the first rollback.
        assert rollback(session, store, "global").champion_after == "1"
        session.commit()
    with labeled_db() as session, pytest.raises(LifecycleError):
        rollback(session, store, "global")
    with labeled_db() as session:
        actions = [p.action for p in session.scalars(select(Promotion).order_by(Promotion.id))]
    assert actions[0] == "gate"
    assert actions[-2:] == ["rollback", "rollback"]


def test_manual_promotion_needs_an_existing_version(settings, labeled_db, store):
    with labeled_db() as session:
        retrain(session, store, settings, "global")
        with pytest.raises(LifecycleError):
            promote(session, store, "global", "99")
        assert promote(session, store, "global", "1").action == "manual"


def test_tenant_models_are_kept_only_with_enough_data_and_a_real_gain(settings, labeled_db, store):
    with labeled_db() as session:
        retrain(session, store, settings, "global")
        session.commit()
    strict = settings.model_copy(update={"tenant_model_min_gain": 1.0})  # impossible to beat
    with labeled_db() as session:
        rows = {r["tenant"]: r for r in train_tenant_models(session, store, strict)}
        session.commit()
    assert set(rows) == {"client-a", "client-b"}  # tenants without labeled leads are skipped
    assert rows["client-b"]["own_validation"] is None  # 900 < 1,000 labeled leads: no own model
    assert "below the minimum" in rows["client-b"]["reason"]
    assert rows["client-a"]["own_validation"] is not None
    assert rows["client-a"]["own_test"] is not None  # reported, not used for the choice
    assert rows["client-a"]["decided_on"] == "validation"
    assert rows["client-a"]["decision"] == "global"
    assert store.get_alias("client-a", "challenger") == rows["client-a"]["own_model_version"]
    assert store.get_alias("client-a", CHAMPION) is None
    with labeled_db() as session:
        tenant = session.scalar(select(Tenant).where(Tenant.slug == "client-a"))
        assert tenant.model_scope == "global"
        # Retraining a tenant that is served by the global model is refused.
        with pytest.raises(LifecycleError):
            retrain(session, store, settings, "client-a")


def test_a_tenant_whose_leads_convert_differently_gets_its_own_model(
    settings, session_factory, store, leads_frame
):
    """client-a's leads follow the usual pattern; client-c's outcomes are reversed. A model
    trained on everyone's leads then ranks client-c's leads badly, and client-c's own model is
    clearly better: the whole 90% interval of its gain is above zero."""
    reversed_outcomes = leads_frame.iloc[1500:2700].copy()
    reversed_outcomes["converted"] = 1 - reversed_outcomes["converted"]
    with session_factory() as session:
        tenants = sync_tenants(session, settings, "synthetic")
        add_leads(session, tenants["client-a"].id, leads_frame.iloc[:1500])
        add_leads(session, tenants["client-c"].id, reversed_outcomes)
        session.commit()
    with session_factory() as session:
        retrain(session, store, settings, "global")
        session.commit()
    with session_factory() as session:
        rows = {r["tenant"]: r for r in train_tenant_models(session, store, settings)}
        session.commit()
    row = rows["client-c"]
    assert row["decision"] == "client-c"
    assert row["gain"] > settings.tenant_model_min_gain
    assert row["gain_90_interval"][0] > 0
    assert store.get_alias("client-c", CHAMPION) == row["own_model_version"]
    with session_factory() as session:
        tenant = session.scalar(select(Tenant).where(Tenant.slug == "client-c"))
        assert tenant.model_scope == "client-c"
        promotion = session.scalar(select(Promotion).where(Promotion.scope == "client-c"))
        assert promotion.metrics["decided_on"] == "validation"
