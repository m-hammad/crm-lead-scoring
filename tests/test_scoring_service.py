"""Serving: champions are reloaded without a restart, and a store outage keeps the old model."""

from __future__ import annotations

import copy

import pytest

from leadscore.registry.base import CHAMPION
from leadscore.scoring import NoModelAvailable, ScoringService, clean_attributes, input_hash


def _register(store, bundle, scope="global"):
    clone = copy.copy(bundle)
    clone.scope = scope
    version = store.register(clone)
    store.set_alias(scope, CHAMPION, version)
    return version


def test_a_new_champion_is_picked_up_without_a_restart(store, trained):
    _register(store, trained.bundle)
    scoring = ScoringService(store, refresh_seconds=0)
    assert scoring.champion("global").version == "1"
    _register(store, trained.bundle)
    assert scoring.champion("global").version == "2"


def test_within_the_refresh_interval_the_cached_model_is_used_until_reload(store, trained):
    _register(store, trained.bundle)
    scoring = ScoringService(store, refresh_seconds=3600)
    assert scoring.champion("global").version == "1"
    _register(store, trained.bundle)
    assert scoring.champion("global").version == "1"
    assert scoring.reload()["global"] == "2"
    assert scoring.champion("global").version == "2"


class FlakyStore:
    def __init__(self, inner):
        self.inner = inner
        self.down = False

    def __getattr__(self, name):
        if self.down:
            raise ConnectionError("model store unreachable")
        return getattr(self.inner, name)


def test_the_cached_model_keeps_serving_when_the_store_is_down(store, trained):
    _register(store, trained.bundle)
    flaky = FlakyStore(store)
    scoring = ScoringService(flaky, refresh_seconds=0)
    assert scoring.champion("global").version == "1"
    flaky.down = True
    assert scoring.bundle_for_scope("global").version == "1"


def test_a_tenant_without_its_own_champion_uses_the_global_model(store, trained):
    _register(store, trained.bundle)
    scoring = ScoringService(store, refresh_seconds=0)
    assert scoring.bundle_for_scope("client-a").scope == "global"
    _register(store, trained.bundle, scope="client-a")
    assert scoring.bundle_for_scope("client-a").scope == "client-a"


def test_no_model_at_all_is_a_clear_error(store):
    with pytest.raises(NoModelAvailable):
        ScoringService(store, refresh_seconds=0).bundle_for_scope("global")


def test_input_hash_ignores_formatting_differences():
    a = {"total_visits": 3, "lead_source": " Google ", "city": None, "unknown_field": "x"}
    b = {"lead_source": "Google", "total_visits": 3.0, "specialization": "Select"}
    assert clean_attributes(a) == {"total_visits": 3.0, "lead_source": "Google"}
    assert input_hash(a) == input_hash(b)
    assert input_hash(a) != input_hash({**b, "total_visits": 4})
