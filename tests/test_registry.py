"""Model stores: the file store used in tests and the MLflow registry used in Docker."""

from __future__ import annotations

import copy

import pytest

from leadscore.registry.base import CHALLENGER, CHAMPION
from leadscore.registry.local import LocalModelStore


def test_local_store_versions_aliases_and_loading(tmp_path, trained):
    store = LocalModelStore(tmp_path / "models")
    assert store.versions("global") == []
    assert store.get_alias("global", CHAMPION) is None
    v1 = store.register(copy.copy(trained.bundle))
    v2 = store.register(copy.copy(trained.bundle))
    assert (v1, v2) == ("1", "2")
    store.set_alias("global", CHAMPION, v1)
    store.set_alias("global", CHALLENGER, v2)
    assert store.get_alias("global", CHAMPION) == "1"
    assert store.load_alias("global", CHALLENGER).version == "2"
    with pytest.raises(KeyError):
        store.set_alias("global", CHAMPION, "7")


def test_mlflow_store_registers_and_resolves_aliases(tmp_path, trained, monkeypatch):
    mlflow_store = pytest.importorskip("leadscore.registry.mlflow_store")
    monkeypatch.chdir(tmp_path)  # a file-based MLflow writes artifacts to ./mlruns
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    store = mlflow_store.MlflowModelStore(uri, "tests", tmp_path / "cache")
    assert store.get_alias("global", CHAMPION) is None  # no such registered model yet
    assert store.versions("global") == []
    version = store.register(copy.copy(trained.bundle))
    assert version == "1"
    assert store.get_alias("global", CHAMPION) is None  # model exists, alias doesn't
    store.set_alias("global", CHAMPION, version)
    loaded = store.load_alias("global", CHAMPION)
    assert loaded.version == "1"
    sample = trained.bundle.reference_sample.head(5)
    assert list(loaded.predict_proba_prepared(sample)) == pytest.approx(
        list(trained.bundle.predict_proba_prepared(sample))
    )


def test_mlflow_store_raises_when_the_server_is_unreachable(tmp_path, monkeypatch):
    mlflow_store = pytest.importorskip("leadscore.registry.mlflow_store")
    from mlflow.exceptions import MlflowException

    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    store = mlflow_store.MlflowModelStore("http://127.0.0.1:9", "tests", tmp_path / "cache")
    # Not None: "no champion" and "can't reach the registry" must not look the same, or the
    # API would drop the model it is serving.
    with pytest.raises(MlflowException):
        store.get_alias("global", CHAMPION)
