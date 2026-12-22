"""Shared test fixtures. Tests use SQLite and the file-based model store, so they need no
Docker; the same code runs against PostgreSQL and MLflow in Docker Compose."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from support import Env, add_leads, make_settings

from leadscore.api.main import create_app
from leadscore.batch import InlineBatchRunner
from leadscore.config import Settings
from leadscore.data.clean import clean_leads
from leadscore.data.split import split_frame
from leadscore.data.synthetic import generate_leads
from leadscore.db.models import Base
from leadscore.db.session import make_engine
from leadscore.registry.base import CHAMPION
from leadscore.registry.local import LocalModelStore
from leadscore.scoring import ScoringService
from leadscore.seed import sync_tenants
from leadscore.training.train import TrainResult, train_scope


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture(scope="session")
def leads_frame() -> pd.DataFrame:
    return clean_leads(generate_leads(3000, seed=11))


@pytest.fixture(scope="session")
def splits(leads_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return split_frame(leads_frame, key="prospect_id")


@pytest.fixture(scope="session")
def trained(splits, tmp_path_factory) -> TrainResult:
    """Both model kinds, best one chosen."""
    train, val, test = splits
    settings = make_settings(tmp_path_factory.mktemp("trained"))
    return train_scope("global", train, val, test, "synthetic", settings)


@pytest.fixture(scope="session")
def trained_logreg(splits, tmp_path_factory) -> TrainResult:
    train, val, test = splits
    settings = make_settings(tmp_path_factory.mktemp("trained-logreg"))
    return train_scope("global", train, val, test, "synthetic", settings, kinds=("logreg",))


@pytest.fixture(scope="session")
def trained_lightgbm(splits, tmp_path_factory) -> TrainResult:
    train, val, test = splits
    settings = make_settings(tmp_path_factory.mktemp("trained-lightgbm"))
    return train_scope("global", train, val, test, "synthetic", settings, kinds=("lightgbm",))


@pytest.fixture
def session_factory(settings: Settings) -> Iterator[sessionmaker[Session]]:
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine, expire_on_commit=False)
    engine.dispose()


@pytest.fixture
def store(settings: Settings) -> LocalModelStore:
    return LocalModelStore(settings.artifacts_dir / "models")


@pytest.fixture
def env(settings, session_factory, store, trained, leads_frame) -> Env:
    """Four tenants with 60 leads each (client-d: 30), a global champion and an API client."""
    version = store.register(trained.bundle)
    store.set_alias("global", CHAMPION, version)
    with session_factory() as session:
        tenants = sync_tenants(session, settings, "synthetic")
        session.commit()
        ids = {slug: t.id for slug, t in tenants.items()}
        sizes = {"client-a": 60, "client-b": 60, "client-c": 60, "client-d": 30}
        start = 0
        for slug, size in sizes.items():
            add_leads(session, ids[slug], leads_frame.iloc[start : start + size])
            start += size
        session.commit()
    scoring = ScoringService(store, refresh_seconds=0)
    runner = InlineBatchRunner(session_factory, scoring, settings)
    app = create_app(settings, store=store, session_factory=session_factory, batch_runner=runner)
    return Env(settings, session_factory, store, scoring, runner, TestClient(app), ids)
