"""Shared pytest fixtures for Twiggy Genie unit and integration tests.

How this works / why:
- Redirects `twiggy.db.engine` and `twiggy.db.SessionLocal` to an isolated
  SQLite file in pytest's `tmp_path` so every test run starts clean, offline,
  and deterministic without touching production Neon Postgres.
- Uses the exact same SQLAlchemy models and `seed_database()` helper as prod.
"""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session, sessionmaker

import twiggy.db as db_mod
from app import _EVAL_RATE_BUCKETS, app
from twiggy.config import get_settings
from twiggy.models import Base
from twiggy.seed import seed_database
from twiggy.services.suggestions import clear_weather_cache


@pytest.fixture()
def test_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[sessionmaker[Session], None, None]:
    """Create a fresh SQLite DB, seed catalog data, and patch twiggy.db."""
    db_file = tmp_path / "test_twiggy.db"
    test_engine = db_mod.build_engine(f"sqlite:///{db_file}")
    TestSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", TestSessionLocal)
    monkeypatch.setattr(get_settings(), "weather_api_enabled", False)
    clear_weather_cache()

    Base.metadata.create_all(bind=test_engine)
    with db_mod.session_scope() as db:
        seed_database(db)

    try:
        yield TestSessionLocal
    finally:
        test_engine.dispose()


@pytest.fixture()
def client(test_db: sessionmaker[Session]) -> Generator[TestClient, None, None]:
    """Return a FastAPI TestClient wired to the isolated test DB."""
    _EVAL_RATE_BUCKETS.clear()
    with TestClient(app) as test_client:
        yield test_client
