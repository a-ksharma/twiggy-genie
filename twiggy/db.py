"""SQLAlchemy database engine and session management.

How this works / why:
- Uses `NullPool` for Neon Postgres as required for serverless Vercel functions:
  serverless instances freeze/restart unpredictably, and Neon's `-pooler`
  endpoint already handles connection pooling via PgBouncer. Keeping an
  in-process SQLAlchemy connection pool risks stale sockets across freezes.
- Supports SQLite only for local offline tests/fallback (`check_same_thread=False`).
- Provides `get_db()` as a FastAPI dependency and `session_scope()` for scripts.
"""

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from twiggy.config import get_settings


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for Neon Postgres or SQLite."""
    url = database_url or get_settings().database_url
    if url.startswith("sqlite"):
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    # Pooled Neon connection string + NullPool prevents stale serverless sockets.
    return create_engine(
        url,
        poolclass=NullPool,
        future=True,
    )


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy Session per HTTP request and always close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional context manager for CLI scripts and MCP tool calls."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def ping_db(db: Session) -> bool:
    """Run a lightweight `SELECT 1` to confirm database connectivity."""
    db.execute(text("SELECT 1"))
    return True
