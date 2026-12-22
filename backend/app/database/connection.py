"""SQLite database connection, engine, session, and initialization helpers."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "agrodisease.db"


class Base(DeclarativeBase):
    """Declarative base class for all AgroDisease AI ORM models."""


def get_database_url(
    *,
    db_path: str | Path | None = None,
    database_url: str | None = None,
) -> str:
    """Resolve a SQLAlchemy database URL from explicit args, env vars, or default path."""
    if database_url:
        return database_url

    if db_path is not None:
        if str(db_path) == ":memory:":
            return "sqlite:///:memory:"
        resolved = Path(db_path).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{resolved.as_posix()}"

    env_url = os.getenv("AGRODISEASE_DATABASE_URL")
    if env_url and env_url.strip():
        return env_url.strip()

    env_path = os.getenv("AGRODISEASE_DB_PATH")
    if env_path and env_path.strip():
        if env_path.strip() == ":memory:":
            return "sqlite:///:memory:"
        resolved = Path(env_path.strip()).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{resolved.as_posix()}"

    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.resolve().as_posix()}"


def create_db_engine(
    database_url: str | None = None,
    *,
    db_path: str | Path | None = None,
    echo: bool = False,
) -> Engine:
    """Create a SQLAlchemy Engine with SQLite foreign-key enforcement enabled."""
    url = get_database_url(db_path=db_path, database_url=database_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    db_engine = create_engine(url, connect_args=connect_args, echo=echo)

    if url.startswith("sqlite"):
        @event.listens_for(db_engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return db_engine


engine = create_db_engine()
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def init_db(target_engine: Engine | None = None) -> None:
    """Create all database tables on the target (or default) engine."""
    import backend.app.database.models  # noqa: F401  # Register ORM models on Base.metadata

    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and ensure it is closed after use."""
    with SessionLocal() as session:
        yield session
