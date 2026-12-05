import os
from collections.abc import Generator

from dotenv import load_dotenv
from sqlalchemy import URL, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()


class Base(DeclarativeBase):
    """Declarative base shared by all persisted entities."""


def _database_url() -> str | URL:
    configured_url = os.getenv("SAFEGUARD_DATABASE_URL")
    if configured_url:
        return configured_url
    if os.getenv("SAFEGUARD_DB_PASSWORD"):
        return URL.create(
            "postgresql+psycopg",
            username=os.getenv("SAFEGUARD_DB_USER", "safeguard"),
            password=os.environ["SAFEGUARD_DB_PASSWORD"],
            host=os.getenv("SAFEGUARD_DB_HOST", "localhost"),
            port=int(os.getenv("SAFEGUARD_DB_PORT", "5432")),
            database=os.getenv("SAFEGUARD_DB_NAME", "safeguard"),
        )
    return "sqlite:///./safeguard.db"


def build_engine(url: str | URL | None = None):
    database_url = url or _database_url()
    if isinstance(database_url, str) and database_url.startswith(("postgres://", "postgresql://")):
        database_url = database_url.replace("postgres://", "postgresql+psycopg://", 1)
        database_url = database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    is_sqlite = (
        database_url.startswith("sqlite")
        if isinstance(database_url, str)
        else database_url.get_backend_name() == "sqlite"
    )
    options = {"check_same_thread": False} if is_sqlite else {}
    return create_engine(database_url, connect_args=options, pool_pre_ping=True)


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
