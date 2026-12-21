"""Async SQLAlchemy engine and session factory restricted to the read-only agent_ro role."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from ai_support.config import Settings, get_settings


def build_ro_url(settings: Settings, *, database: str | None = None) -> URL:
    """Build an asyncpg SQLAlchemy URL strictly for the read-only agent_ro user."""
    user = settings.agent_ro_user.strip()
    if not user:
        raise ValueError("agent_ro_user must not be empty")
    target_db = (database if database is not None else settings.postgres_db).strip()
    if not target_db:
        raise ValueError("database name must not be empty")

    return URL.create(
        drivername="postgresql+asyncpg",
        username=user,
        password=settings.agent_ro_password,
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=target_db,
    )


def create_ro_engine(
    settings: Settings | None = None,
    *,
    database: str | None = None,
    echo: bool = False,
    pool_size: int = 5,
    max_overflow: int = 5,
    use_null_pool: bool = False,
) -> AsyncEngine:
    """Create an AsyncEngine authenticated as the read-only agent_ro PostgreSQL role."""
    resolved = settings or get_settings()
    url = build_ro_url(resolved, database=database)

    if use_null_pool:
        return create_async_engine(url, echo=echo, poolclass=NullPool)

    if pool_size <= 0:
        raise ValueError("pool_size must be positive")
    if max_overflow < 0:
        raise ValueError("max_overflow cannot be negative")

    return create_async_engine(
        url,
        echo=echo,
        pool_pre_ping=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
    )


def create_ro_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory configured for read-only service queries."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


@asynccontextmanager
async def get_ro_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession and ensure rollback on any error."""
    async with session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
