"""Shared pytest fixtures for isolated PostgreSQL tests under read-only agent_ro."""

import hashlib
import json
import math
import re
from collections.abc import AsyncIterator, Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest
from pgvector.asyncpg import register_vector
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ai_support.config import Settings
from ai_support.db import (
    EMBEDDING_DIM,
    create_ro_engine,
    create_ro_session_factory,
    get_ro_session,
)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
SERVICE_TEST_DB_NAME = "ai_support_service_test"
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def deterministic_embed(text: str, *, dim: int = EMBEDDING_DIM) -> list[float]:
    """Produce a deterministic L2-normalized embedding offline without ML weights."""
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, "big") % dim
        vec[bucket] += 1.0
    norm = math.sqrt(sum(val * val for val in vec))
    return [val / norm for val in vec]


async def _connect_admin(settings: Settings, *, database: str) -> asyncpg.Connection:
    return await asyncpg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=database,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )


async def _seed_service_db(conn: asyncpg.Connection, *, dim: int) -> None:
    """Populate all 6 tables with representative test rows and unit-norm vectors."""
    async with conn.transaction():
        gpu_cat_id = await conn.fetchval(
            """
            INSERT INTO categories (slug, name, description)
            VALUES ($1, $2, $3)
            RETURNING id
            """,
            "gpus",
            "Видеокарты",
            "Дискретные видеокарты для игр и работы.",
        )
        laptop_cat_id = await conn.fetchval(
            """
            INSERT INTO categories (slug, name, description)
            VALUES ($1, $2, $3)
            RETURNING id
            """,
            "laptops",
            "Ноутбуки",
            "Ноутбуки для работы, учёбы и игр.",
        )

        products = [
            (
                "GPU-ASUS-4070S",
                "Видеокарта игровая ASUS RTX 4070 Super 12G",
                gpu_cat_id,
                "ASUS",
                Decimal("65000.00"),
                Decimal("72000.00"),
                4,
                36,
                json.dumps(
                    {
                        "chip": "RTX 4070 Super",
                        "vram_gb": 12,
                        "tdp_w": 220,
                        "length_mm": 267,
                    },
                    ensure_ascii=False,
                ),
                "Игровая видеокарта RTX 4070 Super с тихим охлаждением.",
                deterministic_embed(
                    "Видеокарты Видеокарта игровая ASUS RTX 4070 Super 12G ASUS RTX 4070 Super",
                    dim=dim,
                ),
            ),
            (
                "LAP-ASUS-ZEN14",
                "Ноутбук ASUS Zenbook 14 OLED",
                laptop_cat_id,
                "ASUS",
                Decimal("89000.00"),
                None,
                0,
                12,
                json.dumps(
                    {
                        "cpu": "Core Ultra 7",
                        "ram_gb": 16,
                        "storage_gb": 1000,
                        "gpu": "Intel Arc",
                        "screen_inches": 14.0,
                        "weight_kg": 1.2,
                    },
                    ensure_ascii=False,
                ),
                "Лёгкий ультрабук для работы и учёбы.",
                deterministic_embed(
                    "Ноутбуки Ноутбук ASUS Zenbook 14 OLED ультрабук работа учёба",
                    dim=dim,
                ),
            ),
        ]
        await conn.executemany(
            """
            INSERT INTO products (
                sku, name, category_id, brand, price, old_price,
                stock_qty, warranty_months, attributes, description, embedding
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10, $11)
            """,
            products,
        )

        policies = [
            (
                "returns",
                "Стандартный возврат",
                "Товар надлежащего качества можно вернуть в течение 14 календарных дней.",
                deterministic_embed(
                    "returns Стандартный возврат вернуть 14 календарных дней",
                    dim=dim,
                ),
            ),
            (
                "delivery",
                "Курьерская доставка",
                "Доставка курьером по Москве занимает 1-2 дня и бесплатна от 15000 руб.",
                deterministic_embed(
                    "delivery Курьерская доставка Москве 1-2 дня бесплатна 15000",
                    dim=dim,
                ),
            ),
        ]
        await conn.executemany(
            """
            INSERT INTO policy_chunks (topic, section_title, content, embedding)
            VALUES ($1, $2, $3, $4)
            """,
            policies,
        )

        await conn.executemany(
            """
            INSERT INTO delivery_rates (
                zone, method, cost, free_from_amount, days_min, days_max
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            [
                ("moscow", "courier", Decimal("390.00"), Decimal("15000.00"), 1, 2),
                ("moscow", "pickup", Decimal("0.00"), None, 0, 1),
            ],
        )

        await conn.executemany(
            """
            INSERT INTO promo_codes (
                code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            [
                (
                    "WELCOME10",
                    "percent",
                    Decimal("10.00"),
                    Decimal("5000.00"),
                    date(2027, 12, 31),
                    True,
                ),
                (
                    "EXPIRED500",
                    "fixed",
                    Decimal("500.00"),
                    Decimal("1000.00"),
                    date(2025, 1, 1),
                    True,
                ),
            ],
        )

        await conn.executemany(
            """
            INSERT INTO store_settings (key, value, description)
            VALUES ($1, $2, $3)
            """,
            [
                ("return_days", "14", "Стандартный срок возврата в днях"),
                ("currency", "RUB", "Валюта магазина"),
            ],
        )


@pytest.fixture
def test_settings() -> Settings:
    """Fresh Settings instance loaded from .env/defaults for tests."""
    return Settings()


@pytest.fixture
def embed_text() -> Callable[[str], list[float]]:
    """Offline deterministic embedder function aligned with EMBEDDING_DIM."""
    return deterministic_embed


@pytest.fixture
async def isolated_db(test_settings: Settings) -> AsyncIterator[str]:
    """Create, initialize, and seed an isolated PostgreSQL DB, then drop it on teardown."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    maint_conn = await _connect_admin(test_settings, database="postgres")
    try:
        await maint_conn.execute(f'DROP DATABASE IF EXISTS "{SERVICE_TEST_DB_NAME}" WITH (FORCE)')
        await maint_conn.execute(f'CREATE DATABASE "{SERVICE_TEST_DB_NAME}"')
    finally:
        await maint_conn.close()

    setup_conn = await _connect_admin(test_settings, database=SERVICE_TEST_DB_NAME)
    try:
        await setup_conn.execute(schema_sql)
        await register_vector(setup_conn)
        await _seed_service_db(setup_conn, dim=test_settings.embedding_dim)
    finally:
        await setup_conn.close()

    try:
        yield SERVICE_TEST_DB_NAME
    finally:
        cleanup_conn = await _connect_admin(test_settings, database="postgres")
        try:
            await cleanup_conn.execute(
                f'DROP DATABASE IF EXISTS "{SERVICE_TEST_DB_NAME}" WITH (FORCE)'
            )
        finally:
            await cleanup_conn.close()


@pytest.fixture
async def ro_engine(
    test_settings: Settings,
    isolated_db: str,
) -> AsyncIterator[AsyncEngine]:
    """Async SQLAlchemy engine bound to the isolated test DB under read-only agent_ro."""
    engine = create_ro_engine(
        test_settings,
        database=isolated_db,
        use_null_pool=True,
    )
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
def ro_session_factory(ro_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Async session factory backed by the read-only test engine."""
    return create_ro_session_factory(ro_engine)


@pytest.fixture
async def ro_session(
    ro_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Read-only AsyncSession connected as agent_ro against the isolated test DB."""
    async with get_ro_session(ro_session_factory) as session:
        yield session
