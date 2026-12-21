"""Tests for async SQLAlchemy read-only engine, 6 ORM models, pgvector, and agent_ro security."""

from collections.abc import Callable
from datetime import date
from decimal import Decimal

import asyncpg
import pytest
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.exc import DBAPIError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from ai_support.config import Settings
from ai_support.db import (
    Base,
    Category,
    DeliveryRate,
    PolicyChunk,
    Product,
    PromoCode,
    StoreSetting,
    build_ro_url,
    create_ro_engine,
    get_ro_session,
)

EXPECTED_TABLES = {
    "categories",
    "products",
    "policy_chunks",
    "delivery_rates",
    "promo_codes",
    "store_settings",
}


# --- Offline engine / URL / metadata contract tests ---


def test_build_ro_url_uses_agent_ro_and_validates_inputs() -> None:
    settings = Settings()
    url = build_ro_url(settings, database="custom_test_db")

    assert url.drivername == "postgresql+asyncpg"
    assert url.username == settings.agent_ro_user
    assert url.username != settings.postgres_user
    assert url.database == "custom_test_db"
    assert settings.agent_ro_password not in url.render_as_string(hide_password=True)

    bad_user_settings = settings.model_copy(update={"agent_ro_user": "   "})
    with pytest.raises(ValueError, match="agent_ro_user"):
        build_ro_url(bad_user_settings)

    with pytest.raises(ValueError, match="database"):
        build_ro_url(settings, database="   ")


def test_create_ro_engine_validates_pool_parameters() -> None:
    settings = Settings()

    with pytest.raises(ValueError, match="pool_size"):
        create_ro_engine(settings, pool_size=0)

    with pytest.raises(ValueError, match="max_overflow"):
        create_ro_engine(settings, max_overflow=-1)


def test_orm_metadata_defines_all_six_tables() -> None:
    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES


# --- PostgreSQL ORM read & schema alignment tests under agent_ro ---


async def test_orm_columns_match_live_schema_sql(ro_session: AsyncSession) -> None:
    rows = await ro_session.execute(
        text(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
            """
        )
    )
    live_columns: dict[str, set[str]] = {}
    for table_name, column_name in rows.all():
        live_columns.setdefault(table_name, set()).add(column_name)

    assert set(live_columns.keys()) == EXPECTED_TABLES
    for table_name, table in Base.metadata.tables.items():
        orm_columns = {col.name for col in table.columns}
        assert orm_columns == live_columns[table_name], (
            f"Column drift detected for table {table_name!r}"
        )


async def test_agent_ro_can_read_all_six_tables_via_orm(
    ro_session: AsyncSession,
    test_settings: Settings,
) -> None:
    current_user = await ro_session.scalar(text("SELECT current_user"))
    assert current_user == test_settings.agent_ro_user

    categories = (await ro_session.scalars(select(Category).order_by(Category.slug))).all()
    assert [cat.slug for cat in categories] == ["gpus", "laptops"]

    products = (
        await ro_session.scalars(
            select(Product).options(selectinload(Product.category)).order_by(Product.sku)
        )
    ).all()
    assert len(products) == 2
    gpu = products[0]
    assert gpu.sku == "GPU-ASUS-4070S"
    assert gpu.category.slug == "gpus"
    assert isinstance(gpu.price, Decimal)
    assert gpu.price == Decimal("65000.00")
    assert gpu.old_price == Decimal("72000.00")
    assert gpu.attributes["chip"] == "RTX 4070 Super"
    assert gpu.attributes["vram_gb"] == 12
    assert gpu.search_tsv is not None

    policies = (await ro_session.scalars(select(PolicyChunk).order_by(PolicyChunk.topic))).all()
    assert [chunk.topic for chunk in policies] == ["delivery", "returns"]
    assert all(chunk.search_tsv is not None for chunk in policies)

    rates = (
        await ro_session.scalars(
            select(DeliveryRate).order_by(DeliveryRate.zone, DeliveryRate.method)
        )
    ).all()
    assert len(rates) == 2
    assert rates[0].cost == Decimal("390.00")
    assert rates[0].free_from_amount == Decimal("15000.00")

    promos = (await ro_session.scalars(select(PromoCode).order_by(PromoCode.code))).all()
    assert {promo.code for promo in promos} == {"WELCOME10", "EXPIRED500"}
    welcome = next(promo for promo in promos if promo.code == "WELCOME10")
    assert welcome.valid_until == date(2027, 12, 31)
    assert welcome.is_active is True

    settings_rows = (
        await ro_session.scalars(select(StoreSetting).order_by(StoreSetting.key))
    ).all()
    assert {row.key: row.value for row in settings_rows} == {
        "currency": "RUB",
        "return_days": "14",
    }


async def test_agent_ro_supports_pgvector_and_fts_queries_via_orm(
    ro_session: AsyncSession,
    embed_text: Callable[[str], list[float]],
) -> None:
    gpu_query_vec = embed_text("игровая видеокарта ASUS RTX 4070 Super")
    stmt = (
        select(
            Product.sku,
            Product.embedding.cosine_distance(gpu_query_vec).label("distance"),
            func.ts_rank_cd(
                Product.search_tsv,
                func.plainto_tsquery("russian", "видеокарта RTX 4070")
                .op("||")(func.plainto_tsquery("simple", "видеокарта RTX 4070")),
            ).label("fts_rank"),
        )
        .order_by("distance")
        .limit(2)
    )
    rows = (await ro_session.execute(stmt)).all()
    assert len(rows) == 2
    assert rows[0].sku == "GPU-ASUS-4070S"
    assert rows[0].distance < rows[1].distance
    assert rows[0].fts_rank > 0

    policy_vec = embed_text("возврат товара 14 календарных дней")
    policy_stmt = (
        select(
            PolicyChunk.topic,
            PolicyChunk.embedding.cosine_distance(policy_vec).label("distance"),
        )
        .order_by("distance")
        .limit(1)
    )
    top_policy = (await ro_session.execute(policy_stmt)).one()
    assert top_policy.topic == "returns"


# --- Security & write-denial tests under agent_ro ---


def _assert_insufficient_privilege(exc_info: pytest.ExceptionInfo[DBAPIError]) -> None:
    orig = exc_info.value.orig
    assert orig is not None
    cause = getattr(orig, "__cause__", orig)
    assert isinstance(cause, asyncpg.InsufficientPrivilegeError) or getattr(
        cause, "sqlstate", None
    ) == "42501"


async def test_agent_ro_rejects_orm_insert_update_delete(
    ro_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    with pytest.raises(ProgrammingError) as insert_exc:
        async with get_ro_session(ro_session_factory) as session:
            session.add(StoreSetting(key="injected", value="hacked", description="nope"))
            await session.flush()
    _assert_insufficient_privilege(insert_exc)

    with pytest.raises(ProgrammingError) as update_exc:
        async with get_ro_session(ro_session_factory) as session:
            await session.execute(
                update(Product).where(Product.sku == "GPU-ASUS-4070S").values(price=Decimal("1.00"))
            )
    _assert_insufficient_privilege(update_exc)

    with pytest.raises(ProgrammingError) as delete_exc:
        async with get_ro_session(ro_session_factory) as session:
            await session.execute(delete(PromoCode).where(PromoCode.code == "WELCOME10"))
    _assert_insufficient_privilege(delete_exc)

    # Confirm DB data was not mutated and session factory remains healthy.
    async with get_ro_session(ro_session_factory) as session:
        gpu_price = await session.scalar(
            select(Product.price).where(Product.sku == "GPU-ASUS-4070S")
        )
        assert gpu_price == Decimal("65000.00")
        assert await session.scalar(select(func.count(PromoCode.code))) == 2
        assert await session.scalar(select(func.count(StoreSetting.key))) == 2


@pytest.mark.parametrize(
    "sql_statement",
    [
        "INSERT INTO categories (slug, name) VALUES ('hack', 'Hack')",
        "UPDATE categories SET name = 'Hacked' WHERE slug = 'gpus'",
        "DELETE FROM categories WHERE slug = 'gpus'",
        "UPDATE products SET stock_qty = 999 WHERE sku = 'GPU-ASUS-4070S'",
        "DELETE FROM products",
        "INSERT INTO policy_chunks (topic, section_title, content) VALUES ('t', 's', 'c')",
        "DELETE FROM delivery_rates",
        "UPDATE promo_codes SET is_active = false WHERE code = 'WELCOME10'",
        "INSERT INTO store_settings (key, value) VALUES ('evil', '1')",
        "TRUNCATE TABLE store_settings",
        "DROP TABLE store_settings",
        "ALTER TABLE products ADD COLUMN evil TEXT",
        "CREATE TABLE rogue_table (id INT)",
    ],
)
async def test_agent_ro_rejects_raw_sql_writes_and_ddl(
    ro_session_factory: async_sessionmaker[AsyncSession],
    sql_statement: str,
) -> None:
    with pytest.raises(ProgrammingError) as exc_info:
        async with get_ro_session(ro_session_factory) as session:
            await session.execute(text(sql_statement))
    _assert_insufficient_privilege(exc_info)


@pytest.mark.parametrize(
    "escalation_sql",
    [
        "SET ROLE postgres",
        "ALTER ROLE agent_ro WITH SUPERUSER",
        "CREATE EXTENSION IF NOT EXISTS pgcrypto",
    ],
)
async def test_agent_ro_rejects_privilege_escalation(
    ro_session_factory: async_sessionmaker[AsyncSession],
    escalation_sql: str,
) -> None:
    with pytest.raises(ProgrammingError) as exc_info:
        async with get_ro_session(ro_session_factory) as session:
            await session.execute(text(escalation_sql))
    _assert_insufficient_privilege(exc_info)


async def test_agent_ro_self_grant_grants_no_write_privileges(
    ro_session_factory: async_sessionmaker[AsyncSession],
    test_settings: Settings,
) -> None:
    # PostgreSQL emits a warning and grants nothing when a non-owner runs GRANT;
    # verify write privileges remain denied and DELETE still fails with 42501.
    async with get_ro_session(ro_session_factory) as session:
        await session.execute(text("GRANT ALL PRIVILEGES ON TABLE products TO agent_ro"))
        for privilege in ("INSERT", "UPDATE", "DELETE", "TRUNCATE"):
            allowed = await session.scalar(
                text("SELECT has_table_privilege(:role, 'products', :priv)"),
                {"role": test_settings.agent_ro_user, "priv": privilege},
            )
            assert allowed is False

    with pytest.raises(ProgrammingError) as exc_info:
        async with get_ro_session(ro_session_factory) as session:
            await session.execute(text("DELETE FROM products"))
    _assert_insufficient_privilege(exc_info)
