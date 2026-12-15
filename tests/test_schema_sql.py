from collections.abc import AsyncIterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest

from ai_support.config import Settings

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
TEST_DB_NAME = "ai_support_schema_test"
EXPECTED_TABLES = {
    "categories",
    "products",
    "policy_chunks",
    "delivery_rates",
    "promo_codes",
    "store_settings",
}


async def _connect(
    settings: Settings,
    *,
    database: str,
    user: str,
    password: str,
) -> asyncpg.Connection:
    return await asyncpg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=database,
        user=user,
        password=password,
    )


@pytest.fixture
async def schema_db() -> AsyncIterator[tuple[Settings, asyncpg.Connection]]:
    settings = Settings()
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    admin_maint = await _connect(
        settings,
        database="postgres",
        user=settings.postgres_user,
        password=settings.postgres_password,
    )
    try:
        await admin_maint.execute(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)')
        await admin_maint.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    finally:
        await admin_maint.close()

    admin_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )
    try:
        # Apply the schema twice to verify idempotency on a clean database.
        await admin_conn.execute(schema_sql)
        await admin_conn.execute(schema_sql)
        yield settings, admin_conn
    finally:
        await admin_conn.close()
        cleanup_conn = await _connect(
            settings,
            database="postgres",
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
        try:
            await cleanup_conn.execute(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)')
        finally:
            await cleanup_conn.close()


async def test_schema_creates_extension_and_all_six_tables(
    schema_db: tuple[Settings, asyncpg.Connection],
) -> None:
    _, conn = schema_db

    has_vector = await conn.fetchval(
        "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
    )
    assert has_vector is True

    rows = await conn.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
    )
    assert {row["table_name"] for row in rows} == EXPECTED_TABLES


async def test_products_and_promo_codes_check_constraints(
    schema_db: tuple[Settings, asyncpg.Connection],
) -> None:
    _, conn = schema_db

    category_id = await conn.fetchval(
        "INSERT INTO categories (slug, name) VALUES ($1, $2) RETURNING id",
        "gpus",
        "Видеокарты",
    )

    await conn.execute(
        """
        INSERT INTO products (sku, name, category_id, brand, price, old_price, stock_qty)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        """,
        "GPU-VALID-1",
        "RTX 4070",
        category_id,
        "ASUS",
        Decimal("65000.00"),
        Decimal("72000.00"),
        5,
    )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO products (sku, name, category_id, brand, price, stock_qty)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "GPU-BAD-PRICE",
            "Broken Price",
            category_id,
            "ASUS",
            Decimal("0.00"),
            1,
        )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO products (sku, name, category_id, brand, price, old_price, stock_qty)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            "GPU-BAD-OLD",
            "Broken Discount",
            category_id,
            "ASUS",
            Decimal("50000.00"),
            Decimal("50000.00"),
            1,
        )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO products (sku, name, category_id, brand, price, stock_qty)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "GPU-BAD-STOCK",
            "Negative Stock",
            category_id,
            "ASUS",
            Decimal("50000.00"),
            -1,
        )

    await conn.execute(
        """
        INSERT INTO promo_codes (
            code, discount_type, discount_value, min_order_amount, valid_until, is_active
        )
        VALUES ($1, $2, $3, $4, $5, $6)
        """,
        "SPRING15",
        "percent",
        Decimal("15.00"),
        Decimal("5000.00"),
        date(2027, 12, 31),
        True,
    )
    await conn.execute(
        """
        INSERT INTO promo_codes (
            code, discount_type, discount_value, min_order_amount, valid_until, is_active
        )
        VALUES ($1, $2, $3, $4, $5, $6)
        """,
        "FIX1000",
        "fixed",
        Decimal("1000.00"),
        Decimal("0.00"),
        date(2027, 12, 31),
        True,
    )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO promo_codes (
                code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "BADTYPE",
            "bonus",
            Decimal("10.00"),
            Decimal("0.00"),
            date(2027, 12, 31),
            True,
        )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO promo_codes (
                code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "ZERODISC",
            "fixed",
            Decimal("0.00"),
            Decimal("0.00"),
            date(2027, 12, 31),
            True,
        )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO promo_codes (
                code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "OVER100",
            "percent",
            Decimal("120.00"),
            Decimal("0.00"),
            date(2027, 12, 31),
            True,
        )

    with pytest.raises(asyncpg.CheckViolationError):
        await conn.execute(
            """
            INSERT INTO promo_codes (
                code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "NEGMIN",
            "fixed",
            Decimal("500.00"),
            Decimal("-1.00"),
            date(2027, 12, 31),
            True,
        )


async def test_products_search_tsv_auto_updates_for_sku_brand_and_russian(
    schema_db: tuple[Settings, asyncpg.Connection],
) -> None:
    _, conn = schema_db

    category_id = await conn.fetchval(
        "INSERT INTO categories (slug, name) VALUES ($1, $2) RETURNING id",
        "gpus",
        "Видеокарты",
    )
    product_id = await conn.fetchval(
        """
        INSERT INTO products (sku, name, category_id, brand, price, stock_qty, description)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        RETURNING id
        """,
        "GPU-NV-4070S",
        "Видеокарта игровая RTX 4070 Super",
        category_id,
        "ASUS",
        Decimal("69990.00"),
        3,
        "Тихое охлаждение с тремя вентиляторами",
    )

    row = await conn.fetchrow(
        """
        SELECT
            search_tsv IS NOT NULL AS has_tsv,
            search_tsv @@ plainto_tsquery('simple', 'GPU-NV-4070S') AS match_sku,
            search_tsv @@ plainto_tsquery('simple', 'ASUS') AS match_brand,
            search_tsv @@ plainto_tsquery('russian', 'игровые') AS match_name_ru,
            search_tsv @@ plainto_tsquery('russian', 'охлаждения') AS match_desc_ru,
            ts_rank(search_tsv, plainto_tsquery('simple', 'ASUS')) AS brand_rank,
            ts_rank(search_tsv, plainto_tsquery('russian', 'охлаждения')) AS desc_rank
        FROM products
        WHERE id = $1
        """,
        product_id,
    )
    assert row is not None
    assert row["has_tsv"] is True
    assert row["match_sku"] is True
    assert row["match_brand"] is True
    assert row["match_name_ru"] is True
    assert row["match_desc_ru"] is True
    assert row["brand_rank"] > row["desc_rank"]

    await conn.execute(
        "UPDATE products SET name = $1 WHERE id = $2",
        "Компактная видеокарта для монтажа",
        product_id,
    )
    updated_match = await conn.fetchval(
        "SELECT search_tsv @@ plainto_tsquery('russian', 'монтаж') FROM products WHERE id = $1",
        product_id,
    )
    assert updated_match is True


async def test_indexes_exist_for_hybrid_search_and_filters(
    schema_db: tuple[Settings, asyncpg.Connection],
) -> None:
    _, conn = schema_db

    rows = await conn.fetch(
        "SELECT tablename, indexdef FROM pg_indexes WHERE schemaname = 'public'"
    )
    by_table: dict[str, list[str]] = {}
    for row in rows:
        by_table.setdefault(row["tablename"], []).append(row["indexdef"].lower())

    product_indexes = by_table.get("products", [])
    policy_indexes = by_table.get("policy_chunks", [])

    assert any("using gin" in idx and "search_tsv" in idx for idx in product_indexes)
    assert any("using gin" in idx and "search_tsv" in idx for idx in policy_indexes)

    for col in ("category_id", "brand", "price", "stock_qty"):
        assert any("using btree" in idx and f"({col})" in idx for idx in product_indexes), (
            f"Expected a B-tree index on products({col})"
        )
    assert any("using btree" in idx and "(topic)" in idx for idx in policy_indexes)


async def test_agent_ro_has_select_only_privileges(
    schema_db: tuple[Settings, asyncpg.Connection],
) -> None:
    settings, admin_conn = schema_db

    await admin_conn.execute(
        "INSERT INTO categories (slug, name) VALUES ($1, $2)",
        "laptops",
        "Ноутбуки",
    )

    ro_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.agent_ro_user,
        password=settings.agent_ro_password,
    )
    try:
        for table in EXPECTED_TABLES:
            count = await ro_conn.fetchval(f'SELECT count(*) FROM "{table}"')
            assert isinstance(count, int)

        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await ro_conn.execute(
                "INSERT INTO store_settings (key, value) VALUES ('hack', '1')"
            )

        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await ro_conn.execute("DELETE FROM categories")

        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await ro_conn.execute("DROP TABLE store_settings")

        await admin_conn.execute("CREATE TABLE future_audit_check (id INT)")
        future_count = await ro_conn.fetchval("SELECT count(*) FROM future_audit_check")
        assert future_count == 0

        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await ro_conn.execute("INSERT INTO future_audit_check (id) VALUES (1)")
    finally:
        await ro_conn.close()


async def test_schema_evil_edge_case_first(
        schema_db: tuple[Settings, asyncpg.Connection], ) -> None:
    settings, admin_conn = schema_db
    with pytest.raises(asyncpg.CheckViolationError):
        await admin_conn.execute(
            """
            INSERT INTO promo_codes (
            code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "   ",
            "fixed",
            Decimal("10.00"),
            Decimal("0.00"),
            date(2027, 10, 13),
            True,
        )

async def test_schema_evil_edge_case_second(
        schema_db: tuple[Settings, asyncpg.Connection], ) -> None:
    stg, owner_conn = schema_db
    await owner_conn.execute(
        """
        INSERT INTO promo_codes (code, discount_type, discount_value,
            min_order_amount, valid_until, is_active) 
        VALUES ($1, $2, $3, $4, $5, $6)
        """,
        "TEST_CODE",
        "fixed",
        Decimal("1000.00"),
        Decimal("5000.00"),
        date(2027, 12, 10),
        True,
    )
    reader_conn = await _connect(stg, database=TEST_DB_NAME,
        user=stg.agent_ro_user, password=stg.agent_ro_password)
    try:
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await reader_conn.execute(
                """
                UPDATE promo_codes SET code = $1 WHERE code = $2;
                """,
                'new_code',
                'TEST_CODE',
            )
            
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await reader_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS products_v2 (
                id SERIAL PRIMARY KEY,
                name VARCHAR(64) NOT NULL
                );
                """
            )
    finally:
        await reader_conn.close()