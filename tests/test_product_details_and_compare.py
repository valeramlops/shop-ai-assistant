"""Tests for services/catalog.py::get_product_details and compare_products (Day 10)."""

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.config import Settings
from ai_support.db import create_ro_engine, create_ro_session_factory, get_ro_session
from ai_support.services import (
    CompareProductsInput,
    ProductDetailsInput,
    compare_products,
    get_product_details,
)
from ai_support.services.catalog import _values_differ

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
DETAILS_TEST_DB = "ai_support_details_test"
CUSTOM_RETURN_DAYS = 21


@pytest.fixture
async def details_session(test_settings: Settings) -> AsyncIterator[AsyncSession]:
    """Isolated PostgreSQL DB with similar product pairs and store_settings under agent_ro."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    maint = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database="postgres",
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await maint.execute(f'DROP DATABASE IF EXISTS "{DETAILS_TEST_DB}" WITH (FORCE)')
        await maint.execute(f'CREATE DATABASE "{DETAILS_TEST_DB}"')
    finally:
        await maint.close()

    admin_conn = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database=DETAILS_TEST_DB,
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await admin_conn.execute(schema_sql)
        async with admin_conn.transaction():
            cat_ids: dict[str, int] = {}
            for slug, name, desc in (
                ("laptops", "Ноутбуки", "Ноутбуки и ультрабуки"),
                ("gpus", "Видеокарты", "Дискретные видеокарты"),
                ("headphones", "Наушники", "Гарнитуры и ANC наушники"),
            ):
                cid = await admin_conn.fetchval(
                    "INSERT INTO categories (slug, name, description) "
                    "VALUES ($1, $2, $3) RETURNING id",
                    slug,
                    name,
                    desc,
                )
                cat_ids[slug] = int(cid)

            seed_products = [
                # Pair of closely related Lenovo IdeaPad Slim 3 models (differ in cpu, ram_gb, gpu).
                (
                    "LAP-LNV-SLIM3-R5",
                    "Ноутбук Lenovo IdeaPad Slim 3 15AMN8",
                    "laptops",
                    "Lenovo",
                    Decimal("44990.00"),
                    Decimal("49990.00"),
                    11,
                    12,
                    {
                        "cpu": "AMD Ryzen 5 7520U",
                        "ram_gb": 8,
                        "storage_gb": 512,
                        "gpu": "AMD Radeon 610M",
                        "screen_inches": 15.6,
                        "weight_kg": 1.62,
                    },
                    "Практичный ноутбук для дома и учёбы с тихим охлаждением.",
                ),
                (
                    "LAP-LNV-SLIM3-I5",
                    "Ноутбук Lenovo IdeaPad Slim 3 15IAH8",
                    "laptops",
                    "Lenovo",
                    Decimal("54990.00"),
                    None,
                    9,
                    12,
                    {
                        "cpu": "Intel Core i5-12450H",
                        "ram_gb": 16,
                        "storage_gb": 512,
                        "gpu": "Intel UHD Graphics",
                        "screen_inches": 15.6,
                        "weight_kg": 1.62,
                    },
                    "Старшая модификация IdeaPad Slim 3 на 8-ядерном процессоре Intel Core i5.",
                ),
                (
                    "LAP-ASUS-VB15-R3",
                    "Ноутбук ASUS Vivobook Go 15",
                    "laptops",
                    "ASUS",
                    Decimal("36990.00"),
                    None,
                    14,
                    12,
                    {
                        "cpu": "AMD Ryzen 3 7320U",
                        "ram_gb": 8,
                        "storage_gb": 256,
                        "gpu": "AMD Radeon 610M",
                        "screen_inches": 15.6,
                        "weight_kg": 1.63,
                    },
                    "Базовый ноутбук для учёбы и браузера.",
                ),
                (
                    "LAP-HP-255G10-R5",
                    "Ноутбук HP 255 G10",
                    "laptops",
                    "HP",
                    Decimal("52990.00"),
                    None,
                    0,
                    24,
                    {
                        "cpu": "AMD Ryzen 5 7530U",
                        "ram_gb": 16,
                        "storage_gb": 512,
                        "gpu": "AMD Radeon Vega",
                        "screen_inches": 15.6,
                        "weight_kg": 1.52,
                    },
                    "Офисный ноутбук, временно отсутствует на складе.",
                ),
                (
                    "GPU-ASUS-4070S",
                    "Видеокарта ASUS RTX 4070 Super 12G",
                    "gpus",
                    "ASUS",
                    Decimal("65000.00"),
                    Decimal("72000.00"),
                    4,
                    36,
                    {
                        "chip": "RTX 4070 Super",
                        "vram_gb": 12,
                        "tdp_w": 220,
                        "length_mm": 267,
                    },
                    "Игровая видеокарта RTX 4070 Super для 2K.",
                ),
                (
                    "HP-SNY-XM5",
                    "Наушники Sony WH-1000XM5",
                    "headphones",
                    "Sony",
                    Decimal("32990.00"),
                    None,
                    5,
                    12,
                    {
                        "type": "over-ear",
                        "connection": "Bluetooth",
                        "microphone": True,
                        "noise_cancelling": True,
                    },
                    "Флагманские полноразмерные наушники с ANC.",
                ),
                (
                    "HP-ATH-M50X",
                    "Наушники Audio-Technica ATH-M50x",
                    "headphones",
                    "Audio-Technica",
                    Decimal("17990.00"),
                    None,
                    8,
                    24,
                    {
                        "type": "over-ear",
                        "connection": "wired",
                        "microphone": False,
                        "noise_cancelling": False,
                    },
                    "Студийные мониторные наушники без ANC и микрофона.",
                ),
            ]
            await admin_conn.executemany(
                """
                INSERT INTO products (
                    sku, name, category_id, brand, price, old_price,
                    stock_qty, warranty_months, attributes, description
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10)
                """,
                [
                    (
                        sku,
                        name,
                        cat_ids[cat_slug],
                        brand,
                        price,
                        old_price,
                        stock_qty,
                        warranty,
                        json.dumps(attrs, ensure_ascii=False),
                        desc,
                    )
                    for (
                        sku,
                        name,
                        cat_slug,
                        brand,
                        price,
                        old_price,
                        stock_qty,
                        warranty,
                        attrs,
                        desc,
                    ) in seed_products
                ],
            )
            await admin_conn.execute(
                "INSERT INTO store_settings (key, value, description) VALUES ($1, $2, $3)",
                "return_days",
                str(CUSTOM_RETURN_DAYS),
                "Тестовый срок возврата",
            )
    finally:
        await admin_conn.close()

    engine = create_ro_engine(test_settings, database=DETAILS_TEST_DB, use_null_pool=True)
    factory = create_ro_session_factory(engine)
    try:
        async with get_ro_session(factory) as session:
            yield session
    finally:
        await engine.dispose()
        cleanup = await asyncpg.connect(
            host=test_settings.postgres_host,
            port=test_settings.postgres_port,
            database="postgres",
            user=test_settings.postgres_user,
            password=test_settings.postgres_password,
        )
        try:
            await cleanup.execute(f'DROP DATABASE IF EXISTS "{DETAILS_TEST_DB}" WITH (FORCE)')
        finally:
            await cleanup.close()


# --- Pure helper tests (offline) ---


def test_values_differ_handles_bool_vs_int_and_numeric_equality() -> None:
    assert _values_differ([True, True]) is False
    assert _values_differ([True, False]) is True
    assert _values_differ([True, 1]) is True
    assert _values_differ([False, 0]) is True
    assert _values_differ([14, 14.0]) is False
    assert _values_differ(["AM5", "AM4"]) is True
    assert _values_differ(["only-one"]) is False


# --- Service 2: get_product_details ---


async def test_get_product_details_returns_full_card_discount_and_store_return_days(
    details_session: AsyncSession,
) -> None:
    res = await get_product_details(
        details_session,
        ProductDetailsInput(sku="gpu-asus-4070s"),
    )
    assert res.found is True
    assert res.message is None
    assert res.product is not None
    card = res.product
    assert card.sku == "GPU-ASUS-4070S"
    assert card.category_slug == "gpus"
    assert card.category_name == "Видеокарты"
    assert card.price == Decimal("65000.00")
    assert card.old_price == Decimal("72000.00")
    assert card.discount_amount == Decimal("7000.00")
    assert card.discount_percent == Decimal("9.72")
    assert card.stock_qty == 4
    assert card.in_stock is True
    assert card.warranty_months == 36
    # Confirms return_days is dynamically read from store_settings (21), not hardcoded to 14.
    assert card.return_days == CUSTOM_RETURN_DAYS
    assert card.attributes == {
        "chip": "RTX 4070 Super",
        "vram_gb": 12,
        "tdp_w": 220,
        "length_mm": 267,
    }
    assert "RTX 4070 Super" in card.description


async def test_get_product_details_returns_out_of_stock_product_and_zero_discount(
    details_session: AsyncSession,
) -> None:
    res = await get_product_details(
        details_session,
        ProductDetailsInput(sku="LAP-HP-255G10-R5"),
    )
    assert res.found is True
    assert res.product is not None
    assert res.product.stock_qty == 0
    assert res.product.in_stock is False
    assert res.product.old_price is None
    assert res.product.discount_amount == Decimal("0.00")
    assert res.product.discount_percent == Decimal("0.00")
    assert res.product.warranty_months == 24
    assert res.product.return_days == CUSTOM_RETURN_DAYS


async def test_get_product_details_handles_not_found_and_sqli_cleanly(
    details_session: AsyncSession,
) -> None:
    missing = await get_product_details(
        details_session,
        ProductDetailsInput(sku="UNKNOWN-SKU-404"),
    )
    assert missing.found is False
    assert missing.product is None
    assert missing.message is not None
    assert "UNKNOWN-SKU-404" in missing.message

    sqli = await get_product_details(
        details_session,
        ProductDetailsInput(sku="' OR '1'='1'; DROP TABLE products; --"),
    )
    assert sqli.found is False
    assert sqli.product is None


# --- Service 3: compare_products ---


async def test_compare_products_similar_laptop_pair_highlights_exact_differences(
    details_session: AsyncSession,
) -> None:
    # Request reverse order to verify requested SKU order is preserved.
    res = await compare_products(
        details_session,
        CompareProductsInput(skus=["lap-lnv-slim3-i5", "LAP-LNV-SLIM3-R5"]),
    )
    assert res.same_category is True
    assert res.missing_skus == []
    assert res.message is None
    assert [p.sku for p in res.products] == ["LAP-LNV-SLIM3-I5", "LAP-LNV-SLIM3-R5"]
    assert all(p.return_days == CUSTOM_RETURN_DAYS for p in res.products)

    by_attr = {row.attribute: row for row in res.attribute_matrix}
    assert set(by_attr.keys()) == {
        "cpu",
        "gpu",
        "ram_gb",
        "screen_inches",
        "storage_gb",
        "weight_kg",
    }

    # Identical attributes across the pair must be flagged is_different=False.
    assert by_attr["storage_gb"].is_different is False
    assert by_attr["screen_inches"].is_different is False
    assert by_attr["weight_kg"].is_different is False

    # Differing attributes must be flagged is_different=True with exact values per SKU.
    assert by_attr["cpu"].is_different is True
    assert by_attr["cpu"].values == {
        "LAP-LNV-SLIM3-I5": "Intel Core i5-12450H",
        "LAP-LNV-SLIM3-R5": "AMD Ryzen 5 7520U",
    }
    assert by_attr["ram_gb"].is_different is True
    assert by_attr["ram_gb"].values == {"LAP-LNV-SLIM3-I5": 16, "LAP-LNV-SLIM3-R5": 8}
    assert by_attr["gpu"].is_different is True


async def test_compare_products_four_laptops_and_boolean_headphone_attributes(
    details_session: AsyncSession,
) -> None:
    four = await compare_products(
        details_session,
        CompareProductsInput(
            skus=[
                "LAP-LNV-SLIM3-R5",
                "LAP-LNV-SLIM3-I5",
                "LAP-ASUS-VB15-R3",
                "LAP-HP-255G10-R5",
            ]
        ),
    )
    assert len(four.products) == 4
    assert four.same_category is True
    assert four.missing_skus == []
    by_attr = {row.attribute: row for row in four.attribute_matrix}
    assert by_attr["screen_inches"].is_different is False
    assert by_attr["storage_gb"].is_different is True
    assert by_attr["weight_kg"].is_different is True

    hp = await compare_products(
        details_session,
        CompareProductsInput(skus=["HP-SNY-XM5", "HP-ATH-M50X"]),
    )
    hp_attrs = {row.attribute: row for row in hp.attribute_matrix}
    assert hp_attrs["type"].is_different is False
    assert hp_attrs["connection"].is_different is True
    assert hp_attrs["microphone"].is_different is True
    assert hp_attrs["noise_cancelling"].values == {"HP-SNY-XM5": True, "HP-ATH-M50X": False}


async def test_compare_products_partial_and_full_missing_skus(
    details_session: AsyncSession,
) -> None:
    # 3 requested: 2 exist, 1 missing -> still produces comparison matrix for the 2 found items.
    partial_ok = await compare_products(
        details_session,
        CompareProductsInput(skus=["LAP-LNV-SLIM3-R5", "MISSING-1", "LAP-LNV-SLIM3-I5"]),
    )
    assert [p.sku for p in partial_ok.products] == ["LAP-LNV-SLIM3-R5", "LAP-LNV-SLIM3-I5"]
    assert partial_ok.missing_skus == ["MISSING-1"]
    assert len(partial_ok.attribute_matrix) == 6
    assert partial_ok.message is not None
    assert "MISSING-1" in partial_ok.message

    # 2 requested: only 1 exists -> not enough items to build a comparison matrix.
    only_one = await compare_products(
        details_session,
        CompareProductsInput(skus=["LAP-LNV-SLIM3-R5", "MISSING-2"]),
    )
    assert [p.sku for p in only_one.products] == ["LAP-LNV-SLIM3-R5"]
    assert only_one.missing_skus == ["MISSING-2"]
    assert only_one.attribute_matrix == []
    assert only_one.message is not None
    assert "MISSING-2" in only_one.message

    # All requested SKUs missing.
    none_found = await compare_products(
        details_session,
        CompareProductsInput(skus=["NOPE-1", "NOPE-2"]),
    )
    assert none_found.products == []
    assert none_found.missing_skus == ["NOPE-1", "NOPE-2"]
    assert none_found.attribute_matrix == []
    assert none_found.message is not None


async def test_compare_products_cross_category_marks_same_category_false(
    details_session: AsyncSession,
) -> None:
    res = await compare_products(
        details_session,
        CompareProductsInput(skus=["GPU-ASUS-4070S", "LAP-LNV-SLIM3-R5"]),
    )
    assert res.same_category is False
    assert res.missing_skus == []
    assert res.message is not None
    assert "разным категориям" in res.message

    by_attr = {row.attribute: row for row in res.attribute_matrix}
    assert by_attr["vram_gb"].values == {"GPU-ASUS-4070S": 12, "LAP-LNV-SLIM3-R5": None}
    assert by_attr["vram_gb"].is_different is True
    assert by_attr["cpu"].values == {
        "GPU-ASUS-4070S": None,
        "LAP-LNV-SLIM3-R5": "AMD Ryzen 5 7520U",
    }
    assert by_attr["cpu"].is_different is True
