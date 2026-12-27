"""Tests for services/checkout.py::calculate_checkout (Decimal-only, promos, delivery, stock)."""

import json
from collections.abc import AsyncIterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.config import Settings
from ai_support.db import (
    DeliveryRate,
    PromoCode,
    create_ro_engine,
    create_ro_session_factory,
    get_ro_session,
)
from ai_support.services import (
    CalculateCheckoutInput,
    CheckoutItemInput,
    calculate_checkout,
    evaluate_delivery_quotes,
    evaluate_promo_code,
    resolve_delivery_zone,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "sql" / "schema.sql"
RATES_PATH = REPO_ROOT / "data" / "delivery_rates.json"
PROMOS_PATH = REPO_ROOT / "data" / "promo_codes.json"
SETTINGS_PATH = REPO_ROOT / "data" / "store_settings.json"
CHECKOUT_TEST_DB = "ai_support_checkout_test"


@pytest.fixture
async def checkout_session(test_settings: Settings) -> AsyncIterator[AsyncSession]:
    """Isolated PostgreSQL DB seeded with real rates/promos/settings and test products."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    maint = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database="postgres",
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await maint.execute(f'DROP DATABASE IF EXISTS "{CHECKOUT_TEST_DB}" WITH (FORCE)')
        await maint.execute(f'CREATE DATABASE "{CHECKOUT_TEST_DB}"')
    finally:
        await maint.close()

    admin_conn = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database=CHECKOUT_TEST_DB,
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await admin_conn.execute(schema_sql)
        rates = json.loads(RATES_PATH.read_text(encoding="utf-8"))
        promos = json.loads(PROMOS_PATH.read_text(encoding="utf-8"))
        store_settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

        async with admin_conn.transaction():
            cat_id = await admin_conn.fetchval(
                "INSERT INTO categories (slug, name, description) VALUES ($1, $2, $3) RETURNING id",
                "gpus",
                "Видеокарты",
                "Тестовые товары",
            )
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
                        "ITEM-14000",
                        "Товар ниже порога 15к",
                        cat_id,
                        "ASUS",
                        Decimal("14000.00"),
                        Decimal("16000.00"),
                        5,
                        24,
                        "{}",
                        "Товар со скидкой 2000 ₽.",
                    ),
                    (
                        "ITEM-2000",
                        "Аксессуар 2000 ₽",
                        cat_id,
                        "Logitech",
                        Decimal("2000.00"),
                        None,
                        10,
                        12,
                        "{}",
                        "Недорогой аксессуар.",
                    ),
                    (
                        "ITEM-LOW-STOCK",
                        "Товар с остатком 1",
                        cat_id,
                        "MSI",
                        Decimal("30000.00"),
                        None,
                        1,
                        36,
                        "{}",
                        "Последняя штука на складе.",
                    ),
                    (
                        "ITEM-OOS",
                        "Товар не в наличии",
                        cat_id,
                        "Gigabyte",
                        Decimal("50000.00"),
                        None,
                        0,
                        36,
                        "{}",
                        "Отсутствует на складе.",
                    ),
                ],
            )
            await admin_conn.executemany(
                """
                INSERT INTO delivery_rates (
                    zone, method, cost, free_from_amount, days_min, days_max
                )
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                [
                    (
                        r["zone"],
                        r["method"],
                        Decimal(r["cost"]),
                        Decimal(r["free_from_amount"]) if r["free_from_amount"] else None,
                        r["days_min"],
                        r["days_max"],
                    )
                    for r in rates
                ],
            )
            await admin_conn.executemany(
                """
                INSERT INTO promo_codes (
                    code, discount_type, discount_value, min_order_amount, valid_until, is_active
                )
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                [
                    (
                        p["code"],
                        p["discount_type"],
                        Decimal(p["discount_value"]),
                        Decimal(p["min_order_amount"]),
                        date.fromisoformat(p["valid_until"]),
                        p["is_active"],
                    )
                    for p in promos
                ],
            )
            await admin_conn.executemany(
                "INSERT INTO store_settings (key, value, description) VALUES ($1, $2, $3)",
                [(s["key"], s["value"], s["description"]) for s in store_settings],
            )
    finally:
        await admin_conn.close()

    engine = create_ro_engine(test_settings, database=CHECKOUT_TEST_DB, use_null_pool=True)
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
            await cleanup.execute(f'DROP DATABASE IF EXISTS "{CHECKOUT_TEST_DB}" WITH (FORCE)')
        finally:
            await cleanup.close()


# --- Pure Decimal offline unit tests ---


def test_resolve_delivery_zone_handles_cities_prefixes_and_unknown_city() -> None:
    assert resolve_delivery_zone("Москва") == "moscow"
    assert resolve_delivery_zone("  г. Москва  ") == "moscow"
    assert resolve_delivery_zone("Санкт-Петербург") == "spb"
    assert resolve_delivery_zone("Питер") == "spb"
    assert resolve_delivery_zone("Казань") == "regions_west"
    assert resolve_delivery_zone("Королёв") == "moscow"
    assert resolve_delivery_zone("Владивосток") == "regions_east"
    assert resolve_delivery_zone("regions_east") == "regions_east"
    assert resolve_delivery_zone("Атлантида") is None


def test_evaluate_promo_code_decimal_active_expired_inactive_and_min_amount() -> None:
    today = date(2026, 12, 22)

    active_pct = PromoCode(
        code="WELCOME10",
        discount_type="percent",
        discount_value=Decimal("10.00"),
        min_order_amount=Decimal("5000.00"),
        valid_until=date(2027, 12, 31),
        is_active=True,
    )
    ok_pct = evaluate_promo_code(
        active_pct,
        requested_code="welcome10",
        eligible_subtotal=Decimal("12345.67"),
        today=today,
    )
    assert ok_pct.applied is True
    assert isinstance(ok_pct.discount_amount, Decimal)
    assert ok_pct.discount_amount == Decimal("1234.57")

    too_small = evaluate_promo_code(
        active_pct,
        requested_code="WELCOME10",
        eligible_subtotal=Decimal("4999.99"),
        today=today,
    )
    assert too_small.applied is False
    assert too_small.discount_amount == Decimal("0.00")

    expired = PromoCode(
        code="SUMMER2026",
        discount_type="percent",
        discount_value=Decimal("12.00"),
        min_order_amount=Decimal("10000.00"),
        valid_until=date(2026, 8, 31),
        is_active=True,
    )
    exp_res = evaluate_promo_code(
        expired,
        requested_code="SUMMER2026",
        eligible_subtotal=Decimal("50000.00"),
        today=today,
    )
    assert exp_res.applied is False
    assert "истёк" in exp_res.reason

    inactive = PromoCode(
        code="VIP25",
        discount_type="percent",
        discount_value=Decimal("25.00"),
        min_order_amount=Decimal("100000.00"),
        valid_until=date(2027, 12, 31),
        is_active=False,
    )
    inact_res = evaluate_promo_code(
        inactive,
        requested_code="VIP25",
        eligible_subtotal=Decimal("150000.00"),
        today=today,
    )
    assert inact_res.applied is False
    assert "неактивен" in inact_res.reason

    # Fixed discount exceeding subtotal must be capped at subtotal (no negative totals).
    big_fixed = PromoCode(
        code="FREE500",
        discount_type="fixed",
        discount_value=Decimal("500.00"),
        min_order_amount=Decimal("0.00"),
        valid_until=date(2027, 3, 31),
        is_active=True,
    )
    capped = evaluate_promo_code(
        big_fixed,
        requested_code="FREE500",
        eligible_subtotal=Decimal("300.00"),
        today=today,
    )
    assert capped.applied is True
    assert capped.discount_amount == Decimal("300.00")

    missing = evaluate_promo_code(
        None,
        requested_code="CRYPTO99",
        eligible_subtotal=Decimal("50000.00"),
        today=today,
    )
    assert missing.applied is False
    assert "не найден" in missing.reason


def test_evaluate_delivery_quotes_free_threshold_transition_strict_decimal() -> None:
    rates = [
        DeliveryRate(
            id=1,
            zone="moscow",
            method="courier",
            cost=Decimal("390.00"),
            free_from_amount=Decimal("15000.00"),
            days_min=1,
            days_max=2,
        ),
        DeliveryRate(
            id=2,
            zone="moscow",
            method="express",
            cost=Decimal("990.00"),
            free_from_amount=None,
            days_min=0,
            days_max=1,
        ),
    ]

    below = evaluate_delivery_quotes(rates, order_subtotal_after_promo=Decimal("14999.99"))
    courier_below = next(q for q in below if q.method == "courier")
    assert courier_below.is_free is False
    assert courier_below.cost == Decimal("390.00")
    assert courier_below.amount_to_free_delivery == Decimal("0.01")

    at_threshold = evaluate_delivery_quotes(rates, order_subtotal_after_promo=Decimal("15000.00"))
    courier_free = next(q for q in at_threshold if q.method == "courier")
    assert courier_free.is_free is True
    assert courier_free.cost == Decimal("0.00")
    assert courier_free.amount_to_free_delivery == Decimal("0.00")

    # Express has no free threshold even above 15000.
    express = next(q for q in at_threshold if q.method == "express")
    assert express.is_free is False
    assert express.cost == Decimal("990.00")
    assert express.amount_to_free_delivery is None


# --- PostgreSQL integration tests under agent_ro ---


async def test_calculate_checkout_free_delivery_threshold_and_promo_stacking(
    checkout_session: AsyncSession,
) -> None:
    today = date(2026, 12, 22)

    # 14000 RUB in Moscow courier (< 15000) -> paid 390 RUB delivery, catalog discount = 2000 RUB.
    below = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-14000", quantity=1)],
            city_or_zone="Москва",
            delivery_method="courier",
        ),
        today=today,
    )
    assert below.ok is True
    assert below.items_subtotal == Decimal("14000.00")
    assert below.catalog_discount_total == Decimal("2000.00")
    assert below.delivery_cost == Decimal("390.00")
    assert below.total == Decimal("14390.00")
    assert below.delivery is not None
    assert below.delivery.amount_to_free_delivery == Decimal("1000.00")

    # Adding ITEM-2000 -> 16000 >= 15000 -> FREE courier delivery!
    above = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[
                CheckoutItemInput(sku="ITEM-14000", quantity=1),
                CheckoutItemInput(sku="ITEM-2000", quantity=1),
            ],
            city_or_zone="Москва",
            delivery_method="courier",
        ),
        today=today,
    )
    assert above.ok is True
    assert above.items_subtotal == Decimal("16000.00")
    assert above.delivery_cost == Decimal("0.00")
    assert above.total == Decimal("16000.00")

    # Applying WELCOME10 (10% = 1600) drops post-promo subtotal to 14400 (< 15000) -> delivery 390!
    with_promo = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[
                CheckoutItemInput(sku="ITEM-14000", quantity=1),
                CheckoutItemInput(sku="ITEM-2000", quantity=1),
            ],
            city_or_zone="Москва",
            delivery_method="courier",
            promo_code="welcome10",
        ),
        today=today,
    )
    assert with_promo.ok is True
    assert with_promo.promo is not None
    assert with_promo.promo.applied is True
    assert with_promo.promo_discount == Decimal("1600.00")
    assert with_promo.delivery_cost == Decimal("390.00")
    assert with_promo.total == Decimal("14790.00")


async def test_calculate_checkout_expired_and_unknown_promos_keep_valid_total(
    checkout_session: AsyncSession,
) -> None:
    today = date(2026, 12, 22)

    expired = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-14000", quantity=2)],
            city_or_zone="Казань",
            delivery_method="pickup_point",
            promo_code="SUMMER2026",
        ),
        today=today,
    )
    assert expired.ok is True
    assert expired.promo is not None
    assert expired.promo.applied is False
    assert expired.promo_discount == Decimal("0.00")
    assert len(expired.warnings) == 1
    # 28000 >= 25000 free_from for regions_west pickup_point -> free delivery.
    assert expired.delivery_cost == Decimal("0.00")
    assert expired.total == Decimal("28000.00")

    invalid = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-14000", quantity=1)],
            city_or_zone="Москва",
            promo_code="FAKE999",
        ),
        today=today,
    )
    assert invalid.ok is True
    assert invalid.promo is not None
    assert invalid.promo.applied is False
    # No method specified -> cheapest option in Moscow is free pickup.
    assert invalid.delivery is not None
    assert invalid.delivery.method == "pickup"
    assert invalid.delivery_cost == Decimal("0.00")
    assert invalid.total == Decimal("14000.00")


async def test_calculate_checkout_handles_stock_shortage_missing_sku_and_unknown_city(
    checkout_session: AsyncSession,
) -> None:
    today = date(2026, 12, 22)

    # Stock shortage: requested 2, available 1.
    shortage = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-LOW-STOCK", quantity=2)],
            city_or_zone="Москва",
        ),
        today=today,
    )
    assert shortage.ok is False
    assert shortage.out_of_stock_skus == ["ITEM-LOW-STOCK"]
    assert shortage.error is not None
    assert "в наличии 1" in shortage.error

    # Out of stock: stock_qty == 0.
    oos = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-OOS", quantity=1)],
            city_or_zone="Москва",
        ),
        today=today,
    )
    assert oos.ok is False
    assert oos.out_of_stock_skus == ["ITEM-OOS"]

    # Missing SKU.
    missing = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="NO-SUCH-SKU", quantity=1)],
            city_or_zone="Москва",
        ),
        today=today,
    )
    assert missing.ok is False
    assert missing.missing_skus == ["NO-SUCH-SKU"]

    # Unknown city.
    unknown_city = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-14000", quantity=1)],
            city_or_zone="НеизвестныйГород",
        ),
        today=today,
    )
    assert unknown_city.ok is False
    assert unknown_city.error is not None
    assert "зону доставки" in unknown_city.error

    # Unsupported delivery method for zone (express is not offered in regions_west).
    bad_method = await calculate_checkout(
        checkout_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku="ITEM-14000", quantity=1)],
            city_or_zone="Казань",
            delivery_method="express",
        ),
        today=today,
    )
    assert bad_method.ok is False
    assert len(bad_method.available_delivery_options) == 2
    assert bad_method.error is not None
    assert "недоступен" in bad_method.error
