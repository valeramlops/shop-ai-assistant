"""Day 14 (KT2) cross-service contract verification and 5-service buyer journey e2e tests."""

import inspect
import json
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.services import (
    TOPIC_SETTING_KEYS,
    CalculateCheckoutInput,
    CheckoutItemInput,
    CompareProductsInput,
    ProductDetailsInput,
    SearchPoliciesInput,
    SearchProductsInput,
    calculate_checkout,
    compare_products,
    compute_discount,
    get_product_details,
    resolve_delivery_zone,
    search_products,
    search_store_policies,
)
from tests.conftest import deterministic_embed

REPO_ROOT = Path(__file__).resolve().parent.parent


class _E2EFakeEmbedder:
    """Offline deterministic embedder for the 5-service buyer journey test."""

    def __init__(self, dim: int = 1024) -> None:
        self.expected_dim = dim

    def embed_query(self, text: str) -> list[float]:
        return deterministic_embed(text, dim=self.expected_dim)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        return [deterministic_embed(item, dim=self.expected_dim) for item in texts]


# --- Offline Stage 2 cross-service contract checks ---


def test_all_five_services_are_async_and_schemas_export_strict_json_schema() -> None:
    service_fns = (
        search_products,
        get_product_details,
        compare_products,
        search_store_policies,
        calculate_checkout,
    )
    assert all(inspect.iscoroutinefunction(fn) for fn in service_fns)

    input_models = (
        SearchProductsInput,
        ProductDetailsInput,
        CompareProductsInput,
        SearchPoliciesInput,
        CalculateCheckoutInput,
    )
    for model_cls in input_models:
        schema = model_cls.model_json_schema()
        assert schema["type"] == "object"
        assert schema.get("additionalProperties") is False
        assert len(schema["properties"]) >= 1


def test_policy_setting_keys_and_delivery_zones_align_with_dataset_files() -> None:
    store_settings = json.loads(
        (REPO_ROOT / "data" / "store_settings.json").read_text(encoding="utf-8")
    )
    dataset_keys = {item["key"] for item in store_settings}
    for topic, keys in TOPIC_SETTING_KEYS.items():
        missing = set(keys) - dataset_keys
        assert not missing, f"Topic {topic!r} references missing store_settings keys: {missing}"

    delivery_rates = json.loads(
        (REPO_ROOT / "data" / "delivery_rates.json").read_text(encoding="utf-8")
    )
    dataset_zones = {rate["zone"] for rate in delivery_rates}
    for zone in dataset_zones:
        assert resolve_delivery_zone(zone) == zone


def test_catalog_discount_math_matches_decimal_precision() -> None:
    amount, pct = compute_discount(Decimal("44990.00"), Decimal("49990.00"))
    assert amount == Decimal("5000.00")
    assert pct == Decimal("10.00")


# --- End-to-end 5-service buyer flow under read-only agent_ro ---


async def test_five_services_end_to_end_buyer_journey_under_agent_ro(
    ro_session: AsyncSession,
) -> None:
    embedder = _E2EFakeEmbedder()

    # 1. Search catalog for RTX GPU in stock.
    search_res = await search_products(
        ro_session,
        SearchProductsInput(query="игровая видеокарта RTX 4070 Super", category="gpus", limit=3),
        embedder=embedder,
    )
    assert len(search_res.items) == 1
    sku = search_res.items[0].sku
    assert sku == "GPU-ASUS-4070S"

    # 2. Fetch full product details.
    details_res = await get_product_details(ro_session, ProductDetailsInput(sku=sku))
    assert details_res.found is True
    assert details_res.product is not None
    assert details_res.product.price == Decimal("65000.00")
    assert details_res.product.return_days == 14

    # 3. Compare found GPU with out-of-stock laptop in the seeded DB.
    compare_res = await compare_products(
        ro_session,
        CompareProductsInput(skus=[sku, "LAP-ASUS-ZEN14"]),
    )
    assert len(compare_res.products) == 2
    assert compare_res.same_category is False
    assert len(compare_res.attribute_matrix) > 0

    # 4. Query store return policy and confirm consistency with product return_days.
    policy_res = await search_store_policies(
        ro_session,
        SearchPoliciesInput(query="вернуть товар надлежащего качества 14 дней", topic="returns"),
        embedder=embedder,
    )
    assert len(policy_res.matches) >= 1
    assert policy_res.store_constants["return_days"] == str(details_res.product.return_days)

    # 5. Calculate checkout with WELCOME10 promo (10%) + Moscow courier (free >= 15000).
    checkout_res = await calculate_checkout(
        ro_session,
        CalculateCheckoutInput(
            items=[CheckoutItemInput(sku=sku, quantity=1)],
            city_or_zone="Москва",
            delivery_method="courier",
            promo_code="WELCOME10",
        ),
        today=date(2026, 12, 24),
    )
    assert checkout_res.ok is True
    assert checkout_res.items_subtotal == Decimal("65000.00")
    assert checkout_res.catalog_discount_total == Decimal("7000.00")
    assert checkout_res.promo_discount == Decimal("6500.00")
    assert checkout_res.delivery_cost == Decimal("0.00")
    assert checkout_res.total == Decimal("58500.00")
