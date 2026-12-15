import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts.validate_data import (
    CATEGORY_ATTRIBUTE_SCHEMAS,
    EXPECTED_CATEGORY_COUNTS,
    EXPECTED_POLICY_TOPICS,
    CategorySchema,
    DeliveryRateSchema,
    ProductSchema,
    PromoCodeSchema,
    StoreSettingSchema,
    check_catalog_ratios,
    check_category_consistency,
    find_duplicate_keys,
    parse_policy_markdown,
    validate_dataset,
)

SAMPLE_ATTRIBUTES: dict[str, dict[str, Any]] = {
    "laptops": {
        "cpu": "Intel Core i5-13420H",
        "ram_gb": 16,
        "storage_gb": 512,
        "gpu": "NVIDIA GeForce RTX 4060",
        "screen_inches": 15.6,
        "weight_kg": 1.85,
    },
    "desktops": {
        "cpu": "AMD Ryzen 5 7500F",
        "ram_gb": 32,
        "storage_gb": 1000,
        "gpu": "NVIDIA GeForce RTX 4070",
        "psu_w": 750,
    },
    "cpus": {
        "socket": "AM5",
        "cores": 6,
        "threads": 12,
        "base_ghz": 3.8,
        "tdp_w": 65,
    },
    "gpus": {
        "chip": "RTX 4070 Super",
        "vram_gb": 12,
        "tdp_w": 220,
        "length_mm": 267,
    },
    "motherboards": {
        "socket": "AM5",
        "chipset": "B650",
        "form_factor": "ATX",
        "ram_type": "DDR5",
    },
    "ram": {
        "ram_type": "DDR5",
        "capacity_gb": 32,
        "speed_mhz": 6000,
        "kit": "2x16 ГБ",
    },
    "storage": {
        "type": "NVMe SSD",
        "capacity_gb": 1000,
        "interface": "PCIe 4.0 x4",
        "read_mbps": 7000,
    },
    "psus": {
        "wattage": 750,
        "certification": "80+ Gold",
        "modular": "full",
    },
    "monitors": {
        "diagonal_inches": 27.0,
        "resolution": "2560x1440",
        "panel": "IPS",
        "refresh_hz": 165,
    },
    "keyboards": {
        "connection": "проводная USB-C",
        "switch_type": "механические красные",
        "layout": "TKL 80%",
        "backlight": "RGB",
    },
    "mice": {
        "connection": "беспроводная 2.4 ГГц",
        "dpi": 16000,
        "weight_g": 63,
        "noise_level": "тихая",
    },
    "headphones": {
        "type": "полноразмерные",
        "connection": "Bluetooth 5.3",
        "microphone": True,
        "noise_cancelling": True,
    },
}


def _product_payload(
    *,
    sku: str = "GPU-ASUS-4070S",
    category_slug: str = "gpus",
    price: str = "65000.00",
    old_price: str | None = None,
    stock_qty: int = 5,
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "sku": sku,
        "name": f"Тестовый товар {sku}",
        "category_slug": category_slug,
        "brand": "ASUS",
        "price": price,
        "old_price": old_price,
        "stock_qty": stock_qty,
        "warranty_months": 24,
        "attributes": (
            attributes if attributes is not None else dict(SAMPLE_ATTRIBUTES[category_slug])
        ),
        "description": "Подробное описание тестовой модели.",
    }


def test_all_twelve_categories_and_expected_counts_defined() -> None:
    assert len(CATEGORY_ATTRIBUTE_SCHEMAS) == 12
    assert set(CATEGORY_ATTRIBUTE_SCHEMAS) == set(EXPECTED_CATEGORY_COUNTS)
    assert sum(EXPECTED_CATEGORY_COUNTS.values()) == 400

    for slug, schema_cls in CATEGORY_ATTRIBUTE_SCHEMAS.items():
        validated = schema_cls.model_validate(SAMPLE_ATTRIBUTES[slug])
        assert validated.model_dump() == SAMPLE_ATTRIBUTES[slug]


def test_reference_entity_schemas_enforce_constraints() -> None:
    cat = CategorySchema(slug="  gpus  ", name="Видеокарты")
    assert cat.slug == "gpus"

    with pytest.raises(ValidationError):
        CategorySchema(slug="   ", name="Пустой slug")

    with pytest.raises(ValidationError):
        DeliveryRateSchema(
            zone="moscow",
            method="courier",
            cost=Decimal("390.00"),
            days_min=3,
            days_max=2,
        )

    with pytest.raises(ValidationError):
        PromoCodeSchema(
            code="OVER100",
            discount_type="percent",
            discount_value=Decimal("105.00"),
            min_order_amount=Decimal("0.00"),
            valid_until=date(2027, 12, 31),
            is_active=True,
        )

    setting = StoreSettingSchema(key="return_days", value="14")
    assert setting.value == "14"


def test_parse_policy_markdown_splits_h2_sections_and_keeps_h3() -> None:
    markdown = (
        "# Возврат товара\n\n"
        "Вводный абзац до разделов.\n\n"
        "## Стандартный возврат\n"
        "Срок возврата — 14 дней.\n\n"
        "### Исключения\n"
        "Товар должен сохранить товарный вид.\n\n"
        "## Брак\n"
        "Обмен или возврат денег в течение гарантии.\n"
    )
    chunks = parse_policy_markdown("returns", markdown)
    assert len(chunks) == 2
    assert chunks[0].topic == "returns"
    assert chunks[0].section_title == "Стандартный возврат"
    assert "### Исключения" in chunks[0].content
    assert chunks[1].section_title == "Брак"

    with pytest.raises(ValidationError):
        parse_policy_markdown("returns", "## Пустой раздел\n   \n")


def test_product_schema_accepts_valid_product_and_normalizes_attributes() -> None:
    attrs = dict(SAMPLE_ATTRIBUTES["gpus"])
    attrs["chip"] = "  RTX 4070 Super  "

    product = ProductSchema.model_validate(
        _product_payload(price="65000.00", old_price="72000.00", attributes=attrs)
    )
    assert product.price == Decimal("65000.00")
    assert product.old_price == Decimal("72000.00")
    assert product.attributes["chip"] == "RTX 4070 Super"


def test_product_schema_rejects_invalid_old_price_and_unknown_category() -> None:
    with pytest.raises(ValidationError):
        ProductSchema.model_validate(_product_payload(price="50000.00", old_price="50000.00"))

    with pytest.raises(ValidationError):
        ProductSchema.model_validate(_product_payload(price="50000.00", old_price="45000.00"))

    with pytest.raises(ValidationError):
        ProductSchema.model_validate(
            _product_payload(category_slug="fridges", attributes={"volume_l": 300})
        )


def test_product_schema_rejects_invalid_category_attributes() -> None:
    missing_key = dict(SAMPLE_ATTRIBUTES["gpus"])
    del missing_key["vram_gb"]
    with pytest.raises(ValidationError):
        ProductSchema.model_validate(_product_payload(category_slug="gpus", attributes=missing_key))

    extra_key = dict(SAMPLE_ATTRIBUTES["gpus"])
    extra_key["rgb"] = True
    with pytest.raises(ValidationError):
        ProductSchema.model_validate(_product_payload(category_slug="gpus", attributes=extra_key))

    wrong_type = dict(SAMPLE_ATTRIBUTES["headphones"])
    wrong_type["microphone"] = "yes"
    with pytest.raises(ValidationError):
        ProductSchema.model_validate(
            _product_payload(category_slug="headphones", attributes=wrong_type)
        )


def test_find_duplicate_keys_returns_sorted_unique_duplicates() -> None:
    assert find_duplicate_keys(["SKU-1", "SKU-2", "SKU-3"]) == []
    assert find_duplicate_keys(["B", "A", "B", "A", "B", "C"]) == ["A", "B"]


def test_check_category_consistency_reports_unknown_and_missing_categories() -> None:
    valid_categories = [
        CategorySchema(slug="gpus", name="Видеокарты"),
        CategorySchema(slug="laptops", name="Ноутбуки"),
    ]
    gpu_product = ProductSchema.model_validate(_product_payload(sku="GPU-1", category_slug="gpus"))

    assert check_category_consistency(valid_categories, [gpu_product]) == []

    with_unknown = [*valid_categories, CategorySchema(slug="toasters", name="Тостеры")]
    unknown_errors = check_category_consistency(with_unknown, [gpu_product])
    assert len(unknown_errors) == 1
    assert "toasters" in unknown_errors[0]

    only_laptops = [CategorySchema(slug="laptops", name="Ноутбуки")]
    missing_errors = check_category_consistency(only_laptops, [gpu_product])
    assert len(missing_errors) == 1
    assert "gpus" in missing_errors[0]


def test_check_catalog_ratios_validates_bounds_and_empty_catalog() -> None:
    assert len(check_catalog_ratios([])) >= 1

    balanced = [
        ProductSchema.model_validate(
            _product_payload(
                sku=f"GPU-{i:03d}",
                stock_qty=0 if i < 12 else 5,
                old_price="75000.00" if i < 20 else None,
            )
        )
        for i in range(100)
    ]
    assert check_catalog_ratios(balanced) == []

    no_out_of_stock = [
        ProductSchema.model_validate(
            _product_payload(
                sku=f"GPU-S-{i:03d}",
                stock_qty=5,
                old_price="75000.00" if i < 20 else None,
            )
        )
        for i in range(100)
    ]
    assert len(check_catalog_ratios(no_out_of_stock)) == 1

    too_many_discounts = [
        ProductSchema.model_validate(
            _product_payload(
                sku=f"GPU-D-{i:03d}",
                stock_qty=0 if i < 12 else 5,
                old_price="75000.00" if i < 50 else None,
            )
        )
        for i in range(100)
    ]
    assert len(check_catalog_ratios(too_many_discounts)) == 1


def test_validate_dataset_full_and_catalog_only(tmp_path: Path) -> None:
    catalog_dir = tmp_path / "catalog"
    catalog_dir.mkdir()
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()

    # 25 products: 3 out of stock (12%), 5 discounted (20%).
    slugs = list(CATEGORY_ATTRIBUTE_SCHEMAS)
    products_json = [
        _product_payload(
            sku=f"ITEM-{i:03d}",
            category_slug=slugs[i % len(slugs)],
            stock_qty=0 if i < 3 else 4,
            old_price="75000.00" if i < 5 else None,
        )
        for i in range(25)
    ]
    (catalog_dir / "batch_01.json").write_text(
        json.dumps(products_json, ensure_ascii=False), encoding="utf-8"
    )

    catalog_only_report = validate_dataset(tmp_path, check_ratios=False, catalog_only=True)
    assert catalog_only_report.ok is True
    assert len(catalog_only_report.bundle.products) == 25

    categories_json = [{"slug": slug, "name": f"Категория {slug}"} for slug in slugs]
    (tmp_path / "categories.json").write_text(
        json.dumps(categories_json, ensure_ascii=False), encoding="utf-8"
    )
    for topic in sorted(EXPECTED_POLICY_TOPICS):
        (policies_dir / f"{topic}.md").write_text(
            f"# Тема {topic}\n\n## Основные правила\nТекст правил для {topic}.\n",
            encoding="utf-8",
        )
    (tmp_path / "delivery_rates.json").write_text(
        json.dumps(
            [
                {
                    "zone": "moscow",
                    "method": "courier",
                    "cost": "390.00",
                    "free_from_amount": "15000.00",
                    "days_min": 1,
                    "days_max": 2,
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "promo_codes.json").write_text(
        json.dumps(
            [
                {
                    "code": "WELCOME10",
                    "discount_type": "percent",
                    "discount_value": "10.00",
                    "min_order_amount": "5000.00",
                    "valid_until": "2027-12-31",
                    "is_active": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "store_settings.json").write_text(
        json.dumps([{"key": "return_days", "value": "14", "description": "Срок возврата"}]),
        encoding="utf-8",
    )

    full_report = validate_dataset(tmp_path, check_ratios=True)
    assert full_report.ok is True
    assert len(full_report.bundle.categories) == 12
    assert len(full_report.bundle.policy_chunks) == 5

    # Add a duplicate SKU in a second batch and verify the audit catches it.
    (catalog_dir / "batch_02.json").write_text(
        json.dumps([_product_payload(sku="ITEM-000", category_slug="gpus")]),
        encoding="utf-8",
    )
    broken_report = validate_dataset(tmp_path, check_ratios=True)
    assert broken_report.ok is False
    assert any("ITEM-000" in err for err in broken_report.errors)


def test_validate_data_evil_edge_case() -> None:
    cpu_product = ProductSchema.model_validate(_product_payload(sku="CPU-1", category_slug="cpus"))
    check = check_catalog_ratios([cpu_product])
    assert len(check) == 2
