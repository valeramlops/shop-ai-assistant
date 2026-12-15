"""Pydantic schemas for all 6 DB entities, 12 category JSONB schemas, and data/ audit."""

import argparse
import json
import re
import sys
from collections.abc import Iterable
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ShortStr64 = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
ShortStr128 = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
ShortStr255 = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]

PositiveInt = Annotated[StrictInt, Field(gt=0)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PositiveMoney = Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=2)]
NonNegativeMoney = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]

OUT_OF_STOCK_RATIO_RANGE: tuple[float, float] = (0.08, 0.16)
DISCOUNT_RATIO_RANGE: tuple[float, float] = (0.15, 0.25)

EXPECTED_CATEGORY_COUNTS: dict[str, int] = {
    "laptops": 40,
    "desktops": 25,
    "cpus": 30,
    "gpus": 30,
    "motherboards": 30,
    "ram": 30,
    "storage": 35,
    "psus": 25,
    "monitors": 40,
    "keyboards": 40,
    "mice": 40,
    "headphones": 35,
}

EXPECTED_POLICY_TOPICS: frozenset[str] = frozenset(
    {"delivery", "returns", "warranty", "promotions", "payment"}
)

_H2_HEADING_RE = re.compile(r"^##\s+(.*)$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- 12 strict JSONB attribute schemas ---


class LaptopAttributes(StrictModel):
    cpu: NonEmptyStr
    ram_gb: PositiveInt
    storage_gb: PositiveInt
    gpu: NonEmptyStr
    screen_inches: PositiveFloat
    weight_kg: PositiveFloat


class DesktopAttributes(StrictModel):
    cpu: NonEmptyStr
    ram_gb: PositiveInt
    storage_gb: PositiveInt
    gpu: NonEmptyStr
    psu_w: PositiveInt


class CpuAttributes(StrictModel):
    socket: NonEmptyStr
    cores: PositiveInt
    threads: PositiveInt
    base_ghz: PositiveFloat
    tdp_w: PositiveInt


class GpuAttributes(StrictModel):
    chip: NonEmptyStr
    vram_gb: PositiveInt
    tdp_w: PositiveInt
    length_mm: PositiveInt


class MotherboardAttributes(StrictModel):
    socket: NonEmptyStr
    chipset: NonEmptyStr
    form_factor: NonEmptyStr
    ram_type: NonEmptyStr


class RamAttributes(StrictModel):
    ram_type: NonEmptyStr
    capacity_gb: PositiveInt
    speed_mhz: PositiveInt
    kit: NonEmptyStr


class StorageAttributes(StrictModel):
    type: NonEmptyStr
    capacity_gb: PositiveInt
    interface: NonEmptyStr
    read_mbps: PositiveInt


class PsuAttributes(StrictModel):
    wattage: PositiveInt
    certification: NonEmptyStr
    modular: Literal["full", "semi", "non"]


class MonitorAttributes(StrictModel):
    diagonal_inches: PositiveFloat
    resolution: NonEmptyStr
    panel: NonEmptyStr
    refresh_hz: PositiveInt


class KeyboardAttributes(StrictModel):
    connection: NonEmptyStr
    switch_type: NonEmptyStr
    layout: NonEmptyStr
    backlight: NonEmptyStr


class MouseAttributes(StrictModel):
    connection: NonEmptyStr
    dpi: PositiveInt
    weight_g: PositiveInt
    noise_level: NonEmptyStr


class HeadphoneAttributes(StrictModel):
    type: NonEmptyStr
    connection: NonEmptyStr
    microphone: StrictBool
    noise_cancelling: StrictBool


CATEGORY_ATTRIBUTE_SCHEMAS: dict[str, type[StrictModel]] = {
    "laptops": LaptopAttributes,
    "desktops": DesktopAttributes,
    "cpus": CpuAttributes,
    "gpus": GpuAttributes,
    "motherboards": MotherboardAttributes,
    "ram": RamAttributes,
    "storage": StorageAttributes,
    "psus": PsuAttributes,
    "monitors": MonitorAttributes,
    "keyboards": KeyboardAttributes,
    "mice": MouseAttributes,
    "headphones": HeadphoneAttributes,
}


# --- 6 PostgreSQL entity schemas (aligned with sql/schema.sql) ---


class CategorySchema(StrictModel):
    slug: ShortStr64
    name: ShortStr128
    description: str = ""


class ProductSchema(StrictModel):
    sku: ShortStr64
    name: ShortStr255
    category_slug: ShortStr64
    brand: ShortStr128
    price: PositiveMoney
    old_price: PositiveMoney | None = None
    stock_qty: NonNegativeInt = 0
    warranty_months: NonNegativeInt = 12
    attributes: dict[str, Any]
    description: NonEmptyStr

    @model_validator(mode="after")
    def validate_price_and_attributes(self) -> Self:
        if self.old_price is not None:
            if self.old_price <= self.price:
                raise ValueError("old_price must be strictly greater than price")
        category = self.category_slug
        if category not in CATEGORY_ATTRIBUTE_SCHEMAS:
            raise ValueError(f"Unknown category: {category}")
        item_category = CATEGORY_ATTRIBUTE_SCHEMAS[category]
        
        parsed = item_category.model_validate(self.attributes)
        self.attributes = parsed.model_dump()
        return self

class PolicyChunkSchema(StrictModel):
    topic: ShortStr64
    section_title: ShortStr255
    content: NonEmptyStr


class DeliveryRateSchema(StrictModel):
    zone: ShortStr64
    method: ShortStr64
    cost: NonNegativeMoney
    free_from_amount: PositiveMoney | None = None
    days_min: NonNegativeInt
    days_max: NonNegativeInt

    @model_validator(mode="after")
    def validate_days_range(self) -> Self:
        if self.days_max < self.days_min:
            raise ValueError("days_max cannot be less than days_min")
        return self


class PromoCodeSchema(StrictModel):
    code: ShortStr64
    discount_type: Literal["percent", "fixed"]
    discount_value: PositiveMoney
    min_order_amount: NonNegativeMoney
    valid_until: date
    is_active: StrictBool

    @model_validator(mode="after")
    def validate_percent_limit(self) -> Self:
        if self.discount_type == "percent" and self.discount_value > Decimal("100"):
            raise ValueError("Percentage discount cannot exceed 100")
        return self


class StoreSettingSchema(StrictModel):
    key: ShortStr64
    value: NonEmptyStr
    description: str = ""


# --- Dataset integrity and ratio audits ---


def find_duplicate_keys(keys: Iterable[str]) -> list[str]:
    """Return a sorted list of keys that appeared more than once, without duplicates."""
    seen: set[str] = set()
    dublicate: set[str] = set()
    for i in keys:
        if i in seen:
            dublicate.add(i)
        else:
            seen.add(i)

    return sorted(dublicate)

def check_category_consistency(
    categories: list[CategorySchema],
    products: list[ProductSchema],
) -> list[str]:
    """Check consistency between categories.json, validator schemas, and products."""
    directory_set = {category.slug for category in categories}
    product_set = {product.category_slug for product in products}
    category_set = set(CATEGORY_ATTRIBUTE_SCHEMAS)
    errors: list[str] = []

    first_div = directory_set - category_set
    second_div = product_set - directory_set

    if first_div:
        errors.append(f"Unknown categories in categories.json: {', '.join(sorted(first_div))}")

    if second_div:
        errors.append(
            f"Product categories missing from categories.json: {', '.join(sorted(second_div))}"
        )

    return errors


def check_catalog_ratios(products: list[ProductSchema]) -> list[str]:
    """Check out-of-stock (~12%) and discounted (~20%) product ratios."""
    if len(products) == 0:
        return ["Product catalog cannot be empty"]

    total = len(products)
    errors: list[str] = []

    out_of_stock_count = sum(1 for product in products if product.stock_qty == 0)
    discount_count = sum(1 for product in products if product.old_price is not None)
    low_1, high_1 = OUT_OF_STOCK_RATIO_RANGE
    low_2, high_2 = DISCOUNT_RATIO_RANGE

    first_div = out_of_stock_count / total
    second_div = discount_count / total

    if not (low_1 <= first_div):
        errors.append(f"Out-of-stock ratio ({first_div:.1%}) is below minimum {low_1:.0%}")
    elif not (high_1 >= first_div):
        errors.append(f"Out-of-stock ratio ({first_div:.1%}) is above maximum {high_1:.0%}")

    if not (low_2 <= second_div):
        errors.append(f"Discounted ratio ({second_div:.1%}) is below minimum {low_2:.0%}")
    elif not (high_2 >= second_div):
        errors.append(f"Discounted ratio ({second_div:.1%}) is above maximum {high_2:.0%}")

    return errors


def parse_policy_markdown(topic: str, markdown_text: str) -> list[PolicyChunkSchema]:
    """Split a store policy Markdown file into chunks by level-2 (##) headings."""
    chunks: list[PolicyChunkSchema] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in markdown_text.splitlines():
        heading_match = _H2_HEADING_RE.match(line)
        if heading_match is not None:
            if current_title is not None:
                chunks.append(
                    PolicyChunkSchema(
                        topic=topic,
                        section_title=current_title,
                        content="\n".join(current_lines),
                    )
                )
            current_title = heading_match.group(1)
            current_lines = []
        elif current_title is not None:
            current_lines.append(line)

    if current_title is not None:
        chunks.append(
            PolicyChunkSchema(
                topic=topic,
                section_title=current_title,
                content="\n".join(current_lines),
            )
        )

    return chunks


# --- Loading and summary report ---


class DatasetBundle(BaseModel):
    categories: list[CategorySchema] = Field(default_factory=list)
    products: list[ProductSchema] = Field(default_factory=list)
    policy_chunks: list[PolicyChunkSchema] = Field(default_factory=list)
    delivery_rates: list[DeliveryRateSchema] = Field(default_factory=list)
    promo_codes: list[PromoCodeSchema] = Field(default_factory=list)
    store_settings: list[StoreSettingSchema] = Field(default_factory=list)


class ValidationReport(BaseModel):
    bundle: DatasetBundle
    errors: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _load_json_list(path: Path) -> tuple[list[Any], list[str]]:
    if not path.is_file():
        return [], [f"File not found: {path}"]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [], [f"Invalid JSON in {path.name}: {exc}"]
    if not isinstance(raw, list):
        return [], [f"Expected a JSON array in {path.name}"]
    return raw, []


def _validate_records[T: BaseModel](
    raw_items: list[Any],
    schema: type[T],
    source_name: str,
) -> tuple[list[T], list[str]]:
    items: list[T] = []
    errors: list[str] = []
    for idx, raw in enumerate(raw_items):
        try:
            items.append(schema.model_validate(raw))
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(part) for part in first_err["loc"]) or "root"
            errors.append(f"{source_name}[{idx}] ({loc}): {first_err['msg']}")
    return items, errors


def _load_policies(policies_dir: Path) -> tuple[list[PolicyChunkSchema], list[str]]:
    if not policies_dir.is_dir():
        return [], [f"Policies directory not found: {policies_dir}"]

    md_files = sorted(policies_dir.glob("*.md"))
    if not md_files:
        return [], [f"No .md policy files found in {policies_dir}"]

    chunks: list[PolicyChunkSchema] = []
    errors: list[str] = []
    found_topics: set[str] = set()

    for md_path in md_files:
        topic = md_path.stem
        found_topics.add(topic)
        try:
            file_chunks = parse_policy_markdown(topic, md_path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(part) for part in first_err["loc"]) or "root"
            errors.append(f"{md_path.name} ({loc}): {first_err['msg']}")
            continue

        if not file_chunks:
            errors.append(f"Policy file {md_path.name} has no '## ' sections")
            continue
        chunks.extend(file_chunks)

    missing_topics = sorted(EXPECTED_POLICY_TOPICS - found_topics)
    if missing_topics:
        errors.append(f"Missing required policy topics: {', '.join(missing_topics)}")

    return chunks, errors


def validate_dataset(
    data_dir: Path,
    *,
    check_ratios: bool = True,
    catalog_only: bool = False,
) -> ValidationReport:
    """Validate the dataset in data_dir and return a summary report."""
    bundle = DatasetBundle()
    errors: list[str] = []

    catalog_dir = data_dir / "catalog"
    catalog_files = sorted(catalog_dir.glob("*.json")) if catalog_dir.is_dir() else []
    if not catalog_files:
        errors.append(f"No catalog JSON files found in {catalog_dir}")
    else:
        for catalog_file in catalog_files:
            raw_items, load_errors = _load_json_list(catalog_file)
            errors.extend(load_errors)
            valid_items, val_errors = _validate_records(
                raw_items, ProductSchema, f"catalog/{catalog_file.name}"
            )
            bundle.products.extend(valid_items)
            errors.extend(val_errors)

    dup_skus = find_duplicate_keys(product.sku for product in bundle.products)
    if dup_skus:
        errors.append(f"Duplicate SKUs found: {', '.join(dup_skus)}")

    if check_ratios:
        errors.extend(check_catalog_ratios(bundle.products))

    if catalog_only:
        return ValidationReport(bundle=bundle, errors=errors)

    raw_categories, cat_load_errors = _load_json_list(data_dir / "categories.json")
    errors.extend(cat_load_errors)
    bundle.categories, cat_val_errors = _validate_records(
        raw_categories, CategorySchema, "categories.json"
    )
    errors.extend(cat_val_errors)

    dup_categories = find_duplicate_keys(category.slug for category in bundle.categories)
    if dup_categories:
        errors.append(f"Duplicate slugs in categories.json: {', '.join(dup_categories)}")
    errors.extend(check_category_consistency(bundle.categories, bundle.products))

    bundle.policy_chunks, policy_errors = _load_policies(data_dir / "policies")
    errors.extend(policy_errors)

    raw_rates, rate_load_errors = _load_json_list(data_dir / "delivery_rates.json")
    errors.extend(rate_load_errors)
    bundle.delivery_rates, rate_val_errors = _validate_records(
        raw_rates, DeliveryRateSchema, "delivery_rates.json"
    )
    errors.extend(rate_val_errors)
    dup_rates = find_duplicate_keys(f"{r.zone}:{r.method}" for r in bundle.delivery_rates)
    if dup_rates:
        errors.append(f"Duplicate delivery rates (zone:method): {', '.join(dup_rates)}")

    raw_promos, promo_load_errors = _load_json_list(data_dir / "promo_codes.json")
    errors.extend(promo_load_errors)
    bundle.promo_codes, promo_val_errors = _validate_records(
        raw_promos, PromoCodeSchema, "promo_codes.json"
    )
    errors.extend(promo_val_errors)
    dup_promos = find_duplicate_keys(promo.code for promo in bundle.promo_codes)
    if dup_promos:
        errors.append(f"Duplicate promo codes: {', '.join(dup_promos)}")

    raw_settings, setting_load_errors = _load_json_list(data_dir / "store_settings.json")
    errors.extend(setting_load_errors)
    bundle.store_settings, setting_val_errors = _validate_records(
        raw_settings, StoreSettingSchema, "store_settings.json"
    )
    errors.extend(setting_val_errors)
    dup_settings = find_duplicate_keys(setting.key for setting in bundle.store_settings)
    if dup_settings:
        errors.append(f"Duplicate keys in store_settings.json: {', '.join(dup_settings)}")

    return ValidationReport(bundle=bundle, errors=errors)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the electronics store dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Path to the dataset directory (default: data).",
    )
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Validate only data/catalog/*.json (useful while generating batches).",
    )
    parser.add_argument(
        "--skip-ratios",
        action="store_true",
        help="Skip out-of-stock (~12%%) and discount (~20%%) ratio checks.",
    )
    args = parser.parse_args(argv)

    report = validate_dataset(
        args.data_dir,
        check_ratios=not args.skip_ratios,
        catalog_only=args.catalog_only,
    )
    b = report.bundle
    print(
        f"Validated: {len(b.products)} products, {len(b.categories)} categories, "
        f"{len(b.policy_chunks)} policy chunks, {len(b.delivery_rates)} delivery rates, "
        f"{len(b.promo_codes)} promo codes, {len(b.store_settings)} settings. "
        f"Errors: {len(report.errors)}"
    )
    for err in report.errors:
        print(f"ERROR: {err}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
