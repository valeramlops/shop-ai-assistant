"""Strict Pydantic v2 input/output contracts for all 5 consultation services."""

from decimal import Decimal
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    model_validator,
)


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    return value


def _strip_optional_str(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
OptionalStr = Annotated[str | None, BeforeValidator(_strip_optional_str)]
NonNegativeMoney = Annotated[
    Decimal,
    BeforeValidator(_reject_bool),
    Field(ge=0, allow_inf_nan=False),
]
PositiveMoney = Annotated[
    Decimal,
    BeforeValidator(_reject_bool),
    Field(gt=0, allow_inf_nan=False),
]

SortBy = Literal["relevance", "price_asc", "price_desc"]
PolicyTopic = Literal["delivery", "returns", "warranty", "promotions", "payment"]
DeliveryMethod = Literal["pickup", "courier", "express", "pickup_point"]


class ServiceModel(BaseModel):
    """Base strict Pydantic model rejecting unexpected fields."""

    model_config = ConfigDict(extra="forbid")


# --- Service 1: search_products ---


class SearchProductsInput(ServiceModel):
    """Input filters and ranking parameters for hybrid product catalog search."""

    query: OptionalStr = Field(
        default=None,
        max_length=300,
        description="Free-text query (Russian/English product description, specs, or model).",
    )
    category: OptionalStr = Field(
        default=None,
        max_length=64,
        description="Category slug (e.g. 'gpus', 'laptops') or category name.",
    )
    brand: OptionalStr = Field(
        default=None,
        max_length=128,
        description="Manufacturer/brand filter (case-insensitive).",
    )
    sku: OptionalStr = Field(
        default=None,
        max_length=64,
        description="Exact product SKU lookup (case-insensitive).",
    )
    price_min: NonNegativeMoney | None = Field(
        default=None,
        description="Minimum product price in RUB (inclusive).",
    )
    price_max: NonNegativeMoney | None = Field(
        default=None,
        description="Maximum product price in RUB (inclusive).",
    )
    in_stock_only: bool = Field(
        default=True,
        description="When True, only return products with stock_qty > 0.",
    )
    has_discount: bool = Field(
        default=False,
        description="When True, only return products with an active catalog discount (old_price).",
    )
    sort_by: SortBy = Field(
        default="relevance",
        description="Sort order: 'relevance', 'price_asc', or 'price_desc'.",
    )
    limit: StrictInt = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of products to return (1..20).",
    )

    @model_validator(mode="after")
    def validate_price_range(self) -> Self:
        if (
            self.price_min is not None
            and self.price_max is not None
            and self.price_min > self.price_max
        ):
            raise ValueError("price_min cannot be greater than price_max")
        return self


class ProductSearchItem(ServiceModel):
    """Compact product summary returned in catalog search results."""

    sku: NonEmptyStr
    name: NonEmptyStr
    category_slug: NonEmptyStr
    category_name: NonEmptyStr
    brand: NonEmptyStr
    price: PositiveMoney
    old_price: PositiveMoney | None = None
    discount_amount: NonNegativeMoney = Decimal("0.00")
    discount_percent: NonNegativeMoney = Decimal("0.00")
    stock_qty: StrictInt = Field(ge=0)
    in_stock: bool
    warranty_months: StrictInt = Field(ge=0)
    key_attributes: dict[str, Any] = Field(default_factory=dict)
    rrf_score: float | None = None


class SearchProductsOutput(ServiceModel):
    """Structured output of search_products."""

    items: list[ProductSearchItem] = Field(default_factory=list)
    total_found: StrictInt = Field(default=0, ge=0)
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None


# --- Service 2: get_product_details ---


class ProductDetailsInput(ServiceModel):
    """Input for looking up full product specifications by SKU."""

    sku: NonEmptyStr = Field(
        max_length=64,
        description="Exact product SKU (e.g. 'GPU-ASUS-4070S').",
    )


class ProductDetails(ServiceModel):
    """Complete product card including JSONB attributes, discount, warranty, and return window."""

    sku: NonEmptyStr
    name: NonEmptyStr
    category_slug: NonEmptyStr
    category_name: NonEmptyStr
    brand: NonEmptyStr
    price: PositiveMoney
    old_price: PositiveMoney | None = None
    discount_amount: NonNegativeMoney = Decimal("0.00")
    discount_percent: NonNegativeMoney = Decimal("0.00")
    stock_qty: StrictInt = Field(ge=0)
    in_stock: bool
    warranty_months: StrictInt = Field(ge=0)
    return_days: StrictInt = Field(ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    description: str = ""


class ProductDetailsOutput(ServiceModel):
    """Structured output of get_product_details."""

    found: bool
    product: ProductDetails | None = None
    message: str | None = None

    @model_validator(mode="after")
    def validate_found_consistency(self) -> Self:
        if self.found and self.product is None:
            raise ValueError("product must be provided when found is True")
        if not self.found and self.product is not None:
            raise ValueError("product must be None when found is False")
        return self


# --- Service 3: compare_products ---


class CompareProductsInput(ServiceModel):
    """Input for side-by-side structured comparison of 2 to 4 unique products."""

    skus: list[NonEmptyStr] = Field(
        min_length=2,
        max_length=4,
        description="List of 2 to 4 unique product SKUs to compare.",
    )

    @model_validator(mode="after")
    def validate_unique_skus(self) -> Self:
        seen: set[str] = set()
        for sku in self.skus:
            normalized = sku.upper()
            if normalized in seen:
                raise ValueError(f"Duplicate SKU in compare_products: {sku!r}")
            seen.add(normalized)
        return self


class ComparisonAttributeRow(ServiceModel):
    """Single specification row across compared SKUs with difference highlighting."""

    attribute: NonEmptyStr
    values: dict[str, Any]
    is_different: bool


class CompareProductsOutput(ServiceModel):
    """Structured comparison matrix returned by compare_products."""

    products: list[ProductDetails] = Field(default_factory=list)
    missing_skus: list[str] = Field(default_factory=list)
    attribute_matrix: list[ComparisonAttributeRow] = Field(default_factory=list)
    same_category: bool = True
    message: str | None = None


# --- Service 4: search_store_policies ---


class SearchPoliciesInput(ServiceModel):
    """Input for hybrid semantic + full-text RAG search over store policies."""

    query: NonEmptyStr = Field(
        max_length=300,
        description="Customer question about delivery, returns, warranty, promotions, or payment.",
    )
    topic: PolicyTopic | None = Field(
        default=None,
        description="Optional policy topic filter.",
    )
    top_k: StrictInt = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of policy sections to return (1..10).",
    )


class PolicyMatch(ServiceModel):
    """Single matched policy section."""

    topic: PolicyTopic
    section_title: NonEmptyStr
    content: NonEmptyStr
    score: float


class SearchPoliciesOutput(ServiceModel):
    """Structured output of search_store_policies."""

    matches: list[PolicyMatch] = Field(default_factory=list)
    store_constants: dict[str, str] = Field(default_factory=dict)
    message: str | None = None


# --- Service 5: calculate_checkout ---


class CheckoutItemInput(ServiceModel):
    """Single cart line item (SKU + positive quantity) for checkout calculation."""

    sku: NonEmptyStr = Field(max_length=64, description="Product SKU.")
    quantity: StrictInt = Field(
        default=1,
        ge=1,
        le=99,
        description="Quantity of units to calculate (1..99).",
    )


class CalculateCheckoutInput(ServiceModel):
    """Input for deterministic Decimal-based cart, promo, and delivery calculation."""

    items: list[CheckoutItemInput] = Field(
        min_length=1,
        max_length=20,
        description="Non-empty list of unique cart items with quantities.",
    )
    city_or_zone: NonEmptyStr = Field(
        max_length=128,
        description="Delivery city name (e.g. 'Москва', 'Казань') or delivery zone code.",
    )
    delivery_method: DeliveryMethod | None = Field(
        default=None,
        description="Optional preferred delivery method.",
    )
    promo_code: OptionalStr = Field(
        default=None,
        max_length=64,
        description="Optional promo code to validate and apply.",
    )

    @model_validator(mode="after")
    def validate_unique_item_skus(self) -> Self:
        seen: set[str] = set()
        for item in self.items:
            normalized = item.sku.upper()
            if normalized in seen:
                raise ValueError(
                    f"Duplicate SKU in checkout items: {item.sku!r}; combine quantities instead"
                )
            seen.add(normalized)
        return self


class CheckoutLineItem(ServiceModel):
    """Priced cart line item computed strictly in Decimal."""

    sku: NonEmptyStr
    name: NonEmptyStr
    quantity: StrictInt = Field(ge=1)
    unit_price: PositiveMoney
    unit_old_price: PositiveMoney | None = None
    line_subtotal: NonNegativeMoney
    catalog_discount: NonNegativeMoney = Decimal("0.00")
    stock_qty: StrictInt = Field(ge=0)
    in_stock: bool


class DeliveryOptionQuote(ServiceModel):
    """Evaluated delivery method quote with free-shipping threshold details."""

    zone: NonEmptyStr
    method: DeliveryMethod
    cost: NonNegativeMoney
    is_free: bool
    free_from_amount: PositiveMoney | None = None
    amount_to_free_delivery: NonNegativeMoney | None = None
    days_min: StrictInt = Field(ge=0)
    days_max: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def validate_days_range(self) -> Self:
        if self.days_max < self.days_min:
            raise ValueError("days_max cannot be less than days_min")
        return self


class PromoEvaluation(ServiceModel):
    """Result of validating and applying a promo code."""

    code: NonEmptyStr
    applied: bool
    discount_amount: NonNegativeMoney = Decimal("0.00")
    reason: NonEmptyStr


class CalculateCheckoutOutput(ServiceModel):
    """Deterministic Decimal-only checkout breakdown (no DB writes)."""

    ok: bool
    currency: NonEmptyStr = "RUB"
    items: list[CheckoutLineItem] = Field(default_factory=list)
    missing_skus: list[str] = Field(default_factory=list)
    out_of_stock_skus: list[str] = Field(default_factory=list)
    items_subtotal: NonNegativeMoney = Decimal("0.00")
    catalog_discount_total: NonNegativeMoney = Decimal("0.00")
    promo: PromoEvaluation | None = None
    promo_discount: NonNegativeMoney = Decimal("0.00")
    delivery: DeliveryOptionQuote | None = None
    available_delivery_options: list[DeliveryOptionQuote] = Field(default_factory=list)
    delivery_cost: NonNegativeMoney = Decimal("0.00")
    total: NonNegativeMoney = Decimal("0.00")
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
