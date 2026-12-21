"""Offline unit tests for LocalEmbeddingService and Pydantic schemas of all 5 services."""

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from ai_support.config import Settings
from ai_support.services import (
    CalculateCheckoutInput,
    CalculateCheckoutOutput,
    CheckoutItemInput,
    CompareProductsInput,
    DeliveryOptionQuote,
    LocalEmbeddingService,
    ProductDetails,
    ProductDetailsInput,
    ProductDetailsOutput,
    SearchPoliciesInput,
    SearchProductsInput,
    get_embedding_service,
)


class _FakeArray:
    """Minimal numpy-like wrapper exposing .tolist() for offline tests."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def tolist(self) -> Any:
        return self._data


class _FakeSentenceTransformer:
    """Deterministic unnormalized fake backend tracking encode calls and batch sizes."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.query_calls: list[str] = []
        self.document_batches: list[list[str]] = []

    def _raw_vector(self, text: str) -> list[float]:
        # Intentionally unnormalized (norm != 1.0) so tests verify explicit L2 normalization.
        base = float((sum(ord(ch) for ch in text) % 7) + 1)
        return [base + idx for idx in range(self.dim)]

    def encode_query(
        self,
        text: str,
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> _FakeArray:
        self.query_calls.append(text)
        return _FakeArray(self._raw_vector(text))

    def encode_document(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> _FakeArray:
        batch = list(texts)
        self.document_batches.append(batch)
        return _FakeArray([self._raw_vector(item) for item in batch])


# --- LocalEmbeddingService tests (lazy load, L2 normalization, LRU cache, edge cases) ---


def test_embedding_service_loads_model_lazily_and_only_once() -> None:
    created: list[str] = []
    backend = _FakeSentenceTransformer(dim=4)

    def factory(model_name: str) -> _FakeSentenceTransformer:
        created.append(model_name)
        return backend

    service = LocalEmbeddingService("fake/model", expected_dim=4, model_factory=factory)
    assert service.is_loaded is False
    assert created == []
    assert service.embed_documents([]) == []
    assert service.is_loaded is False

    vec = service.embed_query("игровая видеокарта")
    assert service.is_loaded is True
    assert created == ["fake/model"]
    assert len(vec) == 4
    assert math.sqrt(sum(v * v for v in vec)) == pytest.approx(1.0)

    service.embed_documents(["doc 1", "doc 2"])
    assert created == ["fake/model"]


def test_embedding_service_query_lru_cache_hits_evicts_and_prevents_mutation() -> None:
    backend = _FakeSentenceTransformer(dim=4)
    service = LocalEmbeddingService(
        "fake/model",
        expected_dim=4,
        cache_size=2,
        model_factory=lambda _: backend,
    )

    first = service.embed_query("RTX 4070")
    second = service.embed_query("  RTX 4070  ")
    assert first == second
    assert backend.query_calls == ["RTX 4070"]
    assert service.cache_info().hits == 1
    assert service.cache_info().misses == 1

    # Mutating a returned list must not corrupt the cached tuple.
    first[0] = 999.0
    third = service.embed_query("RTX 4070")
    assert third == second
    assert third[0] != 999.0

    # Fill cache beyond maxsize=2 to trigger LRU eviction of "RTX 4070".
    service.embed_query("DDR5 32GB")
    service.embed_query("AM5 процессор")
    assert service.cache_info().currsize == 2

    service.embed_query("RTX 4070")
    assert backend.query_calls == ["RTX 4070", "DDR5 32GB", "AM5 процессор", "RTX 4070"]

    service.clear_cache()
    assert service.cache_info().currsize == 0


def test_embedding_service_zero_cache_disables_caching() -> None:
    backend = _FakeSentenceTransformer(dim=4)
    service = LocalEmbeddingService(
        "fake/model",
        expected_dim=4,
        cache_size=0,
        model_factory=lambda _: backend,
    )

    service.embed_query("мышь")
    service.embed_query("мышь")
    assert backend.query_calls == ["мышь", "мышь"]


def test_embedding_service_documents_batching_and_validation_errors() -> None:
    backend = _FakeSentenceTransformer(dim=4)
    service = LocalEmbeddingService(
        "fake/model",
        expected_dim=4,
        model_factory=lambda _: backend,
    )

    docs = service.embed_documents(["a", "b", "c", "d", "e"], batch_size=2)
    assert len(docs) == 5
    assert [len(batch) for batch in backend.document_batches] == [2, 2, 1]
    for vec in docs:
        assert len(vec) == 4
        assert math.sqrt(sum(v * v for v in vec)) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="model_name"):
        LocalEmbeddingService("   ")
    with pytest.raises(ValueError, match="expected_dim"):
        LocalEmbeddingService("fake/model", expected_dim=0)
    with pytest.raises(ValueError, match="cache_size"):
        LocalEmbeddingService("fake/model", cache_size=-1)
    with pytest.raises(ValueError, match="Query text"):
        service.embed_query("   ")
    with pytest.raises(ValueError, match="batch_size"):
        service.embed_documents(["a"], batch_size=0)


@pytest.mark.parametrize(
    ("bad_vector", "error_match"),
    [
        ([1.0, 2.0], "has dim 2, expected 4"),
        ([1.0, float("nan"), 0.0, 0.0], "non-finite"),
        ([1.0, float("inf"), 0.0, 0.0], "non-finite"),
        ([0.0, 0.0, 0.0, 0.0], "zero L2 norm"),
    ],
)
def test_embedding_service_rejects_malformed_vectors(
    bad_vector: list[float],
    error_match: str,
) -> None:
    class _BrokenBackend:
        def encode_query(self, text: str, **_: Any) -> list[float]:
            return bad_vector

        def encode_document(self, texts: Sequence[str], **_: Any) -> list[list[float]]:
            return [bad_vector for _ in texts]

    service = LocalEmbeddingService(
        "fake/broken",
        expected_dim=4,
        model_factory=lambda _: _BrokenBackend(),
    )
    with pytest.raises(ValueError, match=error_match):
        service.embed_query("test")
    with pytest.raises(ValueError, match=error_match):
        service.embed_documents(["test"])


def test_embedding_service_rejects_mismatched_document_batch_count() -> None:
    class _TruncatingBackend:
        def encode_document(self, texts: Sequence[str], **_: Any) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0]]

    service = LocalEmbeddingService(
        "fake/trunc",
        expected_dim=4,
        model_factory=lambda _: _TruncatingBackend(),
    )
    with pytest.raises(ValueError, match="returned 1 vectors, expected 2"):
        service.embed_documents(["one", "two"], batch_size=2)


def test_get_embedding_service_uses_settings_and_stays_lazy() -> None:
    custom = Settings().model_copy(update={"embedding_model": "custom/emb", "embedding_dim": 512})
    service = get_embedding_service(custom)
    assert service.model_name == "custom/emb"
    assert service.expected_dim == 512
    assert service.is_loaded is False


# --- Service 1: SearchProductsInput ---


def test_search_products_input_valid_and_whitespace_normalization() -> None:
    payload = SearchProductsInput(
        query="  RTX 4070  ",
        category="   ",
        brand=" ASUS ",
        sku="",
        price_min=Decimal("50000"),
        price_max=Decimal("50000"),
        sort_by="price_asc",
        limit=10,
    )
    assert payload.query == "RTX 4070"
    assert payload.category is None
    assert payload.brand == "ASUS"
    assert payload.sku is None
    assert payload.price_min == Decimal("50000")
    assert payload.price_max == Decimal("50000")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"price_min": Decimal("70000"), "price_max": Decimal("50000")},
        {"price_min": Decimal("-1")},
        {"price_max": Decimal("-0.01")},
        {"price_min": True},
        {"price_max": Decimal("NaN")},
        {"limit": 0},
        {"limit": 21},
        {"limit": True},
        {"sort_by": "newest"},
        {"unexpected_field": "x"},
    ],
)
def test_search_products_input_rejects_invalid_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SearchProductsInput(**kwargs)


# --- Service 2: ProductDetailsInput / ProductDetailsOutput ---


def test_product_details_schemas_validate_sku_and_found_invariant() -> None:
    req = ProductDetailsInput(sku="  GPU-ASUS-4070S  ")
    assert req.sku == "GPU-ASUS-4070S"

    with pytest.raises(ValidationError):
        ProductDetailsInput(sku="   ")

    sample = ProductDetails(
        sku="GPU-ASUS-4070S",
        name="ASUS RTX 4070 Super",
        category_slug="gpus",
        category_name="Видеокарты",
        brand="ASUS",
        price=Decimal("65000.00"),
        old_price=Decimal("72000.00"),
        discount_amount=Decimal("7000.00"),
        discount_percent=Decimal("9.72"),
        stock_qty=4,
        in_stock=True,
        warranty_months=36,
        return_days=14,
        attributes={"vram_gb": 12},
        description="Тихое охлаждение.",
    )
    assert ProductDetailsOutput(found=True, product=sample).found is True
    assert ProductDetailsOutput(found=False, product=None, message="Не найден").found is False

    with pytest.raises(ValidationError, match="product must be provided"):
        ProductDetailsOutput(found=True, product=None)
    with pytest.raises(ValidationError, match="product must be None"):
        ProductDetailsOutput(found=False, product=sample)


# --- Service 3: CompareProductsInput ---


def test_compare_products_input_enforces_2_to_4_unique_skus() -> None:
    valid = CompareProductsInput(skus=[" GPU-1 ", "GPU-2", "GPU-3"])
    assert valid.skus == ["GPU-1", "GPU-2", "GPU-3"]

    assert len(CompareProductsInput(skus=["A", "B", "C", "D"]).skus) == 4

    for invalid_skus in (
        [],
        ["GPU-1"],
        ["A", "B", "C", "D", "E"],
        ["GPU-1", "GPU-1"],
        ["GPU-1", "gpu-1"],
        ["GPU-1", "   "],
    ):
        with pytest.raises(ValidationError):
            CompareProductsInput(skus=invalid_skus)


# --- Service 4: SearchPoliciesInput ---


def test_search_policies_input_validates_query_topic_and_top_k() -> None:
    for topic in ("delivery", "returns", "warranty", "promotions", "payment"):
        parsed = SearchPoliciesInput(query="условия", topic=topic, top_k=3)
        assert parsed.topic == topic

    for kwargs in (
        {"query": "   "},
        {"query": "доставка", "topic": "discounts"},
        {"query": "доставка", "top_k": 0},
        {"query": "доставка", "top_k": 11},
        {"query": "доставка", "extra": 1},
    ):
        with pytest.raises(ValidationError):
            SearchPoliciesInput(**kwargs)


# --- Service 5: CalculateCheckoutInput & output invariants ---


def test_calculate_checkout_input_validates_items_quantities_and_delivery() -> None:
    parsed = CalculateCheckoutInput(
        items=[
            CheckoutItemInput(sku="GPU-ASUS-4070S", quantity=1),
            CheckoutItemInput(sku="MOU-LOGI-1", quantity=2),
        ],
        city_or_zone="  Москва  ",
        delivery_method="courier",
        promo_code="   ",
    )
    assert parsed.city_or_zone == "Москва"
    assert parsed.promo_code is None

    for kwargs in (
        {"items": [], "city_or_zone": "Москва"},
        {"items": [{"sku": "GPU-1", "quantity": 0}], "city_or_zone": "Москва"},
        {"items": [{"sku": "GPU-1", "quantity": -2}], "city_or_zone": "Москва"},
        {"items": [{"sku": "GPU-1", "quantity": 1.5}], "city_or_zone": "Москва"},
        {"items": [{"sku": "GPU-1", "quantity": True}], "city_or_zone": "Москва"},
        {
            "items": [{"sku": "GPU-1", "quantity": 1}, {"sku": "gpu-1", "quantity": 2}],
            "city_or_zone": "Москва",
        },
        {"items": [{"sku": "GPU-1", "quantity": 1}], "city_or_zone": "   "},
        {
            "items": [{"sku": "GPU-1", "quantity": 1}],
            "city_or_zone": "Москва",
            "delivery_method": "drone",
        },
    ):
        with pytest.raises(ValidationError):
            CalculateCheckoutInput(**kwargs)


def test_checkout_output_preserves_decimal_and_validates_delivery_days_range() -> None:
    quote = DeliveryOptionQuote(
        zone="moscow",
        method="courier",
        cost=Decimal("390.00"),
        is_free=False,
        free_from_amount=Decimal("15000.00"),
        amount_to_free_delivery=Decimal("2500.50"),
        days_min=1,
        days_max=2,
    )
    out = CalculateCheckoutOutput(
        ok=True,
        items_subtotal=Decimal("12499.50"),
        delivery=quote,
        delivery_cost=Decimal("390.00"),
        total=Decimal("12889.50"),
    )
    assert isinstance(out.total, Decimal)
    assert out.total == Decimal("12889.50")

    with pytest.raises(ValidationError, match="days_max"):
        DeliveryOptionQuote(
            zone="moscow",
            method="courier",
            cost=Decimal("390.00"),
            is_free=False,
            days_min=3,
            days_max=1,
        )
