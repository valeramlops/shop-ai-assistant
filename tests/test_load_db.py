import hashlib
import json
import math
import re
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest
from pgvector.asyncpg import register_vector

from ai_support.config import Settings
from scripts.load_db import (
    HybridSearchHit,
    build_policy_embedding_text,
    build_product_embedding_text,
    embed_in_batches,
    fuse_rrf_hits,
    load_bundle_in_transaction,
    load_dataset_to_db,
    smoke_hybrid_search,
)
from scripts.validate_data import (
    CATEGORY_ATTRIBUTE_SCHEMAS,
    EXPECTED_POLICY_TOPICS,
    DatasetBundle,
    PolicyChunkSchema,
    ProductSchema,
    validate_dataset,
)
from tests.test_validate_data import SAMPLE_ATTRIBUTES

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
TEST_DB_NAME = "ai_support_load_test"
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


class DeterministicFakeEmbedder:
    """Fast token-hashing unit-norm embedder for offline and DB tests without loading ML weights."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.seen_batch_sizes: list[int] = []

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest, "big") % self.dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(val * val for val in vec))
        return [val / norm for val in vec]

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        self.seen_batch_sizes.append(len(texts))
        return [self._encode_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


def _write_mini_dataset(root: Path, *, include_extra_gpu: bool = True) -> Path:
    catalog_dir = root / "catalog"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    policies_dir = root / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"slug": slug, "name": f"Категория {slug}", "description": f"Описание {slug}"}
        for slug in CATEGORY_ATTRIBUTE_SCHEMAS
    ]
    for cat in categories:
        if cat["slug"] == "gpus":
            cat["name"] = "Видеокарты"
        elif cat["slug"] == "laptops":
            cat["name"] = "Ноутбуки"
        elif cat["slug"] == "mice":
            cat["name"] = "Мыши"

    (root / "categories.json").write_text(
        json.dumps(categories, ensure_ascii=False), encoding="utf-8"
    )

    products = [
        {
            "sku": "GPU-ASUS-4070S",
            "name": "Видеокарта игровая ASUS RTX 4070 Super 12G",
            "category_slug": "gpus",
            "brand": "ASUS",
            "price": "65000.00",
            "old_price": "72000.00",
            "stock_qty": 4,
            "warranty_months": 36,
            "attributes": dict(SAMPLE_ATTRIBUTES["gpus"]),
            "description": "Игровая видеокарта RTX 4070 Super с тихим охлаждением.",
        },
        {
            "sku": "GPU-MSI-4090",
            "name": "Видеокарта MSI RTX 4090 Suprim X",
            "category_slug": "gpus",
            "brand": "MSI",
            "price": "195000.00",
            "old_price": None,
            "stock_qty": 2,
            "warranty_months": 36,
            "attributes": {
                "chip": "RTX 4090",
                "vram_gb": 24,
                "tdp_w": 450,
                "length_mm": 336,
            },
            "description": "Флагманская игровая видеокарта для 4K и локального ИИ.",
        },
        {
            "sku": "GPU-OUT-4070",
            "name": "Видеокарта Gigabyte RTX 4070 Windforce",
            "category_slug": "gpus",
            "brand": "Gigabyte",
            "price": "59000.00",
            "old_price": None,
            "stock_qty": 0,
            "warranty_months": 36,
            "attributes": dict(SAMPLE_ATTRIBUTES["gpus"]),
            "description": "Видеокарта RTX 4070 временно отсутствует на складе.",
        },
        {
            "sku": "LAP-ASUS-ZEN",
            "name": "Ноутбук ASUS Zenbook 14 OLED",
            "category_slug": "laptops",
            "brand": "ASUS",
            "price": "89000.00",
            "old_price": None,
            "stock_qty": 5,
            "warranty_months": 12,
            "attributes": dict(SAMPLE_ATTRIBUTES["laptops"]),
            "description": "Лёгкий ультрабук для работы и учёбы.",
        },
        {
            "sku": "MOU-LOGI-SILENT",
            "name": "Мышь беспроводная Logitech Silent Pro",
            "category_slug": "mice",
            "brand": "Logitech",
            "price": "4500.00",
            "old_price": None,
            "stock_qty": 12,
            "warranty_months": 24,
            "attributes": dict(SAMPLE_ATTRIBUTES["mice"]),
            "description": "Тихая беспроводная мышь для офиса и дома.",
        },
    ]
    if include_extra_gpu:
        products.append(
            {
                "sku": "GPU-SAP-7600",
                "name": "Видеокарта Sapphire Radeon RX 7600 Pulse",
                "category_slug": "gpus",
                "brand": "Sapphire",
                "price": "29000.00",
                "old_price": "33000.00",
                "stock_qty": 7,
                "warranty_months": 36,
                "attributes": {
                    "chip": "RX 7600",
                    "vram_gb": 8,
                    "tdp_w": 165,
                    "length_mm": 240,
                },
                "description": "Доступная видеокарта для игр в Full HD.",
            }
        )

    (catalog_dir / "mini_catalog.json").write_text(
        json.dumps(products, ensure_ascii=False), encoding="utf-8"
    )

    for topic in sorted(EXPECTED_POLICY_TOPICS):
        (policies_dir / f"{topic}.md").write_text(
            f"# Правила: {topic}\n\n"
            f"## Основные условия ({topic})\n"
            f"Подробные правила магазина по теме {topic}.\n\n"
            f"## Особые случаи ({topic})\n"
            f"Дополнительные условия по теме {topic}.\n",
            encoding="utf-8",
        )

    (root / "delivery_rates.json").write_text(
        json.dumps(
            [
                {
                    "zone": "moscow",
                    "method": "courier",
                    "cost": "390.00",
                    "free_from_amount": "15000.00",
                    "days_min": 1,
                    "days_max": 2,
                },
                {
                    "zone": "moscow",
                    "method": "pickup",
                    "cost": "0.00",
                    "free_from_amount": None,
                    "days_min": 0,
                    "days_max": 1,
                },
            ]
        ),
        encoding="utf-8",
    )
    (root / "promo_codes.json").write_text(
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
    (root / "store_settings.json").write_text(
        json.dumps(
            [
                {"key": "return_days", "value": "14", "description": "Срок возврата"},
                {"key": "currency", "value": "RUB", "description": "Валюта"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return root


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
async def temp_load_db() -> AsyncIterator[Settings]:
    settings = Settings()
    maint = await _connect(
        settings,
        database="postgres",
        user=settings.postgres_user,
        password=settings.postgres_password,
    )
    try:
        await maint.execute(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)')
        await maint.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    finally:
        await maint.close()

    try:
        yield settings
    finally:
        cleanup = await _connect(
            settings,
            database="postgres",
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
        try:
            await cleanup.execute(f'DROP DATABASE IF EXISTS "{TEST_DB_NAME}" WITH (FORCE)')
        finally:
            await cleanup.close()


# --- Unit tests (offline, no DB or ML model needed) ---


def test_build_product_embedding_text_includes_category_brand_attributes_and_description() -> None:
    product = ProductSchema.model_validate(
        {
            "sku": "GPU-ASUS-4070S",
            "name": "Видеокарта ASUS RTX 4070 Super",
            "category_slug": "gpus",
            "brand": "ASUS",
            "price": "65000.00",
            "old_price": "72000.00",
            "stock_qty": 4,
            "warranty_months": 36,
            "attributes": dict(SAMPLE_ATTRIBUTES["gpus"]),
            "description": "Тихое охлаждение с тремя вентиляторами.",
        }
    )

    text = build_product_embedding_text(product, "Видеокарты")

    assert "Видеокарты" in text
    assert "Видеокарта ASUS RTX 4070 Super" in text
    assert "ASUS" in text
    assert "RTX 4070 Super" in text
    assert "12" in text
    assert "Тихое охлаждение с тремя вентиляторами." in text


def test_build_policy_embedding_text_combines_topic_title_and_content() -> None:
    chunk = PolicyChunkSchema(
        topic="returns",
        section_title="Стандартный возврат",
        content="Срок возврата — 14 календарных дней.",
    )
    text = build_policy_embedding_text(chunk)
    assert "returns" in text
    assert "Стандартный возврат" in text
    assert "14 календарных дней" in text


def test_embed_in_batches_splits_batches_and_validates_shape() -> None:
    embedder = DeterministicFakeEmbedder(dim=4)
    vectors = embed_in_batches(
        ["one", "two", "three", "four", "five"],
        embedder,
        batch_size=2,
        expected_dim=4,
    )
    assert embedder.seen_batch_sizes == [2, 2, 1]
    assert len(vectors) == 5
    assert all(len(vec) == 4 for vec in vectors)

    idle_embedder = DeterministicFakeEmbedder(dim=4)
    assert embed_in_batches([], idle_embedder, batch_size=2, expected_dim=4) == []
    assert idle_embedder.seen_batch_sizes == []

    with pytest.raises(ValueError):
        embed_in_batches(["one"], embedder, batch_size=0, expected_dim=4)

    wrong_dim_embedder = DeterministicFakeEmbedder(dim=3)
    with pytest.raises(ValueError):
        embed_in_batches(["one", "two"], wrong_dim_embedder, batch_size=2, expected_dim=4)

    class TruncatingEmbedder:
        def embed_documents(
            self, texts: Sequence[str], *, batch_size: int = 32
        ) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0]]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    with pytest.raises(ValueError):
        embed_in_batches(["one", "two"], TruncatingEmbedder(), batch_size=2, expected_dim=4)


def test_fuse_rrf_hits_combines_vector_and_fts_ranks_and_ignores_zero_fts() -> None:
    candidates = [
        HybridSearchHit(
            sku="GPU-VEC-ONLY",
            name="GPU A",
            brand="ASUS",
            category_slug="gpus",
            price=Decimal("50000.00"),
            stock_qty=3,
            vector_distance=0.05,
            fts_rank=0.0,
        ),
        HybridSearchHit(
            sku="GPU-BOTH",
            name="GPU B",
            brand="MSI",
            category_slug="gpus",
            price=Decimal("60000.00"),
            stock_qty=2,
            vector_distance=0.10,
            fts_rank=0.90,
        ),
        HybridSearchHit(
            sku="GPU-FTS-WEAK",
            name="GPU C",
            brand="Gigabyte",
            category_slug="gpus",
            price=Decimal("40000.00"),
            stock_qty=5,
            vector_distance=0.40,
            fts_rank=0.20,
        ),
    ]

    top_two = fuse_rrf_hits(candidates, limit=2, rrf_k=60)
    assert [hit.sku for hit in top_two] == ["GPU-BOTH", "GPU-FTS-WEAK"]
    assert top_two[0].rrf_score == pytest.approx((1.0 / 62) + (1.0 / 61))
    assert top_two[1].rrf_score == pytest.approx((1.0 / 63) + (1.0 / 62))

    all_three = fuse_rrf_hits(candidates, limit=5, rrf_k=60)
    vec_only = next(hit for hit in all_three if hit.sku == "GPU-VEC-ONLY")
    assert vec_only.rrf_score == pytest.approx(1.0 / 61)

    assert fuse_rrf_hits([], limit=5) == []
    assert fuse_rrf_hits(candidates, limit=0) == []


# --- PostgreSQL integration tests (temporary isolated DB) ---


async def test_load_dataset_to_db_populates_all_six_tables_and_is_idempotent(
    temp_load_db: Settings,
    tmp_path: Path,
) -> None:
    settings = temp_load_db
    data_dir = _write_mini_dataset(tmp_path / "data", include_extra_gpu=True)
    embedder = DeterministicFakeEmbedder(dim=settings.embedding_dim)

    first_counts = await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=3,
        check_ratios=False,
        database=TEST_DB_NAME,
    )
    second_counts = await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=3,
        check_ratios=False,
        database=TEST_DB_NAME,
    )

    expected = {
        "categories": 12,
        "products": 6,
        "policy_chunks": 10,
        "delivery_rates": 2,
        "promo_codes": 1,
        "store_settings": 2,
    }
    assert first_counts == expected
    assert second_counts == expected

    ro_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.agent_ro_user,
        password=settings.agent_ro_password,
    )
    await register_vector(ro_conn)
    try:
        for table, expected_count in expected.items():
            actual_count = await ro_conn.fetchval(f'SELECT count(*) FROM "{table}"')
            assert actual_count == expected_count

        missing_product_signals = await ro_conn.fetchval(
            "SELECT count(*) FROM products WHERE embedding IS NULL OR search_tsv IS NULL"
        )
        assert missing_product_signals == 0

        missing_policy_signals = await ro_conn.fetchval(
            "SELECT count(*) FROM policy_chunks WHERE embedding IS NULL OR search_tsv IS NULL"
        )
        assert missing_policy_signals == 0

        missing_category_descriptions = await ro_conn.fetchval(
            "SELECT count(*) FROM categories WHERE btrim(description) = ''"
        )
        assert missing_category_descriptions == 0

        min_category_id = await ro_conn.fetchval("SELECT min(id) FROM categories")
        max_category_id = await ro_conn.fetchval("SELECT max(id) FROM categories")
        assert (min_category_id, max_category_id) == (1, 12)
    finally:
        await ro_conn.close()

    # Remove 1 product and reload: stale rows must not linger after a second run.
    _write_mini_dataset(data_dir, include_extra_gpu=False)
    third_counts = await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=3,
        check_ratios=False,
        database=TEST_DB_NAME,
    )
    assert third_counts["products"] == 5


async def test_load_bundle_in_transaction_rolls_back_on_failure(
    temp_load_db: Settings,
    tmp_path: Path,
) -> None:
    settings = temp_load_db
    data_dir = _write_mini_dataset(tmp_path / "data", include_extra_gpu=True)
    embedder = DeterministicFakeEmbedder(dim=settings.embedding_dim)

    await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=4,
        check_ratios=False,
        database=TEST_DB_NAME,
    )

    valid_bundle = validate_dataset(data_dir, check_ratios=False).bundle
    # Keep only 1 category ("laptops") while trying to insert a GPU product -> KeyError mid-tx.
    broken_bundle = DatasetBundle(
        categories=[cat for cat in valid_bundle.categories if cat.slug == "laptops"],
        products=[prod for prod in valid_bundle.products if prod.sku == "GPU-ASUS-4070S"],
        policy_chunks=[],
        delivery_rates=[],
        promo_codes=[],
        store_settings=[],
    )

    admin_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )
    await register_vector(admin_conn)
    try:
        with pytest.raises(KeyError):
            await load_bundle_in_transaction(
                admin_conn,
                broken_bundle,
                product_embeddings=[embedder.embed_query("gpu")],
                policy_embeddings=[],
            )

        assert await admin_conn.fetchval("SELECT count(*) FROM categories") == 12
        assert await admin_conn.fetchval("SELECT count(*) FROM products") == 6
    finally:
        await admin_conn.close()


async def test_smoke_hybrid_search_runs_under_agent_ro_with_sql_filters(
    temp_load_db: Settings,
    tmp_path: Path,
) -> None:
    settings = temp_load_db
    data_dir = _write_mini_dataset(tmp_path / "data", include_extra_gpu=True)
    embedder = DeterministicFakeEmbedder(dim=settings.embedding_dim)

    await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=4,
        check_ratios=False,
        database=TEST_DB_NAME,
    )

    query = "игровая видеокарта RTX 4070 Super"
    query_vec = embedder.embed_query(query)

    ro_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.agent_ro_user,
        password=settings.agent_ro_password,
    )
    await register_vector(ro_conn)
    try:
        hits = await smoke_hybrid_search(
            ro_conn,
            query=query,
            query_embedding=query_vec,
            category_slug="gpus",
            max_price=Decimal("70000.00"),
            in_stock_only=True,
            limit=5,
        )
        assert len(hits) == 2
        assert hits[0].sku == "GPU-ASUS-4070S"
        assert hits[0].fts_rank > 0
        assert hits[0].rrf_score > hits[1].rrf_score
        assert all(hit.category_slug == "gpus" for hit in hits)
        assert all(hit.price <= Decimal("70000.00") for hit in hits)
        assert all(hit.stock_qty > 0 for hit in hits)

        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await ro_conn.execute("DELETE FROM products")
    finally:
        await ro_conn.close()


def test_build_product_embedding_text_is_deterministic_across_attribute_order() -> None:
    base = {
        "sku": "GPU-ORDER-1",
        "name": "Видеокарта Test RTX 4070",
        "category_slug": "gpus",
        "brand": "ASUS",
        "price": "65000.00",
        "old_price": None,
        "stock_qty": 3,
        "warranty_months": 36,
        "description": "Описание видеокарты.",
    }
    product_a = ProductSchema.model_validate(
        {
            **base,
            "attributes": {
                "chip": "RTX 4070",
                "vram_gb": 12,
                "tdp_w": 200,
                "length_mm": 260,
            },
        }
    )
    product_b = ProductSchema.model_validate(
        {
            **base,
            "attributes": {
                "length_mm": 260,
                "tdp_w": 200,
                "vram_gb": 12,
                "chip": "RTX 4070",
            },
        }
    )

    text_a = build_product_embedding_text(product_a, "  Видеокарты  ")
    text_b = build_product_embedding_text(product_b, "Видеокарты")

    assert text_a == text_b
    assert text_a.startswith("Видеокарты\n")
    assert "chip: RTX 4070, length_mm: 260, tdp_w: 200, vram_gb: 12" in text_a


def test_embed_in_batches_rejects_invalid_dim_and_non_finite_values() -> None:
    embedder = DeterministicFakeEmbedder(dim=4)
    with pytest.raises(ValueError, match="expected_dim"):
        embed_in_batches(["one"], embedder, batch_size=2, expected_dim=0)

    class NonFiniteEmbedder:
        def __init__(self, bad_value: float) -> None:
            self.bad_value = bad_value

        def embed_documents(
            self, texts: Sequence[str], *, batch_size: int = 32
        ) -> list[list[float]]:
            return [[1.0, self.bad_value, 0.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="non-finite"):
        embed_in_batches(["one"], NonFiniteEmbedder(float("nan")), batch_size=2, expected_dim=4)
    with pytest.raises(ValueError, match="non-finite"):
        embed_in_batches(["one"], NonFiniteEmbedder(float("inf")), batch_size=2, expected_dim=4)


def test_fuse_rrf_hits_validates_k_and_breaks_ties_deterministically() -> None:
    candidates = [
        HybridSearchHit(
            sku="GPU-TIE-B",
            name="GPU B",
            brand="MSI",
            category_slug="gpus",
            price=Decimal("55000.00"),
            stock_qty=2,
            vector_distance=0.20,
            fts_rank=0.90,
        ),
        HybridSearchHit(
            sku="GPU-TIE-A",
            name="GPU A",
            brand="ASUS",
            category_slug="gpus",
            price=Decimal("55000.00"),
            stock_qty=2,
            vector_distance=0.10,
            fts_rank=0.50,
        ),
    ]

    # GPU-TIE-A: vec_rank=1, fts_rank=2 -> 1/61 + 1/62
    # GPU-TIE-B: vec_rank=2, fts_rank=1 -> 1/62 + 1/61 (identical RRF score; smaller distance wins)
    ranked = fuse_rrf_hits(candidates, limit=2, rrf_k=60)
    assert ranked[0].rrf_score == pytest.approx(ranked[1].rrf_score)
    assert [hit.sku for hit in ranked] == ["GPU-TIE-A", "GPU-TIE-B"]

    with pytest.raises(ValueError, match="rrf_k"):
        fuse_rrf_hits(candidates, limit=2, rrf_k=0)


async def test_load_dataset_to_db_fails_fast_on_invalid_dataset_without_embedding(
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "broken_data"
    empty_dir.mkdir()
    embedder = DeterministicFakeEmbedder(dim=1024)

    with pytest.raises(ValueError, match="Dataset validation failed"):
        await load_dataset_to_db(
            Settings(),
            embedder=embedder,
            data_dir=empty_dir,
            schema_path=SCHEMA_PATH,
            batch_size=4,
            check_ratios=False,
        )

    assert embedder.seen_batch_sizes == []


async def test_load_bundle_in_transaction_validates_embedding_counts_before_write(
    temp_load_db: Settings,
    tmp_path: Path,
) -> None:
    settings = temp_load_db
    data_dir = _write_mini_dataset(tmp_path / "data", include_extra_gpu=True)
    embedder = DeterministicFakeEmbedder(dim=settings.embedding_dim)
    await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=4,
        check_ratios=False,
        database=TEST_DB_NAME,
    )

    bundle = validate_dataset(data_dir, check_ratios=False).bundle
    admin_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )
    await register_vector(admin_conn)
    try:
        with pytest.raises(ValueError, match="Product embeddings count"):
            await load_bundle_in_transaction(
                admin_conn,
                bundle,
                product_embeddings=[],
                policy_embeddings=[embedder.embed_query("p") for _ in bundle.policy_chunks],
            )
        with pytest.raises(ValueError, match="Policy embeddings count"):
            await load_bundle_in_transaction(
                admin_conn,
                bundle,
                product_embeddings=[embedder.embed_query("p") for _ in bundle.products],
                policy_embeddings=[],
            )
        assert await admin_conn.fetchval("SELECT count(*) FROM products") == 6
    finally:
        await admin_conn.close()


async def test_smoke_hybrid_search_toggles_in_stock_and_validates_params(
    temp_load_db: Settings,
    tmp_path: Path,
) -> None:
    settings = temp_load_db
    data_dir = _write_mini_dataset(tmp_path / "data", include_extra_gpu=True)
    embedder = DeterministicFakeEmbedder(dim=settings.embedding_dim)
    await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=data_dir,
        schema_path=SCHEMA_PATH,
        batch_size=4,
        check_ratios=False,
        database=TEST_DB_NAME,
    )

    query = "Видеокарта RTX 4070"
    query_vec = embedder.embed_query(query)
    ro_conn = await _connect(
        settings,
        database=TEST_DB_NAME,
        user=settings.agent_ro_user,
        password=settings.agent_ro_password,
    )
    await register_vector(ro_conn)
    try:
        in_stock_hits = await smoke_hybrid_search(
            ro_conn,
            query=query,
            query_embedding=query_vec,
            category_slug="gpus",
            max_price=Decimal("70000.00"),
            in_stock_only=True,
            limit=5,
        )
        assert "GPU-OUT-4070" not in {hit.sku for hit in in_stock_hits}

        all_hits = await smoke_hybrid_search(
            ro_conn,
            query=query,
            query_embedding=query_vec,
            category_slug="gpus",
            max_price=Decimal("70000.00"),
            in_stock_only=False,
            limit=5,
        )
        assert "GPU-OUT-4070" in {hit.sku for hit in all_hits}

        assert (
            await smoke_hybrid_search(
                ro_conn,
                query=query,
                query_embedding=query_vec,
                limit=0,
            )
            == []
        )
        with pytest.raises(ValueError, match="rrf_k"):
            await smoke_hybrid_search(
                ro_conn,
                query=query,
                query_embedding=query_vec,
                rrf_k=0,
            )
    finally:
        await ro_conn.close()
