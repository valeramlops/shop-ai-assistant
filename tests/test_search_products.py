"""Tests for services/catalog.py::search_products (filters, RRF/FTS tuning, edge cases)."""

import json
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from pathlib import Path

import asyncpg
import pytest
from pgvector.asyncpg import register_vector
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.config import Settings
from ai_support.db import create_ro_engine, create_ro_session_factory, get_ro_session
from ai_support.services import SearchProductsInput, compute_discount, search_products
from ai_support.services.catalog import _extract_query_tokens, _extract_spec_tokens
from tests.conftest import deterministic_embed

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
CATALOG_TEST_DB = "ai_support_catalog_test"


class _TrackingFakeEmbedder:
    """Offline deterministic EmbeddingProvider tracking query invocations."""

    def __init__(self, dim: int = 1024) -> None:
        self.expected_dim = dim
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return deterministic_embed(text, dim=self.expected_dim)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        return [deterministic_embed(item, dim=self.expected_dim) for item in texts]


def _product_embed_text(
    *,
    category_name: str,
    name: str,
    brand: str,
    attributes: dict[str, object],
    description: str,
) -> str:
    details = ", ".join(f"{k}: {v}" for k, v in sorted(attributes.items()))
    return f"{category_name}\n{name}\n{brand}\n{details}\n{description}"


@pytest.fixture
async def catalog_session(test_settings: Settings) -> AsyncIterator[AsyncSession]:
    """Isolated PostgreSQL catalog seeded across 7 categories, accessed strictly via agent_ro."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    maint = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database="postgres",
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await maint.execute(f'DROP DATABASE IF EXISTS "{CATALOG_TEST_DB}" WITH (FORCE)')
        await maint.execute(f'CREATE DATABASE "{CATALOG_TEST_DB}"')
    finally:
        await maint.close()

    admin_conn = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database=CATALOG_TEST_DB,
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await admin_conn.execute(schema_sql)
        await register_vector(admin_conn)

        categories = [
            ("gpus", "Видеокарты", "Дискретные видеокарты"),
            ("laptops", "Ноутбуки", "Ноутбуки и ультрабуки"),
            ("cpus", "Процессоры", "Настольные процессоры"),
            ("motherboards", "Материнские платы", "Материнские платы AM4 и AM5"),
            ("ram", "Оперативная память", "Комплекты DDR4 и DDR5"),
            ("psus", "Блоки питания", "Блоки питания ATX"),
            ("mice", "Мыши", "Игровые и офисные мыши"),
        ]
        cat_ids: dict[str, int] = {}
        cat_names: dict[str, str] = {}
        async with admin_conn.transaction():
            for slug, name, desc in categories:
                cid = await admin_conn.fetchval(
                    "INSERT INTO categories (slug, name, description) "
                    "VALUES ($1, $2, $3) RETURNING id",
                    slug,
                    name,
                    desc,
                )
                cat_ids[slug] = int(cid)
                cat_names[slug] = name

            seed_products = [
                (
                    "GPU-ASUS-4070S",
                    "Видеокарта игровая ASUS RTX 4070 Super 12G",
                    "gpus",
                    "ASUS",
                    Decimal("65000.00"),
                    Decimal("72000.00"),
                    4,
                    36,
                    {"chip": "RTX 4070 Super", "vram_gb": 12, "tdp_w": 220, "length_mm": 267},
                    "Игровая видеокарта RTX 4070 Super с тихим охлаждением для 2K игр.",
                ),
                (
                    "GPU-MSI-4060",
                    "Видеокарта MSI GeForce RTX 4060 Ventus 8G",
                    "gpus",
                    "MSI",
                    Decimal("35000.00"),
                    None,
                    10,
                    36,
                    {"chip": "RTX 4060", "vram_gb": 8, "tdp_w": 115, "length_mm": 199},
                    "Компактная видеокарта RTX 4060 для Full HD игр.",
                ),
                (
                    "GPU-GIG-4070-OUT",
                    "Видеокарта Gigabyte RTX 4070 Windforce 12G",
                    "gpus",
                    "Gigabyte",
                    Decimal("59000.00"),
                    Decimal("64000.00"),
                    0,
                    36,
                    {"chip": "RTX 4070", "vram_gb": 12, "tdp_w": 200, "length_mm": 261},
                    "Видеокарта RTX 4070 временно отсутствует на складе.",
                ),
                (
                    "GPU-SAP-RX7600",
                    "Видеокарта Sapphire Radeon RX 7600 Pulse 8G",
                    "gpus",
                    "Sapphire",
                    Decimal("29000.00"),
                    Decimal("33000.00"),
                    7,
                    36,
                    {"chip": "RX 7600", "vram_gb": 8, "tdp_w": 165, "length_mm": 240},
                    "Доступная игровая видеокарта AMD Radeon для Full HD.",
                ),
                (
                    "LAP-ASUS-ZEN14",
                    "Ноутбук ASUS Zenbook 14 OLED",
                    "laptops",
                    "ASUS",
                    Decimal("89000.00"),
                    None,
                    5,
                    12,
                    {
                        "cpu": "Intel Core Ultra 7",
                        "ram_gb": 16,
                        "storage_gb": 1000,
                        "gpu": "Intel Arc",
                        "screen_inches": 14.0,
                        "weight_kg": 1.2,
                    },
                    "Лёгкий ультрабук для работы, поездок и учёбы с OLED экраном.",
                ),
                (
                    "LAP-LNV-LOQ15",
                    "Ноутбук Lenovo LOQ 15 RTX 4060",
                    "laptops",
                    "Lenovo",
                    Decimal("105000.00"),
                    Decimal("115000.00"),
                    3,
                    12,
                    {
                        "cpu": "Intel Core i5-13450HX",
                        "ram_gb": 16,
                        "storage_gb": 512,
                        "gpu": "RTX 4060",
                        "screen_inches": 15.6,
                        "weight_kg": 2.38,
                    },
                    "Игровой ноутбук с видеокартой RTX 4060 и 144 Гц экраном.",
                ),
                (
                    "CPU-AMD-7800X3D",
                    "Процессор AMD Ryzen 7 7800X3D AM5",
                    "cpus",
                    "AMD",
                    Decimal("44000.00"),
                    None,
                    6,
                    36,
                    {
                        "socket": "AM5",
                        "cores": 8,
                        "threads": 16,
                        "base_ghz": 4.2,
                        "tdp_w": 120,
                    },
                    "Флагманский игровой процессор под сокет AM5 с поддержкой DDR5.",
                ),
                (
                    "CPU-AMD-5600",
                    "Процессор AMD Ryzen 5 5600 BOX",
                    "cpus",
                    "AMD",
                    Decimal("11990.00"),
                    Decimal("13490.00"),
                    12,
                    36,
                    {
                        "socket": "AM4",
                        "cores": 6,
                        "threads": 12,
                        "base_ghz": 3.5,
                        "tdp_w": 65,
                    },
                    "Популярный игровой процессор для бюджетных сборок под сокет AM4.",
                ),
                (
                    "MB-ASUS-B650-TUF",
                    "Материнская плата ASUS TUF Gaming B650-PLUS WIFI",
                    "motherboards",
                    "ASUS",
                    Decimal("22500.00"),
                    None,
                    7,
                    36,
                    {
                        "socket": "AM5",
                        "chipset": "B650",
                        "form_factor": "ATX",
                        "ram_type": "DDR5",
                    },
                    "Надёжная материнская плата под сокет AM5 с поддержкой DDR5 и PCIe 5.0.",
                ),
                (
                    "MB-MSI-B550-PRO",
                    "Материнская плата MSI B550M PRO-VDH",
                    "motherboards",
                    "MSI",
                    Decimal("11500.00"),
                    None,
                    9,
                    36,
                    {
                        "socket": "AM4",
                        "chipset": "B550",
                        "form_factor": "Micro-ATX",
                        "ram_type": "DDR4",
                    },
                    "Бюджетная материнская плата под сокет AM4 с поддержкой DDR4.",
                ),
                (
                    "RAM-COR-D5-32",
                    "Оперативная память Corsair Vengeance DDR5 32 ГБ",
                    "ram",
                    "Corsair",
                    Decimal("13490.00"),
                    None,
                    11,
                    60,
                    {"ram_type": "DDR5", "capacity_gb": 32, "speed_mhz": 6000, "kit": "2x16 ГБ"},
                    "Быстрый двухканальный комплект оперативной памяти DDR5 6000 МГц на 32 ГБ.",
                ),
                (
                    "RAM-KNG-D4-32",
                    "Оперативная память Kingston FURY Beast DDR4 32 ГБ",
                    "ram",
                    "Kingston",
                    Decimal("7990.00"),
                    None,
                    14,
                    60,
                    {"ram_type": "DDR4", "capacity_gb": 32, "speed_mhz": 3200, "kit": "2x16 ГБ"},
                    "Надёжный комплект оперативной памяти DDR4 3200 МГц на 32 ГБ.",
                ),
                (
                    "PSU-DPC-PK550D",
                    "Блок питания DeepCool PK550D 550W",
                    "psus",
                    "DeepCool",
                    Decimal("4990.00"),
                    None,
                    15,
                    60,
                    {"wattage": 550, "certification": "80+ Bronze", "modular": "non"},
                    "Недорогой блок питания 550 Вт для сборок уровня RTX 3050 и RTX 4060.",
                ),
                (
                    "MOU-LOGI-SILENT",
                    "Мышь беспроводная Logitech Signature M650 Silent",
                    "mice",
                    "Logitech",
                    Decimal("4500.00"),
                    None,
                    12,
                    24,
                    {
                        "connection": "Bluetooth/USB",
                        "dpi": 4000,
                        "weight_g": 101,
                        "noise_level": "silent",
                    },
                    "Тихая беспроводная мышь для офиса и дома без громких кликов.",
                ),
            ]

            await admin_conn.executemany(
                """
                INSERT INTO products (
                    sku, name, category_id, brand, price, old_price,
                    stock_qty, warranty_months, attributes, description, embedding
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10, $11)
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
                        deterministic_embed(
                            _product_embed_text(
                                category_name=cat_names[cat_slug],
                                name=name,
                                brand=brand,
                                attributes=attrs,
                                description=desc,
                            ),
                            dim=test_settings.embedding_dim,
                        ),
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
    finally:
        await admin_conn.close()

    engine = create_ro_engine(test_settings, database=CATALOG_TEST_DB, use_null_pool=True)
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
            await cleanup.execute(f'DROP DATABASE IF EXISTS "{CATALOG_TEST_DB}" WITH (FORCE)')
        finally:
            await cleanup.close()


# --- Pure helper tests (offline) ---


def test_compute_discount_decimal_precision() -> None:
    amount, percent = compute_discount(Decimal("65000.00"), Decimal("72000.00"))
    assert amount == Decimal("7000.00")
    assert percent == Decimal("9.72")
    assert compute_discount(Decimal("50000.00"), None) == (Decimal("0.00"), Decimal("0.00"))


def test_extract_spec_tokens_focuses_on_english_hardware_models() -> None:
    tokens = _extract_query_tokens("Игровая видеокарта RTX 5070 Ti DDR5 AM5 для 2K")
    assert _extract_spec_tokens(tokens) == ["rtx", "5070", "ti", "ddr5", "am5", "2k"]

    ru_tokens = _extract_query_tokens("тихая беспроводная мышь для офиса 12")
    assert _extract_spec_tokens(ru_tokens) == []


# --- Hybrid search & SQL filter integration tests (agent_ro) ---


async def test_search_products_exact_sku_skips_embedder_and_returns_item(
    catalog_session: AsyncSession,
) -> None:
    embedder = _TrackingFakeEmbedder()
    result = await search_products(
        catalog_session,
        SearchProductsInput(sku="gpu-asus-4070s"),
        embedder=embedder,
    )

    assert embedder.queries == []
    assert result.total_found == 1
    assert len(result.items) == 1
    item = result.items[0]
    assert item.sku == "GPU-ASUS-4070S"
    assert item.category_slug == "gpus"
    assert item.category_name == "Видеокарты"
    assert item.price == Decimal("65000.00")
    assert item.discount_amount == Decimal("7000.00")
    assert item.discount_percent == Decimal("9.72")
    assert item.key_attributes["vram_gb"] == 12
    assert item.rrf_score is None

    # Out-of-stock SKU respects in_stock_only flag strictly.
    oos_hidden = await search_products(
        catalog_session,
        SearchProductsInput(sku="GPU-GIG-4070-OUT", in_stock_only=True),
        embedder=embedder,
    )
    assert oos_hidden.items == []

    oos_visible = await search_products(
        catalog_session,
        SearchProductsInput(sku="GPU-GIG-4070-OUT", in_stock_only=False),
        embedder=embedder,
    )
    assert [it.sku for it in oos_visible.items] == ["GPU-GIG-4070-OUT"]
    assert oos_visible.items[0].in_stock is False


async def test_search_products_finds_by_sku_in_free_text_query(
    catalog_session: AsyncSession,
) -> None:
    embedder = _TrackingFakeEmbedder()
    result = await search_products(
        catalog_session,
        SearchProductsInput(query="GPU-ASUS-4070S", limit=3),
        embedder=embedder,
    )

    assert len(result.items) >= 1
    assert result.items[0].sku == "GPU-ASUS-4070S"
    assert result.items[0].rrf_score is not None


async def test_search_products_english_models_rtx_ddr5_am5_outrank_older_gens(
    catalog_session: AsyncSession,
) -> None:
    embedder = _TrackingFakeEmbedder()

    # AM5 gaming CPU must strictly outrank AM4 gaming CPU.
    cpu_res = await search_products(
        catalog_session,
        SearchProductsInput(query="игровой процессор AM5", limit=3),
        embedder=embedder,
    )
    assert cpu_res.items[0].sku == "CPU-AMD-7800X3D"

    # DDR5 32GB kit must strictly outrank DDR4 32GB kit.
    ram_res = await search_products(
        catalog_session,
        SearchProductsInput(query="оперативная память DDR5 32 ГБ", limit=3),
        embedder=embedder,
    )
    assert ram_res.items[0].sku == "RAM-COR-D5-32"

    # AM5 + DDR5 motherboard must strictly outrank AM4 + DDR4 motherboard.
    mb_res = await search_products(
        catalog_session,
        SearchProductsInput(query="материнская плата AM5 DDR5", limit=3),
        embedder=embedder,
    )
    assert mb_res.items[0].sku == "MB-ASUS-B650-TUF"

    # RTX 4070 Super with Russian category name resolves cleanly to 'gpus'.
    gpu_res = await search_products(
        catalog_session,
        SearchProductsInput(query="видеокарта RTX 4070 Super", category="Видеокарты", limit=3),
        embedder=embedder,
    )
    assert gpu_res.items[0].sku == "GPU-ASUS-4070S"
    assert gpu_res.applied_filters["category"] == "gpus"

    # Russian semantic description query finds the silent office mouse.
    mouse_res = await search_products(
        catalog_session,
        SearchProductsInput(query="тихая беспроводная мышь для офиса", limit=3),
        embedder=embedder,
    )
    assert mouse_res.items[0].sku == "MOU-LOGI-SILENT"


async def test_search_products_hard_filters_price_stock_discount_and_brand_across_categories(
    catalog_session: AsyncSession,
) -> None:
    embedder = _TrackingFakeEmbedder()

    # Price range + in_stock_only=True excludes GPU-GIG-4070-OUT (stock=0) and RX7600 (<30k).
    filtered = await search_products(
        catalog_session,
        SearchProductsInput(
            category="gpus",
            price_min=Decimal("30000"),
            price_max=Decimal("70000"),
            in_stock_only=True,
            limit=10,
        ),
        embedder=embedder,
    )
    assert embedder.queries == []
    assert {item.sku for item in filtered.items} == {"GPU-MSI-4060", "GPU-ASUS-4070S"}
    assert all(Decimal("30000") <= item.price <= Decimal("70000") for item in filtered.items)
    assert all(item.stock_qty > 0 for item in filtered.items)

    # in_stock_only=False includes the out-of-stock Gigabyte 4070.
    with_oos = await search_products(
        catalog_session,
        SearchProductsInput(
            category="gpus",
            price_min=Decimal("30000"),
            price_max=Decimal("70000"),
            in_stock_only=False,
            limit=10,
        ),
        embedder=embedder,
    )
    assert "GPU-GIG-4070-OUT" in {item.sku for item in with_oos.items}

    # has_discount=True returns only discounted in-stock GPUs.
    discounted = await search_products(
        catalog_session,
        SearchProductsInput(category="gpus", has_discount=True, in_stock_only=True, limit=10),
        embedder=embedder,
    )
    assert {item.sku for item in discounted.items} == {"GPU-SAP-RX7600", "GPU-ASUS-4070S"}
    assert all(item.old_price is not None and item.discount_amount > 0 for item in discounted.items)

    # Same brand ("ASUS") spans 3 categories (gpus, laptops, motherboards) and narrows cleanly.
    asus_all = await search_products(
        catalog_session,
        SearchProductsInput(brand="asus", limit=10),
        embedder=embedder,
    )
    assert {item.sku for item in asus_all.items} == {
        "GPU-ASUS-4070S",
        "LAP-ASUS-ZEN14",
        "MB-ASUS-B650-TUF",
    }
    assert {item.category_slug for item in asus_all.items} == {"gpus", "laptops", "motherboards"}

    asus_laptops = await search_products(
        catalog_session,
        SearchProductsInput(brand="ASUS", category="laptops", limit=10),
        embedder=embedder,
    )
    assert [item.sku for item in asus_laptops.items] == ["LAP-ASUS-ZEN14"]

    asus_mb = await search_products(
        catalog_session,
        SearchProductsInput(brand="ASUS", category="Материнские платы", limit=10),
        embedder=embedder,
    )
    assert [item.sku for item in asus_mb.items] == ["MB-ASUS-B650-TUF"]


async def test_search_products_sorting_price_asc_desc_excludes_description_noise(
    catalog_session: AsyncSession,
) -> None:
    embedder = _TrackingFakeEmbedder()

    asc = await search_products(
        catalog_session,
        SearchProductsInput(category="gpus", sort_by="price_asc", limit=2),
        embedder=embedder,
    )
    assert asc.total_found == 3
    assert [item.sku for item in asc.items] == ["GPU-SAP-RX7600", "GPU-MSI-4060"]

    desc = await search_products(
        catalog_session,
        SearchProductsInput(category="gpus", sort_by="price_desc", limit=3),
        embedder=embedder,
    )
    assert [item.sku for item in desc.items] == [
        "GPU-ASUS-4070S",
        "GPU-MSI-4060",
        "GPU-SAP-RX7600",
    ]

    # Query "RTX" + price_asc/price_desc must exclude PSU-DPC-PK550D (only mentions RTX in desc)
    # and unrelated mice, sorting actual RTX products strictly by price.
    rtx_cheap = await search_products(
        catalog_session,
        SearchProductsInput(query="RTX", sort_by="price_asc", limit=5),
        embedder=embedder,
    )
    assert "PSU-DPC-PK550D" not in {item.sku for item in rtx_cheap.items}
    assert "MOU-LOGI-SILENT" not in {item.sku for item in rtx_cheap.items}
    assert [item.sku for item in rtx_cheap.items] == [
        "GPU-MSI-4060",
        "GPU-ASUS-4070S",
        "LAP-LNV-LOQ15",
    ]

    rtx_expensive = await search_products(
        catalog_session,
        SearchProductsInput(query="RTX", sort_by="price_desc", limit=5),
        embedder=embedder,
    )
    assert [item.sku for item in rtx_expensive.items] == [
        "LAP-LNV-LOQ15",
        "GPU-ASUS-4070S",
        "GPU-MSI-4060",
    ]


async def test_search_products_empty_results_and_unknown_category_edge_cases(
    catalog_session: AsyncSession,
) -> None:
    embedder = _TrackingFakeEmbedder()

    unknown_cat = await search_products(
        catalog_session,
        SearchProductsInput(category="smartphones", query="iPhone"),
        embedder=embedder,
    )
    assert embedder.queries == []
    assert unknown_cat.items == []
    assert unknown_cat.total_found == 0
    assert unknown_cat.message is not None
    assert "gpus" in unknown_cat.message

    # Out-of-domain query must return empty instead of random hardware.
    out_of_domain = await search_products(
        catalog_session,
        SearchProductsInput(query="двухкамерный холодильник морозилка No Frost"),
        embedder=embedder,
    )
    assert out_of_domain.items == []
    assert out_of_domain.total_found == 0
    assert out_of_domain.message is not None

    # Punctuation-only query must not fail PostgreSQL tsquery parsing.
    punct = await search_products(
        catalog_session,
        SearchProductsInput(query="!!! ??? --- ;;;"),
        embedder=embedder,
    )
    assert punct.items == []
    assert punct.total_found == 0

    # Impossible price range, unknown brand, and unknown SKU return empty cleanly.
    for params in (
        SearchProductsInput(price_min=Decimal("999999")),
        SearchProductsInput(brand="NonExistentBrand"),
        SearchProductsInput(sku="NO-SUCH-SKU-999"),
    ):
        res = await search_products(catalog_session, params, embedder=embedder)
        assert res.items == []
        assert res.total_found == 0
        assert res.message is not None


@pytest.mark.parametrize(
    "payload",
    [
        "' OR '1'='1",
        "'; DROP TABLE products; --",
        "' UNION SELECT * FROM promo_codes --",
        "$$; DELETE FROM categories; $$",
    ],
)
async def test_search_products_defends_against_sql_injection_in_query_brand_sku_category(
    catalog_session: AsyncSession,
    payload: str,
) -> None:
    embedder = _TrackingFakeEmbedder()

    assert (
        await search_products(
            catalog_session, SearchProductsInput(brand=payload), embedder=embedder
        )
    ).items == []
    assert (
        await search_products(catalog_session, SearchProductsInput(sku=payload), embedder=embedder)
    ).items == []
    assert (
        await search_products(
            catalog_session, SearchProductsInput(category=payload), embedder=embedder
        )
    ).items == []
    query_res = await search_products(
        catalog_session,
        SearchProductsInput(query=payload),
        embedder=embedder,
    )
    assert isinstance(query_res.items, list)

    # Confirm the catalog table was untouched by any payload.
    intact = await search_products(
        catalog_session,
        SearchProductsInput(in_stock_only=False, limit=20),
        embedder=embedder,
    )
    assert intact.total_found == 14


async def test_search_products_rejects_invalid_rrf_parameters(
    catalog_session: AsyncSession,
) -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        await search_products(catalog_session, SearchProductsInput(), rrf_k=0)
    with pytest.raises(ValueError, match="RRF weights"):
        await search_products(catalog_session, SearchProductsInput(), vector_weight=-0.5)
    with pytest.raises(ValueError, match="RRF weight"):
        await search_products(
            catalog_session,
            SearchProductsInput(),
            vector_weight=0.0,
            fts_weight=0.0,
        )
