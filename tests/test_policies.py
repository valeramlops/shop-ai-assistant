"""Tests for services/policies.py::search_store_policies across all 5 topics and negative cases."""

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import asyncpg
import pytest
from pgvector.asyncpg import register_vector
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.config import Settings
from ai_support.db import (
    PolicyChunk,
    create_ro_engine,
    create_ro_session_factory,
    get_ro_session,
)
from ai_support.services import (
    TOPIC_SETTING_KEYS,
    SearchPoliciesInput,
    search_store_policies,
)
from ai_support.services.policies import (
    _extract_policy_spec_tokens,
    _extract_tokens,
    _PolicyCandidate,
    _rank_policy_candidates,
)
from scripts.load_db import build_policy_embedding_text
from scripts.validate_data import EXPECTED_POLICY_TOPICS, parse_policy_markdown
from tests.conftest import deterministic_embed

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "sql" / "schema.sql"
POLICIES_DIR = REPO_ROOT / "data" / "policies"
STORE_SETTINGS_PATH = REPO_ROOT / "data" / "store_settings.json"
POLICIES_TEST_DB = "ai_support_policies_test"


class _FakePolicyEmbedder:
    """Fast offline deterministic embedder for policy RAG integration tests."""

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


@pytest.fixture
async def policies_session(test_settings: Settings) -> AsyncIterator[AsyncSession]:
    """Isolated PostgreSQL DB seeded with all real data/policies/*.md and store_settings.json."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    maint = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database="postgres",
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await maint.execute(f'DROP DATABASE IF EXISTS "{POLICIES_TEST_DB}" WITH (FORCE)')
        await maint.execute(f'CREATE DATABASE "{POLICIES_TEST_DB}"')
    finally:
        await maint.close()

    admin_conn = await asyncpg.connect(
        host=test_settings.postgres_host,
        port=test_settings.postgres_port,
        database=POLICIES_TEST_DB,
        user=test_settings.postgres_user,
        password=test_settings.postgres_password,
    )
    try:
        await admin_conn.execute(schema_sql)
        await register_vector(admin_conn)

        chunks = []
        for topic in sorted(EXPECTED_POLICY_TOPICS):
            md_text = (POLICIES_DIR / f"{topic}.md").read_text(encoding="utf-8")
            chunks.extend(parse_policy_markdown(topic, md_text))

        settings_items = json.loads(STORE_SETTINGS_PATH.read_text(encoding="utf-8"))

        async with admin_conn.transaction():
            await admin_conn.executemany(
                """
                INSERT INTO policy_chunks (topic, section_title, content, embedding)
                VALUES ($1, $2, $3, $4)
                """,
                [
                    (
                        chunk.topic,
                        chunk.section_title,
                        chunk.content,
                        deterministic_embed(
                            build_policy_embedding_text(chunk),
                            dim=test_settings.embedding_dim,
                        ),
                    )
                    for chunk in chunks
                ],
            )
            await admin_conn.executemany(
                """
                INSERT INTO store_settings (key, value, description)
                VALUES ($1, $2, $3)
                """,
                [(item["key"], item["value"], item["description"]) for item in settings_items],
            )
    finally:
        await admin_conn.close()

    engine = create_ro_engine(test_settings, database=POLICIES_TEST_DB, use_null_pool=True)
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
            await cleanup.execute(f'DROP DATABASE IF EXISTS "{POLICIES_TEST_DB}" WITH (FORCE)')
        finally:
            await cleanup.close()


# --- Offline unit tests ---


def test_topic_setting_keys_cover_all_five_policy_topics() -> None:
    assert set(TOPIC_SETTING_KEYS.keys()) == EXPECTED_POLICY_TOPICS
    for keys in TOPIC_SETTING_KEYS.values():
        assert len(keys) >= 1


def test_extract_policy_spec_tokens_keeps_promo_codes_and_numbers() -> None:
    tokens = _extract_tokens("Промокод WELCOME10 и рассрочка 0-0-6 по 54-ФЗ")
    assert _extract_policy_spec_tokens(tokens) == ["welcome10", "54"]


def test_rank_policy_candidates_filters_noise_and_fuses_rrf_deterministically() -> None:
    strong = PolicyChunk(id=1, topic="returns", section_title="Возврат", content="14 дней")
    semantic = PolicyChunk(id=2, topic="returns", section_title="Обмен", content="15 дней")
    noise = PolicyChunk(id=3, topic="payment", section_title="Оплата", content="СБП")

    candidates = [
        _PolicyCandidate(
            chunk=strong,
            vector_distance=0.35,
            strict_fts_rank=0.8,
            broad_fts_rank=1.2,
            fts_rank=2.8,
        ),
        _PolicyCandidate(
            chunk=semantic,
            vector_distance=0.30,
            strict_fts_rank=0.0,
            broad_fts_rank=0.4,
            fts_rank=0.4,
        ),
        _PolicyCandidate(
            chunk=noise,
            vector_distance=0.72,
            strict_fts_rank=0.0,
            broad_fts_rank=0.4,
            fts_rank=0.4,
        ),
    ]

    ranked = _rank_policy_candidates(
        candidates,
        rrf_k=60,
        vector_weight=1.0,
        fts_weight=1.2,
        max_vector_distance=0.54,
        min_broad_fts_rank=0.75,
    )
    assert [cand.chunk.id for cand, _ in ranked] == [1, 2]
    assert ranked[0][1] > ranked[1][1]

    # Pure noise above distance cutoff and below broad FTS cutoff yields empty list.
    assert (
        _rank_policy_candidates(
            [candidates[2]],
            rrf_k=60,
            vector_weight=1.0,
            fts_weight=1.2,
            max_vector_distance=0.54,
            min_broad_fts_rank=0.75,
        )
        == []
    )


# --- Integration tests across all 5 policy topics (agent_ro) ---


@pytest.mark.parametrize(
    ("query", "expected_topic", "expected_section_substring", "expected_constants"),
    [
        (
            "Сколько стоит курьерская доставка по Москве и от какой суммы бесплатно?",
            "delivery",
            "Москва и Московская область",
            {"pickup_hold_days": "5"},
        ),
        (
            "В течение скольких дней можно вернуть исправный товар надлежащего качества?",
            "returns",
            "Возврат товара надлежащего качества",
            {"return_days": "14", "defective_return_days": "15", "refund_processing_days": "10"},
        ),
        (
            "Сколько максимум дней длится гарантийный ремонт в сервисном центре?",
            "warranty",
            "Сроки и условия гарантийного ремонта",
            {"warranty_repair_max_days": "45"},
        ),
        (
            "Какие промокоды действуют WELCOME10 и можно ли суммировать промокоды?",
            "promotions",
            "Действующие промокоды",
            {"max_promo_codes_per_order": "1", "promo_applies_to_discounted_items": "true"},
        ),
        (
            "Условия беспроцентной рассрочки 0-0-6 и минимальная сумма заказа",
            "payment",
            "Беспроцентная рассрочка 0-0-6",
            {"currency": "RUB", "min_installment_amount": "10000.00"},
        ),
    ],
)
async def test_search_store_policies_finds_target_section_in_top3_for_all_five_topics(
    policies_session: AsyncSession,
    query: str,
    expected_topic: str,
    expected_section_substring: str,
    expected_constants: dict[str, str],
) -> None:
    embedder = _FakePolicyEmbedder()
    result = await search_store_policies(
        policies_session,
        SearchPoliciesInput(query=query, top_k=3),
        embedder=embedder,
    )

    assert result.message is None
    assert 1 <= len(result.matches) <= 3
    assert any(
        match.topic == expected_topic and expected_section_substring in match.section_title
        for match in result.matches
    )
    scores = [match.score for match in result.matches]
    assert scores == sorted(scores, reverse=True)
    for key, value in expected_constants.items():
        assert result.store_constants.get(key) == value


async def test_search_store_policies_topic_filter_restricts_results_strictly(
    policies_session: AsyncSession,
) -> None:
    embedder = _FakePolicyEmbedder()

    warranty_res = await search_store_policies(
        policies_session,
        SearchPoliciesInput(query="возврат стоимости при ремонте", topic="warranty", top_k=3),
        embedder=embedder,
    )
    assert len(warranty_res.matches) >= 1
    assert all(match.topic == "warranty" for match in warranty_res.matches)
    assert warranty_res.store_constants["warranty_repair_max_days"] == "45"
    assert "min_installment_amount" not in warranty_res.store_constants

    returns_res = await search_store_policies(
        policies_session,
        SearchPoliciesInput(query="сроки возврата денежных средств", topic="returns", top_k=2),
        embedder=embedder,
    )
    assert 1 <= len(returns_res.matches) <= 2
    assert all(match.topic == "returns" for match in returns_res.matches)
    assert returns_res.store_constants["refund_processing_days"] == "10"


@pytest.mark.parametrize(
    "fabricated_query",
    [
        "программа лояльности Трейд-ин кэшбэк милями Аэрофлота",
        "промокод CRYPTO99 на бесплатный iPhone в подарок",
        "подписка Netflix за оплату криптовалютой USDT",
        "!!! ??? ---",
    ],
)
async def test_search_store_policies_rejects_fabricated_promotions_and_noise(
    policies_session: AsyncSession,
    fabricated_query: str,
) -> None:
    embedder = _FakePolicyEmbedder()
    result = await search_store_policies(
        policies_session,
        SearchPoliciesInput(query=fabricated_query, top_k=3),
        embedder=embedder,
    )

    assert result.matches == []
    assert result.store_constants == {}
    assert result.message is not None


async def test_search_store_policies_handles_sqli_and_invalid_parameters(
    policies_session: AsyncSession,
) -> None:
    embedder = _FakePolicyEmbedder()
    sqli = await search_store_policies(
        policies_session,
        SearchPoliciesInput(query="'; DROP TABLE policy_chunks; --", top_k=3),
        embedder=embedder,
    )
    assert sqli.matches == []

    # Verify policy_chunks table is still intact and readable.
    check = await search_store_policies(
        policies_session,
        SearchPoliciesInput(query="гарантия на блоки питания", topic="warranty", top_k=1),
        embedder=embedder,
    )
    assert len(check.matches) == 1

    with pytest.raises(ValueError, match="rrf_k"):
        await search_store_policies(
            policies_session,
            SearchPoliciesInput(query="доставка"),
            embedder=embedder,
            rrf_k=0,
        )
    with pytest.raises(ValueError, match="RRF weight"):
        await search_store_policies(
            policies_session,
            SearchPoliciesInput(query="доставка"),
            embedder=embedder,
            vector_weight=0.0,
            fts_weight=0.0,
        )
    with pytest.raises(ValueError, match="min_broad_fts_rank"):
        await search_store_policies(
            policies_session,
            SearchPoliciesInput(query="доставка"),
            embedder=embedder,
            min_broad_fts_rank=-0.1,
        )
