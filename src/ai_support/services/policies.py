"""Store policy RAG service: hybrid search over policy_chunks + store_settings constants."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.db.models import PolicyChunk, StoreSetting
from ai_support.services.embeddings import EmbeddingProvider, get_embedding_service
from ai_support.services.schemas import (
    PolicyMatch,
    PolicyTopic,
    SearchPoliciesInput,
    SearchPoliciesOutput,
)

DEFAULT_POLICY_RRF_K = 60
DEFAULT_POLICY_VECTOR_WEIGHT = 1.0
DEFAULT_POLICY_FTS_WEIGHT = 1.2
DEFAULT_POLICY_MAX_VECTOR_DISTANCE = 0.54
DEFAULT_POLICY_MIN_BROAD_FTS_RANK = 0.75

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_SPEC_TOKEN_RE = re.compile(r"^[a-z0-9]*[a-z][a-z0-9]*$", re.IGNORECASE)

TOPIC_SETTING_KEYS: dict[PolicyTopic, tuple[str, ...]] = {
    "delivery": ("pickup_hold_days", "support_hours"),
    "returns": (
        "return_days",
        "defective_return_days",
        "refund_processing_days",
        "support_hours",
    ),
    "warranty": (
        "warranty_repair_max_days",
        "refund_processing_days",
        "support_hours",
    ),
    "promotions": (
        "max_promo_codes_per_order",
        "promo_applies_to_discounted_items",
        "currency",
    ),
    "payment": ("currency", "min_installment_amount", "support_hours"),
}


@dataclass(frozen=True)
class _PolicyCandidate:
    chunk: PolicyChunk
    vector_distance: float | None
    strict_fts_rank: float
    broad_fts_rank: float
    fts_rank: float


def _extract_tokens(query: str) -> list[str]:
    tokens = [token.lower() for token in _TOKEN_RE.findall(query)]
    return list(dict.fromkeys(tokens))


def _extract_policy_spec_tokens(tokens: Sequence[str]) -> list[str]:
    """Extract Latin/alphanumeric policy tokens (e.g. welcome10, pro5000, boxberry, 54)."""
    return [
        token
        for token in tokens
        if _SPEC_TOKEN_RE.match(token) or (token.isdigit() and len(token) >= 2)
    ]


def _rank_policy_candidates(
    candidates: Sequence[_PolicyCandidate],
    *,
    rrf_k: int,
    vector_weight: float,
    fts_weight: float,
    max_vector_distance: float,
    min_broad_fts_rank: float,
) -> list[tuple[_PolicyCandidate, float]]:
    if not candidates:
        return []

    relevant: list[_PolicyCandidate] = []
    for item in candidates:
        has_strict_fts = item.strict_fts_rank > 0.0
        has_strong_broad_fts = item.broad_fts_rank >= min_broad_fts_rank
        has_close_vector = (
            item.vector_distance is not None and item.vector_distance <= max_vector_distance
        )
        fallback_no_vector = item.vector_distance is None and item.fts_rank > 0.0
        if has_strict_fts or has_strong_broad_fts or has_close_vector or fallback_no_vector:
            relevant.append(item)

    if not relevant:
        return []

    with_vectors = [item for item in relevant if item.vector_distance is not None]
    by_vector = sorted(
        with_vectors,
        key=lambda item: (
            item.vector_distance if item.vector_distance is not None else 2.0,
            item.chunk.id,
        ),
    )
    vector_ranks = {item.chunk.id: rank for rank, item in enumerate(by_vector, start=1)}

    by_fts = sorted(
        (item for item in relevant if item.fts_rank > 0.0),
        key=lambda item: (-item.fts_rank, item.chunk.id),
    )
    fts_ranks = {item.chunk.id: rank for rank, item in enumerate(by_fts, start=1)}

    scored: list[tuple[_PolicyCandidate, float]] = []
    for item in relevant:
        score = 0.0
        chunk_id = item.chunk.id
        if chunk_id in vector_ranks:
            score += vector_weight / (rrf_k + vector_ranks[chunk_id])
        if chunk_id in fts_ranks:
            score += fts_weight / (rrf_k + fts_ranks[chunk_id])
        scored.append((item, score))

    scored.sort(
        key=lambda pair: (
            -pair[1],
            pair[0].vector_distance if pair[0].vector_distance is not None else 2.0,
            pair[0].chunk.id,
        )
    )
    return scored


async def _load_store_constants(
    session: AsyncSession,
    topics: Sequence[PolicyTopic],
) -> dict[str, str]:
    keys = sorted({key for topic in topics for key in TOPIC_SETTING_KEYS.get(topic, ())})
    if not keys:
        return {}
    stmt = (
        select(StoreSetting.key, StoreSetting.value)
        .where(StoreSetting.key.in_(keys))
        .order_by(StoreSetting.key)
    )
    rows = (await session.execute(stmt)).all()
    return {str(key): str(value) for key, value in rows}


async def search_store_policies(
    session: AsyncSession,
    params: SearchPoliciesInput,
    *,
    embedder: EmbeddingProvider | None = None,
    rrf_k: int = DEFAULT_POLICY_RRF_K,
    vector_weight: float = DEFAULT_POLICY_VECTOR_WEIGHT,
    fts_weight: float = DEFAULT_POLICY_FTS_WEIGHT,
    max_vector_distance: float = DEFAULT_POLICY_MAX_VECTOR_DISTANCE,
    min_broad_fts_rank: float = DEFAULT_POLICY_MIN_BROAD_FTS_RANK,
) -> SearchPoliciesOutput:
    """Hybrid semantic + FTS search over store policy chunks with store_settings constants."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if vector_weight < 0 or fts_weight < 0:
        raise ValueError("RRF weights cannot be negative")
    if vector_weight == 0 and fts_weight == 0:
        raise ValueError("At least one RRF weight must be positive")
    if min_broad_fts_rank < 0:
        raise ValueError("min_broad_fts_rank cannot be negative")

    active_embedder = embedder if embedder is not None else get_embedding_service()
    query_vec = active_embedder.embed_query(params.query)
    tokens = _extract_tokens(params.query)

    strict_rank = func.greatest(
        func.ts_rank_cd(PolicyChunk.search_tsv, func.plainto_tsquery("russian", params.query)),
        func.ts_rank_cd(PolicyChunk.search_tsv, func.plainto_tsquery("simple", params.query)),
    )

    if tokens:
        or_query = " OR ".join(tokens)
        broad_rank = func.greatest(
            func.ts_rank_cd(
                PolicyChunk.search_tsv, func.websearch_to_tsquery("russian", or_query)
            ),
            func.ts_rank_cd(
                PolicyChunk.search_tsv, func.websearch_to_tsquery("simple", or_query)
            ),
        )
    else:
        broad_rank = strict_rank

    fts_expr = (strict_rank * 2.0) + broad_rank

    spec_tokens = _extract_policy_spec_tokens(tokens)
    if spec_tokens:
        spec_strict = func.plainto_tsquery("simple", " ".join(spec_tokens))
        fts_expr = fts_expr + (func.ts_rank_cd(PolicyChunk.search_tsv, spec_strict) * 3.0)

    stmt = select(
        PolicyChunk,
        PolicyChunk.embedding.cosine_distance(query_vec).label("vector_distance"),
        strict_rank.label("strict_fts_rank"),
        broad_rank.label("broad_fts_rank"),
        fts_expr.label("fts_rank"),
    )
    if params.topic is not None:
        stmt = stmt.where(PolicyChunk.topic == params.topic)

    rows = (await session.execute(stmt)).all()
    candidates = [
        _PolicyCandidate(
            chunk=row[0],
            vector_distance=float(row.vector_distance) if row.vector_distance is not None else None,
            strict_fts_rank=float(row.strict_fts_rank) if row.strict_fts_rank is not None else 0.0,
            broad_fts_rank=float(row.broad_fts_rank) if row.broad_fts_rank is not None else 0.0,
            fts_rank=float(row.fts_rank) if row.fts_rank is not None else 0.0,
        )
        for row in rows
    ]

    ranked = _rank_policy_candidates(
        candidates,
        rrf_k=rrf_k,
        vector_weight=vector_weight,
        fts_weight=fts_weight,
        max_vector_distance=max_vector_distance,
        min_broad_fts_rank=min_broad_fts_rank,
    )

    top_pairs = ranked[: params.top_k]
    if not top_pairs:
        return SearchPoliciesOutput(
            matches=[],
            store_constants={},
            message="По вашему запросу релевантных разделов в правилах магазина не найдено.",
        )

    matches = [
        PolicyMatch(
            topic=candidate.chunk.topic,  # type: ignore[arg-type]
            section_title=candidate.chunk.section_title,
            content=candidate.chunk.content,
            score=round(score, 6),
        )
        for candidate, score in top_pairs
    ]
    matched_topics: list[PolicyTopic] = list(dict.fromkeys(match.topic for match in matches))
    store_constants = await _load_store_constants(session, matched_topics)

    return SearchPoliciesOutput(
        matches=matches,
        store_constants=store_constants,
        message=None,
    )
