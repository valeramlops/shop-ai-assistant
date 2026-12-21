"""Idempotent PostgreSQL dataset loader with local embeddings and agent_ro hybrid search check."""

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, Self

import asyncpg
from pgvector.asyncpg import register_vector

from ai_support.config import Settings

try:
    from scripts.validate_data import (
        DatasetBundle,
        PolicyChunkSchema,
        ProductSchema,
        validate_dataset,
    )
except ModuleNotFoundError:
    from validate_data import (
        DatasetBundle,
        PolicyChunkSchema,
        ProductSchema,
        validate_dataset,
    )

DEFAULT_SCHEMA_PATH = Path("sql/schema.sql")
DEFAULT_DATA_DIR = Path("data")
DEFAULT_BATCH_SIZE = 32
DEFAULT_RRF_K = 60
DEFAULT_SMOKE_QUERY = "игровая видеокарта RTX"


class Embedder(Protocol):
    """Minimal interface for local or fake text embedders."""

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    """Lazy SentenceTransformer wrapper producing L2-normalized embeddings."""

    def __init__(self, model_name: str, expected_dim: int) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            model_kwargs = {"dtype": torch.float32} if not torch.cuda.is_available() else {}
            self._model = SentenceTransformer(self.model_name, model_kwargs=model_kwargs)
        return self._model

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        raw = model.encode_document(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors: list[list[float]] = raw.tolist()
        for idx, vec in enumerate(vectors):
            if len(vec) != self.expected_dim:
                raise ValueError(
                    f"Document embedding #{idx} has dim {len(vec)}, expected {self.expected_dim}"
                )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        raw = model.encode_query(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vector: list[float] = raw.tolist()
        if len(vector) != self.expected_dim:
            raise ValueError(
                f"Query embedding has dim {len(vector)}, expected {self.expected_dim}"
            )
        return vector


@dataclass(frozen=True)
class HybridSearchHit:
    """Single product candidate/result from a hybrid vector + full-text query."""

    sku: str
    name: str
    brand: str
    category_slug: str
    price: Decimal
    stock_qty: int
    vector_distance: float
    fts_rank: float
    rrf_score: float = 0.0

    def with_rrf_score(self, score: float) -> Self:
        return replace(self, rrf_score=score)


# --- Text preparation and batched embedding ---


def build_product_embedding_text(product: ProductSchema, category_name: str) -> str:
    """Build a semantic text representation of a product for vector indexing."""
    details = ", ".join(f"{key}: {value}" for key, value in sorted(product.attributes.items()))
    parts = [
        category_name.strip(),
        product.name,
        product.brand,
        details,
        product.description,
    ]
    return "\n".join(part for part in parts if part)


def build_policy_embedding_text(chunk: PolicyChunkSchema) -> str:
    """Build a semantic text representation of a policy chunk for vector indexing."""
    return f"{chunk.topic}\n{chunk.section_title}\n{chunk.content}".strip()


def embed_in_batches(
    texts: Sequence[str],
    embedder: Embedder,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    expected_dim: int = 1024,
) -> list[list[float]]:
    """Compute document embeddings in fixed-size batches and validate every vector shape."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if expected_dim <= 0:
        raise ValueError("expected_dim must be positive")
    if not texts:
        return []

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_vectors = embedder.embed_documents(batch, batch_size=batch_size)
        if len(batch_vectors) != len(batch):
            raise ValueError(
                f"Batch starting at {start} returned {len(batch_vectors)} vectors, "
                f"expected {len(batch)}"
            )
        for offset, vec in enumerate(batch_vectors):
            if len(vec) != expected_dim:
                raise ValueError(
                    f"Embedding #{start + offset} has dim {len(vec)}, expected {expected_dim}"
                )
            if not all(math.isfinite(val) for val in vec):
                raise ValueError(f"Embedding #{start + offset} contains non-finite values")
        vectors.extend(batch_vectors)

    return vectors


# --- PostgreSQL connection and transactional idempotent loader ---


async def _connect(
    settings: Settings,
    *,
    database: str,
    user: str,
    password: str,
    with_vector: bool = False,
) -> asyncpg.Connection:
    conn = await asyncpg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=database,
        user=user,
        password=password,
    )
    if with_vector:
        await register_vector(conn)
    return conn


async def load_bundle_in_transaction(
    conn: asyncpg.Connection,
    bundle: DatasetBundle,
    product_embeddings: Sequence[Sequence[float]],
    policy_embeddings: Sequence[Sequence[float]],
) -> dict[str, int]:
    """Atomically and idempotently load all 6 tables inside a single PostgreSQL transaction."""
    if len(product_embeddings) != len(bundle.products):
        raise ValueError(
            f"Product embeddings count ({len(product_embeddings)}) "
            f"does not match products count ({len(bundle.products)})"
        )
    if len(policy_embeddings) != len(bundle.policy_chunks):
        raise ValueError(
            f"Policy embeddings count ({len(policy_embeddings)}) "
            f"does not match policy chunks count ({len(bundle.policy_chunks)})"
        )

    async with conn.transaction():
        await conn.execute(
            """
            TRUNCATE TABLE
                products,
                categories,
                policy_chunks,
                delivery_rates,
                promo_codes,
                store_settings
            RESTART IDENTITY
            """
        )

        category_id_by_slug: dict[str, int] = {}
        for category in bundle.categories:
            category_id = await conn.fetchval(
                """
                INSERT INTO categories (slug, name, description)
                VALUES ($1, $2, $3)
                RETURNING id
                """,
                category.slug,
                category.name,
                category.description,
            )
            category_id_by_slug[category.slug] = int(category_id)

        await conn.executemany(
            """
            INSERT INTO products (
                sku, name, category_id, brand, price, old_price,
                stock_qty, warranty_months, attributes, description, embedding
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10, $11)
            """,
            [
                (
                    product.sku,
                    product.name,
                    category_id_by_slug[product.category_slug],
                    product.brand,
                    product.price,
                    product.old_price,
                    product.stock_qty,
                    product.warranty_months,
                    json.dumps(product.attributes, ensure_ascii=False),
                    product.description,
                    list(embedding),
                )
                for product, embedding in zip(bundle.products, product_embeddings, strict=True)
            ],
        )

        await conn.executemany(
            """
            INSERT INTO policy_chunks (topic, section_title, content, embedding)
            VALUES ($1, $2, $3, $4)
            """,
            [
                (chunk.topic, chunk.section_title, chunk.content, list(embedding))
                for chunk, embedding in zip(bundle.policy_chunks, policy_embeddings, strict=True)
            ],
        )

        await conn.executemany(
            """
            INSERT INTO delivery_rates (
                zone, method, cost, free_from_amount, days_min, days_max
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            [
                (
                    rate.zone,
                    rate.method,
                    rate.cost,
                    rate.free_from_amount,
                    rate.days_min,
                    rate.days_max,
                )
                for rate in bundle.delivery_rates
            ],
        )

        await conn.executemany(
            """
            INSERT INTO promo_codes (
                code, discount_type, discount_value, min_order_amount, valid_until, is_active
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            [
                (
                    promo.code,
                    promo.discount_type,
                    promo.discount_value,
                    promo.min_order_amount,
                    promo.valid_until,
                    promo.is_active,
                )
                for promo in bundle.promo_codes
            ],
        )

        await conn.executemany(
            """
            INSERT INTO store_settings (key, value, description)
            VALUES ($1, $2, $3)
            """,
            [(item.key, item.value, item.description) for item in bundle.store_settings],
        )

    return {
        "categories": len(bundle.categories),
        "products": len(bundle.products),
        "policy_chunks": len(bundle.policy_chunks),
        "delivery_rates": len(bundle.delivery_rates),
        "promo_codes": len(bundle.promo_codes),
        "store_settings": len(bundle.store_settings),
    }


async def load_dataset_to_db(
    settings: Settings,
    *,
    embedder: Embedder,
    data_dir: Path = DEFAULT_DATA_DIR,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    check_ratios: bool = True,
    database: str | None = None,
) -> dict[str, int]:
    """Validate data/, compute local embeddings, apply schema.sql, and load DB atomically."""
    report = validate_dataset(data_dir, check_ratios=check_ratios)
    if not report.ok:
        formatted = "\n".join(f"- {err}" for err in report.errors)
        raise ValueError(f"Dataset validation failed:\n{formatted}")

    bundle = report.bundle
    category_names = {category.slug: category.name for category in bundle.categories}

    product_texts = [
        build_product_embedding_text(product, category_names[product.category_slug])
        for product in bundle.products
    ]
    policy_texts = [build_policy_embedding_text(chunk) for chunk in bundle.policy_chunks]

    product_embeddings = embed_in_batches(
        product_texts,
        embedder,
        batch_size=batch_size,
        expected_dim=settings.embedding_dim,
    )
    policy_embeddings = embed_in_batches(
        policy_texts,
        embedder,
        batch_size=batch_size,
        expected_dim=settings.embedding_dim,
    )

    schema_sql = schema_path.read_text(encoding="utf-8")
    target_db = database or settings.postgres_db

    admin_conn = await _connect(
        settings,
        database=target_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        with_vector=False,
    )
    try:
        await admin_conn.execute(schema_sql)
        await register_vector(admin_conn)
        return await load_bundle_in_transaction(
            admin_conn,
            bundle,
            product_embeddings,
            policy_embeddings,
        )
    finally:
        await admin_conn.close()


# --- Hybrid search verification under agent_ro ---


def _compute_rank_maps(
    candidates: Sequence[HybridSearchHit],
) -> tuple[dict[str, int], dict[str, int]]:
    by_vector = sorted(candidates, key=lambda item: (item.vector_distance, item.sku))
    vector_ranks = {item.sku: rank for rank, item in enumerate(by_vector, start=1)}

    by_fts = sorted(
        (item for item in candidates if item.fts_rank > 0),
        key=lambda item: (-item.fts_rank, item.sku),
    )
    fts_ranks = {item.sku: rank for rank, item in enumerate(by_fts, start=1)}
    return vector_ranks, fts_ranks


def _apply_rrf_scores(
    candidates: Sequence[HybridSearchHit],
    *,
    vector_ranks: dict[str, int],
    fts_ranks: dict[str, int],
    limit: int,
    rrf_k: int,
) -> list[HybridSearchHit]:
    scored: list[HybridSearchHit] = []
    for hit in candidates:
        score = 0.0
        if hit.sku in vector_ranks:
            score += 1.0 / (rrf_k + vector_ranks[hit.sku])
        if hit.sku in fts_ranks:
            score += 1.0 / (rrf_k + fts_ranks[hit.sku])
        scored.append(hit.with_rrf_score(score))

    scored.sort(key=lambda item: (-item.rrf_score, item.vector_distance, item.sku))
    return scored[:limit]


def fuse_rrf_hits(
    candidates: Sequence[HybridSearchHit],
    *,
    limit: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[HybridSearchHit]:
    """Fuse vector and full-text ranks via Reciprocal Rank Fusion and return top-N hits."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if limit <= 0 or not candidates:
        return []

    vector_ranks, fts_ranks = _compute_rank_maps(candidates)
    return _apply_rrf_scores(
        candidates,
        vector_ranks=vector_ranks,
        fts_ranks=fts_ranks,
        limit=limit,
        rrf_k=rrf_k,
    )


async def smoke_hybrid_search(
    ro_conn: asyncpg.Connection,
    *,
    query: str,
    query_embedding: Sequence[float],
    category_slug: str | None = None,
    max_price: Decimal | None = None,
    in_stock_only: bool = True,
    limit: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[HybridSearchHit]:
    """Run a parameterized hybrid search (SQL filters + vector + search_tsv) under agent_ro."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if limit <= 0:
        return []

    rows = await ro_conn.fetch(
        """
        SELECT
            p.sku,
            p.name,
            p.brand,
            c.slug AS category_slug,
            p.price,
            p.stock_qty,
            (p.embedding <=> $2)::double precision AS vector_distance,
            ts_rank_cd(
                p.search_tsv,
                plainto_tsquery('russian', $1) || plainto_tsquery('simple', $1)
            )::double precision AS fts_rank
        FROM products AS p
        JOIN categories AS c ON c.id = p.category_id
        WHERE p.embedding IS NOT NULL
          AND ($3::text IS NULL OR c.slug = $3)
          AND ($4::numeric IS NULL OR p.price <= $4)
          AND (NOT $5::boolean OR p.stock_qty > 0)
        """,
        query,
        list(query_embedding),
        category_slug,
        max_price,
        in_stock_only,
    )

    candidates = [
        HybridSearchHit(
            sku=row["sku"],
            name=row["name"],
            brand=row["brand"],
            category_slug=row["category_slug"],
            price=row["price"],
            stock_qty=row["stock_qty"],
            vector_distance=float(row["vector_distance"]),
            fts_rank=float(row["fts_rank"]),
        )
        for row in rows
    ]
    return fuse_rrf_hits(candidates, limit=limit, rrf_k=rrf_k)


# --- CLI entrypoint ---


async def _run_cli(args: argparse.Namespace) -> None:
    settings = Settings()
    embedder = LocalEmbedder(
        model_name=settings.embedding_model,
        expected_dim=settings.embedding_dim,
    )

    counts = await load_dataset_to_db(
        settings,
        embedder=embedder,
        data_dir=args.data_dir,
        schema_path=args.schema_path,
        batch_size=args.batch_size,
        check_ratios=not args.skip_ratios,
    )
    summary = ", ".join(f"{table}={count}" for table, count in counts.items())
    print(f"Loaded PostgreSQL ({settings.postgres_db}): {summary}")

    if args.skip_smoke:
        return

    query_embedding = embedder.embed_query(args.smoke_query)
    ro_conn = await _connect(
        settings,
        database=settings.postgres_db,
        user=settings.agent_ro_user,
        password=settings.agent_ro_password,
        with_vector=True,
    )
    try:
        hits = await smoke_hybrid_search(
            ro_conn,
            query=args.smoke_query,
            query_embedding=query_embedding,
            category_slug=args.smoke_category,
            max_price=args.smoke_max_price,
            in_stock_only=True,
            limit=5,
        )
    finally:
        await ro_conn.close()

    print(f"Hybrid search smoke check under '{settings.agent_ro_user}' for {args.smoke_query!r}:")
    if not hits:
        print("  (no results)")
        return
    for idx, hit in enumerate(hits, start=1):
        print(
            f"  {idx}. [{hit.sku}] {hit.name} | {hit.price} RUB | stock={hit.stock_qty} "
            f"| rrf={hit.rrf_score:.4f} (vec={hit.vector_distance:.4f}, fts={hit.fts_rank:.4f})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply schema.sql, validate data/, compute embeddings, and load PostgreSQL."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--skip-ratios", action="store_true")
    parser.add_argument("--smoke-query", type=str, default=DEFAULT_SMOKE_QUERY)
    parser.add_argument("--smoke-category", type=str, default=None)
    parser.add_argument("--smoke-max-price", type=Decimal, default=None)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args(argv)

    try:
        asyncio.run(_run_cli(args))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
