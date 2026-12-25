"""Catalog services: hybrid product search (SQL filters + pgvector + tsvector + RRF)."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy import Select, func, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_support.db.models import Category, Product, StoreSetting
from ai_support.services.embeddings import EmbeddingProvider, get_embedding_service
from ai_support.services.schemas import (
    CompareProductsInput,
    CompareProductsOutput,
    ComparisonAttributeRow,
    ProductDetails,
    ProductDetailsInput,
    ProductDetailsOutput,
    ProductSearchItem,
    SearchProductsInput,
    SearchProductsOutput,
)

DEFAULT_RRF_K = 60
DEFAULT_VECTOR_WEIGHT = 1.0
DEFAULT_FTS_WEIGHT = 1.2
DEFAULT_MAX_VECTOR_DISTANCE = 0.52
DEFAULT_RETURN_DAYS = 14
_TITLE_SKU_WEIGHTS = literal_column("ARRAY[0.0, 0.0, 0.4, 1.0]::real[]")
_TWO_PLACES = Decimal("0.01")
_HUNDRED = Decimal("100")
_FTS_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_SPEC_TOKEN_RE = re.compile(r"^[a-z0-9]*[a-z][a-z0-9]*$", re.IGNORECASE)


@dataclass(frozen=True)
class _SearchCandidate:
    product: Product
    category_slug: str
    category_name: str
    vector_distance: float | None
    strict_fts_rank: float
    title_sku_rank: float
    fts_rank: float
    exact_sku_match: bool


def compute_discount(price: Decimal, old_price: Decimal | None) -> tuple[Decimal, Decimal]:
    """Return (discount_amount, discount_percent) rounded to 2 decimal places."""
    if old_price is None or old_price <= price:
        return Decimal("0.00"), Decimal("0.00")
    amount = (old_price - price).quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)
    percent = ((amount / old_price) * _HUNDRED).quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)
    return amount, percent


def _extract_query_tokens(query: str) -> list[str]:
    tokens = [token.lower() for token in _FTS_TOKEN_RE.findall(query)]
    return list(dict.fromkeys(tokens))


def _build_or_fts_query(tokens: Sequence[str]) -> str | None:
    if not tokens:
        return None
    return " OR ".join(tokens)


def _extract_spec_tokens(tokens: Sequence[str]) -> list[str]:
    """Extract Latin/alphanumeric hardware spec tokens (e.g. rtx, ddr5, am5, 5070, ti, anc)."""
    return [
        token
        for token in tokens
        if _SPEC_TOKEN_RE.match(token) or (token.isdigit() and len(token) >= 3)
    ]


def _to_search_item(
    product: Product,
    *,
    category_slug: str,
    category_name: str,
    rrf_score: float | None = None,
) -> ProductSearchItem:
    discount_amount, discount_percent = compute_discount(product.price, product.old_price)
    return ProductSearchItem(
        sku=product.sku,
        name=product.name,
        category_slug=category_slug,
        category_name=category_name,
        brand=product.brand,
        price=product.price,
        old_price=product.old_price,
        discount_amount=discount_amount,
        discount_percent=discount_percent,
        stock_qty=product.stock_qty,
        in_stock=product.stock_qty > 0,
        warranty_months=product.warranty_months,
        key_attributes=dict(product.attributes),
        rrf_score=round(rrf_score, 6) if rrf_score is not None else None,
    )


async def _resolve_category(
    session: AsyncSession,
    requested_category: str,
) -> tuple[str | None, list[tuple[str, str]]]:
    stmt = select(Category.slug, Category.name).order_by(Category.slug)
    rows = (await session.execute(stmt)).all()
    categories = [(str(slug), str(name)) for slug, name in rows]
    needle = requested_category.strip().casefold()
    for slug, name in categories:
        if slug.casefold() == needle or name.casefold() == needle:
            return slug, categories
    return None, categories


def _apply_product_filters(
    stmt: Select[Any],
    params: SearchProductsInput,
    *,
    resolved_category_slug: str | None,
) -> Select[Any]:
    if resolved_category_slug is not None:
        stmt = stmt.where(Category.slug == resolved_category_slug)
    if params.brand is not None:
        stmt = stmt.where(func.lower(Product.brand) == params.brand.lower())
    if params.sku is not None:
        stmt = stmt.where(func.lower(Product.sku) == params.sku.lower())
    if params.price_min is not None:
        stmt = stmt.where(Product.price >= params.price_min)
    if params.price_max is not None:
        stmt = stmt.where(Product.price <= params.price_max)
    if params.in_stock_only:
        stmt = stmt.where(Product.stock_qty > 0)
    if params.has_discount:
        stmt = stmt.where(Product.old_price.is_not(None))
    return stmt


def _build_applied_filters(
    params: SearchProductsInput,
    *,
    resolved_category_slug: str | None,
) -> dict[str, Any]:
    filters: dict[str, Any] = {
        "in_stock_only": params.in_stock_only,
        "has_discount": params.has_discount,
        "sort_by": params.sort_by,
        "limit": params.limit,
    }
    if params.query is not None:
        filters["query"] = params.query
    if resolved_category_slug is not None:
        filters["category"] = resolved_category_slug
    elif params.category is not None:
        filters["category"] = params.category
    if params.brand is not None:
        filters["brand"] = params.brand
    if params.sku is not None:
        filters["sku"] = params.sku
    if params.price_min is not None:
        filters["price_min"] = str(params.price_min)
    if params.price_max is not None:
        filters["price_max"] = str(params.price_max)
    return filters


def _rank_candidates_rrf(
    candidates: Sequence[_SearchCandidate],
    *,
    query_token_count: int,
    rrf_k: int,
    vector_weight: float,
    fts_weight: float,
    max_vector_distance: float,
) -> list[tuple[_SearchCandidate, float]]:
    if not candidates:
        return []

    relevant: list[_SearchCandidate] = []
    for item in candidates:
        has_strong_strict_fts = (
            item.title_sku_rank > 0.0
            if query_token_count <= 1
            else item.strict_fts_rank > 0.0
        )
        has_close_vector = (
            item.vector_distance is not None and item.vector_distance <= max_vector_distance
        )
        fallback_no_vector = item.vector_distance is None and item.fts_rank > 0.0
        if item.exact_sku_match or has_strong_strict_fts or has_close_vector or fallback_no_vector:
            relevant.append(item)

    if not relevant:
        return []

    with_vectors = [item for item in relevant if item.vector_distance is not None]
    by_vector = sorted(
        with_vectors,
        key=lambda item: (
            item.vector_distance if item.vector_distance is not None else 2.0,
            item.product.sku,
        ),
    )
    vector_ranks = {item.product.sku: rank for rank, item in enumerate(by_vector, start=1)}

    by_fts = sorted(
        (item for item in relevant if item.fts_rank > 0.0),
        key=lambda item: (-item.fts_rank, item.product.sku),
    )
    fts_ranks = {item.product.sku: rank for rank, item in enumerate(by_fts, start=1)}

    scored: list[tuple[_SearchCandidate, float]] = []
    for item in relevant:
        score = 0.0
        sku = item.product.sku
        if sku in vector_ranks:
            score += vector_weight / (rrf_k + vector_ranks[sku])
        if sku in fts_ranks:
            score += fts_weight / (rrf_k + fts_ranks[sku])
        scored.append((item, score))

    scored.sort(
        key=lambda pair: (
            not pair[0].exact_sku_match,
            -pair[1],
            pair[0].vector_distance if pair[0].vector_distance is not None else 2.0,
            pair[0].product.sku,
        )
    )
    return scored


async def search_products(
    session: AsyncSession,
    params: SearchProductsInput,
    *,
    embedder: EmbeddingProvider | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    fts_weight: float = DEFAULT_FTS_WEIGHT,
    max_vector_distance: float = DEFAULT_MAX_VECTOR_DISTANCE,
) -> SearchProductsOutput:
    """Hybrid product catalog search (hard SQL filters + cosine vector + FTS + RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if vector_weight < 0 or fts_weight < 0:
        raise ValueError("RRF weights cannot be negative")
    if vector_weight == 0 and fts_weight == 0:
        raise ValueError("At least one RRF weight must be positive")

    resolved_category_slug: str | None = None
    if params.category is not None:
        resolved_category_slug, all_categories = await _resolve_category(session, params.category)
        if resolved_category_slug is None:
            available = ", ".join(f"{slug} ({name})" for slug, name in all_categories)
            return SearchProductsOutput(
                items=[],
                total_found=0,
                applied_filters=_build_applied_filters(params, resolved_category_slug=None),
                message=(
                    f"Категория {params.category!r} не найдена. "
                    f"Доступные категории: {available}."
                ),
            )

    applied_filters = _build_applied_filters(
        params,
        resolved_category_slug=resolved_category_slug,
    )

    # Filter-only / exact-SKU lookup path: skip embedding computation entirely.
    if params.query is None or params.sku is not None:
        stmt = (
            select(Product, Category.slug, Category.name)
            .join(Category, Category.id == Product.category_id)
        )
        stmt = _apply_product_filters(stmt, params, resolved_category_slug=resolved_category_slug)

        if params.sort_by == "price_desc":
            stmt = stmt.order_by(Product.price.desc(), Product.sku.asc())
        else:
            stmt = stmt.order_by(Product.price.asc(), Product.sku.asc())

        rows = (await session.execute(stmt)).all()
        total_found = len(rows)
        items = [
            _to_search_item(product, category_slug=cat_slug, category_name=cat_name)
            for product, cat_slug, cat_name in rows[: params.limit]
        ]
        message = None if items else "По заданным фильтрам товары не найдены."
        return SearchProductsOutput(
            items=items,
            total_found=total_found,
            applied_filters=applied_filters,
            message=message,
        )

    # Hybrid semantic + full-text search path.
    active_embedder = embedder if embedder is not None else get_embedding_service()
    query_vec = active_embedder.embed_query(params.query)
    query_tokens = _extract_query_tokens(params.query)

    ru_strict_tsq = func.plainto_tsquery("russian", params.query)
    simple_strict_tsq = func.plainto_tsquery("simple", params.query)
    strict_rank = func.greatest(
        func.ts_rank_cd(Product.search_tsv, ru_strict_tsq),
        func.ts_rank_cd(Product.search_tsv, simple_strict_tsq),
    )
    title_sku_rank = func.greatest(
        func.ts_rank_cd(_TITLE_SKU_WEIGHTS, Product.search_tsv, ru_strict_tsq),
        func.ts_rank_cd(_TITLE_SKU_WEIGHTS, Product.search_tsv, simple_strict_tsq),
    )

    or_query_text = _build_or_fts_query(query_tokens)
    if or_query_text is not None:
        broad_rank = func.greatest(
            func.ts_rank_cd(
                Product.search_tsv, func.websearch_to_tsquery("russian", or_query_text)
            ),
            func.ts_rank_cd(
                Product.search_tsv, func.websearch_to_tsquery("simple", or_query_text)
            ),
        )
        fts_expr = (strict_rank * 2.0) + broad_rank
    else:
        fts_expr = strict_rank

    spec_tokens = _extract_spec_tokens(query_tokens)
    if spec_tokens:
        spec_strict = func.plainto_tsquery("simple", " ".join(spec_tokens))
        fts_expr = fts_expr + (func.ts_rank_cd(Product.search_tsv, spec_strict) * 3.0)

    stmt = (
        select(
            Product,
            Category.slug.label("category_slug"),
            Category.name.label("category_name"),
            Product.embedding.cosine_distance(query_vec).label("vector_distance"),
            strict_rank.label("strict_fts_rank"),
            title_sku_rank.label("title_sku_rank"),
            fts_expr.label("fts_rank"),
        )
        .join(Category, Category.id == Product.category_id)
    )
    stmt = _apply_product_filters(stmt, params, resolved_category_slug=resolved_category_slug)

    rows = (await session.execute(stmt)).all()
    query_lower = params.query.lower()
    candidates = [
        _SearchCandidate(
            product=row[0],
            category_slug=str(row.category_slug),
            category_name=str(row.category_name),
            vector_distance=float(row.vector_distance) if row.vector_distance is not None else None,
            strict_fts_rank=float(row.strict_fts_rank) if row.strict_fts_rank is not None else 0.0,
            title_sku_rank=float(row.title_sku_rank) if row.title_sku_rank is not None else 0.0,
            fts_rank=float(row.fts_rank) if row.fts_rank is not None else 0.0,
            exact_sku_match=row[0].sku.lower() == query_lower,
        )
        for row in rows
    ]

    ranked = _rank_candidates_rrf(
        candidates,
        query_token_count=len(query_tokens),
        rrf_k=rrf_k,
        vector_weight=vector_weight,
        fts_weight=fts_weight,
        max_vector_distance=max_vector_distance,
    )

    if params.sort_by in ("price_asc", "price_desc"):
        strong_title_or_sku = [
            pair
            for pair in ranked
            if pair[0].exact_sku_match or pair[0].title_sku_rank > 0.0
        ]
        if strong_title_or_sku:
            pool = strong_title_or_sku
        else:
            fts_matches = [pair for pair in ranked if pair[0].fts_rank > 0.0]
            pool = fts_matches if fts_matches else ranked[: max(params.limit * 2, 10)]

        if params.sort_by == "price_asc":
            ranked = sorted(
                pool,
                key=lambda pair: (pair[0].product.price, -pair[1], pair[0].product.sku),
            )
        else:
            ranked = sorted(
                pool,
                key=lambda pair: (-pair[0].product.price, -pair[1], pair[0].product.sku),
            )

    total_found = len(ranked)
    items = [
        _to_search_item(
            candidate.product,
            category_slug=candidate.category_slug,
            category_name=candidate.category_name,
            rrf_score=score,
        )
        for candidate, score in ranked[: params.limit]
    ]
    message = None if items else "По вашему запросу подходящих товаров не найдено."
    return SearchProductsOutput(
        items=items,
        total_found=total_found,
        applied_filters=applied_filters,
        message=message,
    )


async def _get_return_days(session: AsyncSession) -> int:
    raw = await session.scalar(
        select(StoreSetting.value).where(StoreSetting.key == "return_days")
    )
    if raw is None:
        return DEFAULT_RETURN_DAYS
    parsed = int(str(raw).strip())
    if parsed < 0:
        raise ValueError(f"Invalid return_days setting in store_settings: {raw!r}")
    return parsed


def _to_product_details(
    product: Product,
    *,
    category_slug: str,
    category_name: str,
    return_days: int,
) -> ProductDetails:
    discount_amount, discount_percent = compute_discount(product.price, product.old_price)
    return ProductDetails(
        sku=product.sku,
        name=product.name,
        category_slug=category_slug,
        category_name=category_name,
        brand=product.brand,
        price=product.price,
        old_price=product.old_price,
        discount_amount=discount_amount,
        discount_percent=discount_percent,
        stock_qty=product.stock_qty,
        in_stock=product.stock_qty > 0,
        warranty_months=product.warranty_months,
        return_days=return_days,
        attributes=dict(product.attributes),
        description=product.description,
    )


def _values_differ(values: Sequence[Any]) -> bool:
    if len(values) < 2:
        return False
    first = values[0]
    first_is_bool = isinstance(first, bool)
    return any(
        (isinstance(val, bool) != first_is_bool) or (val != first)
        for val in values[1:]
    )


def _build_attribute_matrix(products: Sequence[ProductDetails]) -> list[ComparisonAttributeRow]:
    if len(products) < 2:
        return []

    all_keys = sorted({key for product in products for key in product.attributes})
    matrix: list[ComparisonAttributeRow] = []
    for key in all_keys:
        values = {product.sku: product.attributes.get(key) for product in products}
        matrix.append(
            ComparisonAttributeRow(
                attribute=key,
                values=values,
                is_different=_values_differ(list(values.values())),
            )
        )
    return matrix


async def get_product_details(
    session: AsyncSession,
    params: ProductDetailsInput,
) -> ProductDetailsOutput:
    """Fetch complete product specifications, discount, stock, warranty, and return days by SKU."""
    stmt = (
        select(Product, Category.slug, Category.name)
        .join(Category, Category.id == Product.category_id)
        .where(func.lower(Product.sku) == params.sku.lower())
    )
    row = (await session.execute(stmt)).one_or_none()
    if row is None:
        return ProductDetailsOutput(
            found=False,
            product=None,
            message=f"Товар с артикулом {params.sku!r} не найден в каталоге.",
        )

    product, category_slug, category_name = row
    return_days = await _get_return_days(session)
    details = _to_product_details(
        product,
        category_slug=str(category_slug),
        category_name=str(category_name),
        return_days=return_days,
    )
    return ProductDetailsOutput(found=True, product=details, message=None)


async def compare_products(
    session: AsyncSession,
    params: CompareProductsInput,
) -> CompareProductsOutput:
    """Build a side-by-side JSONB attribute comparison matrix for 2 to 4 products by SKU."""
    requested_lower = [sku.lower() for sku in params.skus]
    stmt = (
        select(Product, Category.slug, Category.name)
        .join(Category, Category.id == Product.category_id)
        .where(func.lower(Product.sku).in_(requested_lower))
    )
    rows = (await session.execute(stmt)).all()
    by_sku_lower = {
        row[0].sku.lower(): (row[0], str(row[1]), str(row[2]))
        for row in rows
    }

    return_days = await _get_return_days(session) if by_sku_lower else DEFAULT_RETURN_DAYS

    products: list[ProductDetails] = []
    missing_skus: list[str] = []
    for requested_sku in params.skus:
        match = by_sku_lower.get(requested_sku.lower())
        if match is None:
            missing_skus.append(requested_sku)
            continue
        product, category_slug, category_name = match
        products.append(
            _to_product_details(
                product,
                category_slug=category_slug,
                category_name=category_name,
                return_days=return_days,
            )
        )

    same_category = len({item.category_slug for item in products}) <= 1
    attribute_matrix = _build_attribute_matrix(products)

    notes: list[str] = []
    if not products:
        notes.append(f"Товары с артикулами {', '.join(missing_skus)} не найдены в каталоге.")
    elif len(products) == 1:
        notes.append(
            f"Для сравнения недостаточно товаров: не найдены артикулы {', '.join(missing_skus)}. "
            f"Найден только {products[0].sku}."
        )
    else:
        if missing_skus:
            notes.append(
                f"Часть артикулов не найдена ({', '.join(missing_skus)}); "
                "сравнение выполнено для найденных товаров."
            )
        if not same_category:
            notes.append(
                "Сравниваемые товары относятся к разным категориям; "
                "часть характеристик отсутствует у отдельных моделей."
            )

    return CompareProductsOutput(
        products=products,
        missing_skus=missing_skus,
        attribute_matrix=attribute_matrix,
        same_category=same_category,
        message=" ".join(notes) if notes else None,
    )
