"""Read-only async database engine, session helpers, and ORM models."""

from ai_support.db.engine import (
    build_ro_url,
    create_ro_engine,
    create_ro_session_factory,
    get_ro_session,
)
from ai_support.db.models import (
    EMBEDDING_DIM,
    Base,
    Category,
    DeliveryRate,
    PolicyChunk,
    Product,
    PromoCode,
    StoreSetting,
)

__all__ = [
    "EMBEDDING_DIM",
    "Base",
    "Category",
    "DeliveryRate",
    "PolicyChunk",
    "Product",
    "PromoCode",
    "StoreSetting",
    "build_ro_url",
    "create_ro_engine",
    "create_ro_session_factory",
    "get_ro_session",
]
