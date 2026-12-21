"""SQLAlchemy 2.0 ORM models matching sql/schema.sql (6 tables + pgvector + tsvector)."""

from datetime import date
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBEDDING_DIM = 1024


class Base(DeclarativeBase):
    """Declarative base for all AI_Support PostgreSQL ORM models."""


class Category(Base):
    __tablename__ = "categories"
    __table_args__ = (
        CheckConstraint("btrim(slug) <> ''", name="ck_categories_slug_non_empty"),
        CheckConstraint("btrim(name) <> ''", name="ck_categories_name_non_empty"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=text("''")
    )

    products: Mapped[list["Product"]] = relationship(back_populates="category")


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("btrim(sku) <> ''", name="ck_products_sku_non_empty"),
        CheckConstraint("btrim(name) <> ''", name="ck_products_name_non_empty"),
        CheckConstraint("btrim(brand) <> ''", name="ck_products_brand_non_empty"),
        CheckConstraint("price > 0", name="ck_products_price_positive"),
        CheckConstraint(
            "old_price IS NULL OR old_price > price",
            name="ck_products_old_price_gt_price",
        ),
        CheckConstraint("stock_qty >= 0", name="ck_products_stock_non_negative"),
        CheckConstraint("warranty_months >= 0", name="ck_products_warranty_non_negative"),
        CheckConstraint(
            "jsonb_typeof(attributes) = 'object'",
            name="ck_products_attributes_object",
        ),
        Index("idx_products_search_tsv", "search_tsv", postgresql_using="gin"),
        Index("idx_products_category_id", "category_id"),
        Index("idx_products_brand", "brand"),
        Index("idx_products_price", "price"),
        Index("idx_products_stock_qty", "stock_qty"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("categories.id", ondelete="RESTRICT"), nullable=False
    )
    brand: Mapped[str] = mapped_column(String(128), nullable=False)
    price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    old_price: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    stock_qty: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    warranty_months: Mapped[int] = mapped_column(
        Integer, nullable=False, default=12, server_default=text("12")
    )
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    description: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=text("''")
    )
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('simple', sku || ' ' || brand), 'A') "
            "|| setweight(to_tsvector('russian', name), 'B') "
            "|| setweight(to_tsvector('russian', description), 'C')",
            persisted=True,
        ),
    )

    category: Mapped[Category] = relationship(back_populates="products")


class PolicyChunk(Base):
    __tablename__ = "policy_chunks"
    __table_args__ = (
        CheckConstraint("btrim(topic) <> ''", name="ck_policy_chunks_topic_non_empty"),
        CheckConstraint(
            "btrim(section_title) <> ''",
            name="ck_policy_chunks_section_title_non_empty",
        ),
        CheckConstraint("btrim(content) <> ''", name="ck_policy_chunks_content_non_empty"),
        Index("idx_policy_chunks_search_tsv", "search_tsv", postgresql_using="gin"),
        Index("idx_policy_chunks_topic", "topic"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic: Mapped[str] = mapped_column(String(64), nullable=False)
    section_title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('russian', COALESCE(section_title, '')), 'A') "
            "|| setweight(to_tsvector('russian', COALESCE(content, '')), 'B')",
            persisted=True,
        ),
    )


class DeliveryRate(Base):
    __tablename__ = "delivery_rates"
    __table_args__ = (
        CheckConstraint("btrim(zone) <> ''", name="ck_delivery_rates_zone_non_empty"),
        CheckConstraint("btrim(method) <> ''", name="ck_delivery_rates_method_non_empty"),
        CheckConstraint("cost >= 0", name="ck_delivery_rates_cost_non_negative"),
        CheckConstraint(
            "free_from_amount IS NULL OR free_from_amount > 0",
            name="ck_delivery_rates_free_from_positive",
        ),
        CheckConstraint("days_min >= 0", name="ck_delivery_rates_days_min_non_negative"),
        CheckConstraint("days_max >= days_min", name="ck_delivery_rates_days_range"),
        UniqueConstraint("zone", "method", name="uq_delivery_rates_zone_method"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone: Mapped[str] = mapped_column(String(64), nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    cost: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    free_from_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    days_min: Mapped[int] = mapped_column(Integer, nullable=False)
    days_max: Mapped[int] = mapped_column(Integer, nullable=False)


class PromoCode(Base):
    __tablename__ = "promo_codes"
    __table_args__ = (
        CheckConstraint("btrim(code) <> ''", name="ck_promo_codes_code_non_empty"),
        CheckConstraint(
            "discount_type IN ('percent', 'fixed')",
            name="ck_promo_codes_discount_type",
        ),
        CheckConstraint("discount_value > 0", name="ck_promo_codes_discount_value_positive"),
        CheckConstraint(
            "min_order_amount >= 0",
            name="ck_promo_codes_min_order_non_negative",
        ),
        CheckConstraint(
            "discount_type <> 'percent' OR discount_value <= 100",
            name="ck_promo_codes_percent_limit",
        ),
    )

    code: Mapped[str] = mapped_column(String(64), primary_key=True)
    discount_type: Mapped[str] = mapped_column(String(16), nullable=False)
    discount_value: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    min_order_amount: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    valid_until: Mapped[date] = mapped_column(Date, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False)


class StoreSetting(Base):
    __tablename__ = "store_settings"
    __table_args__ = (
        CheckConstraint("btrim(key) <> ''", name="ck_store_settings_key_non_empty"),
    )

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=text("''")
    )
