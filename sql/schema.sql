CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS categories (
    id SERIAL PRIMARY KEY,
    slug VARCHAR(64) NOT NULL UNIQUE CHECK (btrim(slug) <> ''),
    name VARCHAR(128) NOT NULL CHECK (btrim(name) <> ''),
    description TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS products (
    id SERIAL PRIMARY KEY,
    sku VARCHAR(64) NOT NULL UNIQUE CHECK (btrim(sku) <> ''),
    name VARCHAR(255) NOT NULL CHECK (btrim(name) <> ''),
    category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE RESTRICT,
    brand VARCHAR(128) NOT NULL CHECK (btrim(brand) <> ''),
    price NUMERIC(12, 2) NOT NULL CHECK (price > 0),
    old_price NUMERIC(12, 2) CHECK (old_price IS NULL OR old_price > price),
    stock_qty INTEGER NOT NULL DEFAULT 0 CHECK (stock_qty >= 0),
    warranty_months INTEGER NOT NULL DEFAULT 12 CHECK (warranty_months >= 0),
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(attributes) = 'object'),
    description TEXT NOT NULL DEFAULT '',
    embedding VECTOR(1024),
    search_tsv TSVECTOR GENERATED ALWAYS AS (setweight(to_tsvector('simple', sku || ' ' || brand), 'A')
    || setweight(to_tsvector('russian', name), 'B')
    || setweight(to_tsvector('russian', description), 'C')
    ) STORED
);

CREATE TABLE IF NOT EXISTS policy_chunks (
    id SERIAL PRIMARY KEY,
    topic VARCHAR(64) NOT NULL CHECK (btrim(topic) <> ''),
    section_title VARCHAR(255) NOT NULL CHECK (btrim(section_title) <> ''),
    content TEXT NOT NULL CHECK (btrim(content) <> ''),
    embedding VECTOR(1024),
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('russian', COALESCE(section_title, '')), 'A')
        || setweight(to_tsvector('russian', COALESCE(content, '')), 'B')
    ) STORED
);

CREATE TABLE IF NOT EXISTS delivery_rates (
    id SERIAL PRIMARY KEY,
    zone VARCHAR(64) NOT NULL CHECK (btrim(zone) <> ''),
    method VARCHAR(64) NOT NULL CHECK (btrim(method) <> ''),
    cost NUMERIC(12, 2) NOT NULL CHECK (cost >= 0),
    free_from_amount NUMERIC(12, 2) CHECK (free_from_amount IS NULL OR free_from_amount > 0),
    days_min INTEGER NOT NULL CHECK (days_min >= 0),
    days_max INTEGER NOT NULL CHECK (days_max >= days_min),
    UNIQUE (zone, method)
);

CREATE TABLE IF NOT EXISTS promo_codes (
    code VARCHAR(64) PRIMARY KEY CHECK (btrim(code) <> ''),
    discount_type VARCHAR(16) NOT NULL CHECK (discount_type IN ('percent', 'fixed')),
    discount_value NUMERIC(12, 2) NOT NULL CHECK (discount_value > 0),
    min_order_amount NUMERIC(12, 2) NOT NULL CHECK (min_order_amount >= 0),
    valid_until DATE NOT NULL,
    is_active BOOLEAN NOT NULL,
    CHECK (discount_type <> 'percent' OR discount_value <= 100)
);

CREATE TABLE IF NOT EXISTS store_settings (
    key VARCHAR(64) PRIMARY KEY CHECK (btrim(key) <> ''),
    value TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_products_search_tsv ON products USING GIN (search_tsv);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_search_tsv ON policy_chunks USING GIN (search_tsv);
CREATE INDEX IF NOT EXISTS idx_products_category_id ON products (category_id);
CREATE INDEX IF NOT EXISTS idx_products_brand ON products (brand);
CREATE INDEX IF NOT EXISTS idx_products_price ON products (price);
CREATE INDEX IF NOT EXISTS idx_products_stock_qty ON products (stock_qty);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_topic ON policy_chunks (topic);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_ro') THEN
        CREATE ROLE agent_ro LOGIN PASSWORD 'agent_ro_pass';
    END IF;
END
$$;

REVOKE ALL ON SCHEMA public FROM agent_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM agent_ro;
GRANT USAGE ON SCHEMA public TO agent_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO agent_ro;