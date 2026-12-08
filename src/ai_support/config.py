from functools import lru_cache
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5433, ge=1, le=65535)
    postgres_db: str = "ai_support"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"

    agent_ro_user: str = "agent_ro"
    agent_ro_password: str = "agent_ro_pass"

    # Local embeddings
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_dim: int = Field(default=1024, gt=0)

    # LLM (OpenAI-compatible client)
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemma-4-26b-a4b-it"
    llm_api_key: str = ""

    # Limits & retries
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=4, ge=0)
    llm_retry_delay_seconds: float = Field(default=2.5, ge=0)
    agent_max_tool_calls: int = Field(default=6, ge=1)
    max_input_length: int = Field(default=1500, ge=1)

    def _build_pg_dsn(self, user: str, password: str) -> str:
        safe_user = quote_plus(user)
        safe_pass = quote_plus(password)
        return (
            f"postgresql+asyncpg://{safe_user}:{safe_pass}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def database_admin_url(self) -> str:
        return self._build_pg_dsn(self.postgres_user, self.postgres_password)

    @property
    def database_ro_url(self) -> str:
        return self._build_pg_dsn(self.agent_ro_user, self.agent_ro_password)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
