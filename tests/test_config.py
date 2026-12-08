from ai_support.config import Settings


def test_settings_builds_admin_and_ro_dsns() -> None:
    s = Settings(
        _env_file=None,
        postgres_user="admin",
        postgres_password="p@ss/word",
        agent_ro_user="agent_ro",
        agent_ro_password="ro#pass",
        postgres_host="127.0.0.1",
        postgres_port=5433,
        postgres_db="shop",
    )
    assert s.database_admin_url == "postgresql+asyncpg://admin:p%40ss%2Fword@127.0.0.1:5433/shop"
    assert s.database_ro_url == "postgresql+asyncpg://agent_ro:ro%23pass@127.0.0.1:5433/shop"
    assert s.embedding_dim == 1024
    assert s.agent_ro_user != s.postgres_user
