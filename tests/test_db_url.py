"""MEMORY_DB_URL для Compose: спецсимволы пароля не ломают разбор."""

from __future__ import annotations

from urllib.parse import unquote, urlparse

from app.infra.db_url import compose_memory_db_url, memory_db_url_has_password


def test_empty_password_has_no_secret() -> None:
    url = compose_memory_db_url("postgres", "")
    assert url == "postgresql://postgres@postgres:5432/memory"
    assert compose_memory_db_url("  postgres  ", "") == url
    assert memory_db_url_has_password(url) is False


def test_password_is_percent_encoded_and_roundtrips() -> None:
    secret = "p@ss/w:rd #"
    url = compose_memory_db_url("postgres", secret)
    assert url == "postgresql://postgres:p%40ss%2Fw%3Ard%20%23@postgres:5432/memory"
    parsed = urlparse(url)
    assert parsed.hostname == "postgres"
    assert parsed.username == "postgres"
    assert parsed.port == 5432
    assert parsed.path == "/memory"
    assert unquote(parsed.password or "") == secret
    assert memory_db_url_has_password(url) is True


def test_custom_user_port_and_database() -> None:
    url = compose_memory_db_url(
        "db",
        "secret",
        user="mem",
        port=5433,
        database="facts",
    )
    parsed = urlparse(url)
    assert parsed.username == "mem"
    assert parsed.port == 5433
    assert parsed.path == "/facts"
    assert unquote(parsed.password or "") == "secret"
