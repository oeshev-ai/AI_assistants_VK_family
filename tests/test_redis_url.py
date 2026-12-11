"""REDIS_URL для Compose: спецсимволы пароля не ломают разбор."""

from __future__ import annotations

from urllib.parse import unquote, urlparse

from app.infra.redis_url import compose_redis_url


def test_empty_password_has_no_userinfo() -> None:
    assert compose_redis_url("redis", "") == "redis://redis:6379/0"
    assert compose_redis_url("  redis  ", "") == "redis://redis:6379/0"


def test_password_is_percent_encoded_and_roundtrips() -> None:
    secret = "p@ss/w:rd #"
    url = compose_redis_url("redis", secret)
    assert url == "redis://:p%40ss%2Fw%3Ard%20%23@redis:6379/0"
    parsed = urlparse(url)
    assert parsed.hostname == "redis"
    assert unquote(parsed.password or "") == secret
