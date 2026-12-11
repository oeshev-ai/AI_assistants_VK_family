"""Сборка MEMORY_DB_URL для Compose: пароль percent-encoding."""

from __future__ import annotations

from urllib.parse import quote, urlparse


def compose_memory_db_url(
    host: str,
    password: str,
    *,
    user: str = "postgres",
    port: int = 5432,
    database: str = "memory",
) -> str:
    """``postgresql://user:encoded@host:port/db``.

    Пустой пароль не добавляет секрет в userinfo. В production при включённой
    памяти такой URL всё равно отклоняет ``Settings.memory_db_url``.
    """
    target = (host or "postgres").strip() or "postgres"
    db_user = quote((user or "postgres").strip() or "postgres", safe="")
    db_name = quote((database or "memory").strip() or "memory", safe="")
    secret = password or ""
    if secret:
        encoded = quote(secret, safe="")
        return f"postgresql://{db_user}:{encoded}@{target}:{port}/{db_name}"
    return f"postgresql://{db_user}@{target}:{port}/{db_name}"


def memory_db_url_has_password(url: str) -> bool:
    """Непустой пароль в userinfo. Сам URL наружу не возвращается."""
    if not url:
        return False
    return bool(urlparse(url).password)
