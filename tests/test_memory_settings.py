"""Память выключена по умолчанию. В production без БД процесс не стартует."""

from __future__ import annotations

import pytest

from app.infra.db_url import compose_memory_db_url


def test_memory_defaults_are_off_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import get_settings

    for name in (
        "MEMORY_ENABLED",
        "MEMORY_DB_URL",
        "MEMORY_EMBEDDING_MODEL",
        "MEMORY_EMBEDDING_DIM",
        "MEMORY_EMBEDDING_UPSTREAM_ONLY",
        "MEMORY_EXTRACTOR_MODEL",
        "MEMORY_AUTO_EXTRACT",
        "MEMORY_EXTRACT_CONFIDENCE",
        "MEMORY_DEDUP_COSINE",
        "MEMORY_EXTRACT_HOURLY_LIMIT",
        "MEMORY_FACTS_LIMIT",
        "MEMORY_TOP_K",
        "MEMORY_PROMPT_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert settings.memory_enabled is False
    assert settings.memory_db_url == ""
    assert settings.memory_embedding_model == "baai/bge-m3"
    assert settings.memory_embedding_dim == 1024
    assert settings.memory_embedding_upstream_only == ()
    assert settings.memory_extractor_model == "deepseek/deepseek-v4.1-flash-1017"
    assert settings.memory_auto_extract is True
    assert settings.memory_extract_confidence == pytest.approx(0.7)
    assert settings.memory_dedup_cosine == pytest.approx(0.97)
    assert settings.memory_extract_hourly_limit == 30
    assert settings.memory_facts_limit == 200
    assert settings.memory_top_k == 8
    assert settings.memory_prompt_tokens == 600


def test_upstream_only_splits_like_polza(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv("MEMORY_EMBEDDING_UPSTREAM_ONLY", " BAAI , Other ")
    assert get_settings().memory_embedding_upstream_only == ("BAAI", "Other")


@pytest.mark.parametrize(
    ("name", "raw", "attr"),
    [
        ("MEMORY_EMBEDDING_DIM", "0", "memory_embedding_dim"),
        ("MEMORY_EMBEDDING_DIM", "4097", "memory_embedding_dim"),
        ("MEMORY_TOP_K", "51", "memory_top_k"),
        ("MEMORY_PROMPT_TOKENS", "99", "memory_prompt_tokens"),
        ("MEMORY_FACTS_LIMIT", "9", "memory_facts_limit"),
        ("MEMORY_EXTRACT_CONFIDENCE", "1.1", "memory_extract_confidence"),
        ("MEMORY_DEDUP_COSINE", "-0.1", "memory_dedup_cosine"),
        ("MEMORY_EXTRACT_HOURLY_LIMIT", "0", "memory_extract_hourly_limit"),
    ],
)
def test_memory_bounds_reject_typos(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    raw: str,
    attr: str,
) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        getattr(get_settings(), attr)


def test_production_without_db_url_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.delenv("MEMORY_DB_URL", raising=False)
    with pytest.raises(SystemExit):
        _ = get_settings().memory_db_url


def test_production_without_password_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DB_URL", compose_memory_db_url("postgres", ""))
    with pytest.raises(SystemExit):
        _ = get_settings().memory_db_url


def test_production_with_password_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import get_settings

    url = compose_memory_db_url("postgres", "p@ss")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DB_URL", url)
    assert get_settings().memory_db_url == url


def test_disabled_memory_allows_empty_url_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("MEMORY_ENABLED", "0")
    monkeypatch.delenv("MEMORY_DB_URL", raising=False)
    assert get_settings().memory_db_url == ""


def test_development_allows_enabled_memory_without_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.delenv("MEMORY_DB_URL", raising=False)
    assert get_settings().memory_enabled is True
    assert get_settings().memory_db_url == ""


def test_require_valid_settings_exits_when_production_memory_has_no_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.infra.settings import require_valid_settings

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.delenv("MEMORY_DB_URL", raising=False)
    with pytest.raises(SystemExit):
        require_valid_settings()
