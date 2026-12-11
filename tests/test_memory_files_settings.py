"""Диапазоны настроек файлов памяти."""

from __future__ import annotations

import pytest


def test_file_memory_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import get_settings

    for name in (
        "MEMORY_FILE_MAX_MB",
        "MEMORY_FILES_LIMIT",
        "MEMORY_INGEST_HOURLY_LIMIT",
        "MEMORY_INGEST_MAX_CONCURRENT",
        "MEMORY_CHUNK_TOKENS",
        "MEMORY_CHUNK_OVERLAP",
        "MEMORY_MAX_CHUNKS_PER_FILE",
        "MEMORY_SEARCH_TOP_K",
        "MEMORY_SEARCH_MIN_SCORE",
        "MEMORY_SEARCH_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert settings.memory_file_max_mb == 50
    assert settings.memory_files_limit == 50
    assert settings.memory_ingest_hourly_limit == 10
    assert settings.memory_ingest_max_concurrent == 2
    assert settings.memory_chunk_tokens == 600
    assert settings.memory_chunk_overlap == 100
    assert settings.memory_max_chunks_per_file == 400
    assert settings.memory_search_top_k == 6
    assert settings.memory_search_min_score == pytest.approx(0.01)
    assert settings.memory_search_max_tokens == 3000


def test_memory_file_max_mb_accepts_upload_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv("MEMORY_FILE_MAX_MB", "512")
    assert get_settings().memory_file_max_mb == 512


@pytest.mark.parametrize(
    ("name", "raw", "attr"),
    [
        ("MEMORY_FILE_MAX_MB", "0", "memory_file_max_mb"),
        ("MEMORY_FILE_MAX_MB", "513", "memory_file_max_mb"),
        ("MEMORY_FILES_LIMIT", "0", "memory_files_limit"),
        ("MEMORY_INGEST_MAX_CONCURRENT", "0", "memory_ingest_max_concurrent"),
        ("MEMORY_SEARCH_TOP_K", "51", "memory_search_top_k"),
        ("MEMORY_SEARCH_MIN_SCORE", "1.5", "memory_search_min_score"),
        ("MEMORY_SEARCH_MAX_TOKENS", "10", "memory_search_max_tokens"),
        ("MEMORY_CHUNK_OVERLAP", "600", "memory_chunk_overlap"),
    ],
)
def test_file_memory_bounds_reject(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    raw: str,
    attr: str,
) -> None:
    from app.infra.settings import get_settings

    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError):
        getattr(get_settings(), attr)
