"""Порог 0.01 пропускает одиночный векторный хит. Рендер не останавливается на крупном чанке."""

from __future__ import annotations

import pytest

from app.memory.file_storage import (
    FakeFileStorage,
    NewChunk,
    NewMemoryFile,
    StoredChunk,
)
from app.memory.search import render_hits, rrf_merge, search_files


class _Embed:
    async def embed(
        self, texts: list[str], *, user_id: int | None = None
    ) -> tuple[tuple[float, ...], ...]:
        del texts, user_id
        return ((1.0, 0.0, 0.0),)


async def _ready(store: FakeFileStorage, text: str) -> None:
    row = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="заметка.md",
            mime="text/plain",
            size_bytes=len(text),
            sha256="b" * 64,
            s3_key="memory/1/file/заметка.md",
            kind="text",
        )
    )
    await store.mark_processing(1, row.id)
    await store.save_chunks(
        1,
        row.id,
        [
            NewChunk(
                ord=0,
                page=None,
                content=text,
                embedding=(1.0, 0.0, 0.0),
                embedding_model="baai/bge-m3",
            )
        ],
    )


def test_vector_only_rank_passes_default_threshold() -> None:
    from app.infra.settings import get_settings

    score = rrf_merge(["only-vector"], []).pop()[1]
    assert score == pytest.approx(1 / 61)
    assert score >= get_settings().memory_search_min_score


@pytest.mark.asyncio
async def test_search_keeps_vector_only_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_SEARCH_MIN_SCORE", raising=False)
    store = FakeFileStorage(dim=3)
    await _ready(store, "квантовый отчёт")
    text = await search_files(store, _Embed(), 1, "zzzzzzzz")
    assert "заметка.md" in text


def test_render_continues_after_an_oversized_chunk() -> None:
    hits = [
        StoredChunk("1", "f", 1, 0, None, "x" * 2000, "big.md"),
        StoredChunk("2", "f", 1, 1, None, "малый\n[не метка]", "small.md"),
    ]
    text, count = render_hits(
        hits,
        max_tokens=80,
        chars_per_token=2.5,
        turn_tokens_used=0,
        turn_limit=64000,
    )
    assert "small.md" in text
    assert "big.md" not in text
    assert count == 1
    assert text.count("\n[") == 2
