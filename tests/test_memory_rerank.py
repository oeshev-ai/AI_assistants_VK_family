"""Reranker переставляет валидный JSON и оставляет RRF, если ответ битый."""

from __future__ import annotations

import asyncio

import pytest

from app.memory.file_storage import StoredChunk
from app.memory.rerank import parse_scores, rerank_chunks


def _chunk(name: str, text: str) -> StoredChunk:
    return StoredChunk(name, "f", 1, 0, None, text, name)


class _Model:
    def __init__(self, content: str, *, delay: float = 0) -> None:
        self.content = content
        self.delay = delay

    def get_provider(self, name: str) -> object:
        del name
        return type("P", (), {"id": "polza", "cost_multiplier": 1.0})()

    config = type("C", (), {"rub_per_usd": 100.0})()

    async def post_json(
        self, path: str, payload: dict[str, object], *, provider: object
    ) -> dict[str, object]:
        del path, payload, provider
        if self.delay:
            await asyncio.sleep(self.delay)
        return {"choices": [{"message": {"content": self.content}}], "usage": {}}


def test_parse_scores_rejects_duplicates_and_ranges() -> None:
    assert parse_scores('{"scores":[{"i":1,"score":0.2},{"i":2,"score":0.9}]}', 2) == [
        0.2,
        0.9,
    ]
    assert (
        parse_scores('{"scores":[{"i":1,"score":0.2},{"i":1,"score":0.9}]}', 2) is None
    )
    assert parse_scores('{"scores":[{"i":3,"score":0.2}]}', 1) is None
    assert parse_scores("не json", 1) is None


@pytest.mark.asyncio
async def test_valid_json_reorders_and_broken_json_keeps_rrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_RERANK_ENABLED", "1")
    chunks = [_chunk("a.md", "первый"), _chunk("b.md", "второй")]
    ranked = await rerank_chunks(
        _Model('{"scores":[{"i":1,"score":0.1},{"i":2,"score":0.9}]}'),
        "запрос",
        chunks,
        user_id=1,
    )
    assert [item.filename for item in ranked] == ["b.md", "a.md"]
    same = await rerank_chunks(_Model("сломанный"), "запрос", chunks, user_id=1)
    assert [item.filename for item in same] == ["a.md", "b.md"]


@pytest.mark.asyncio
async def test_timeout_keeps_rrf_order() -> None:
    chunks = [_chunk("a.md", "первый"), _chunk("b.md", "второй")]
    timed = await rerank_chunks(
        _Model("{}", delay=1),
        "запрос",
        chunks,
        user_id=1,
        timeout=0.01,
    )
    assert [item.filename for item in timed] == ["a.md", "b.md"]
