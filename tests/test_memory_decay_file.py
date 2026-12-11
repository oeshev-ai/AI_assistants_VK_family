"""Факты из файла затухают, явные остаются."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.memory.cleanup import run_cleanup
from app.memory.file_storage import FakeFileStorage
from app.memory.storage import FakeMemoryStorage, NewFact


def _fact(text: str, source: str, *, when: datetime) -> NewFact:
    del when
    return NewFact(
        user_id=1,
        fact=text,
        embedding=(1.0, 0.0, 0.0),
        embedding_model="baai/bge-m3",
        source_kind=source,
    )


@pytest.mark.asyncio
async def test_file_facts_decay_and_explicit_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DECAY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_FACT_DECAY_DAYS", "30")
    monkeypatch.setenv("MEMORY_SUPERSEDED_KEEP_DAYS", "10")
    now = datetime(2024, 6, 1, tzinfo=UTC)
    moment = {"at": now}
    facts = FakeMemoryStorage(dim=3, clock=lambda: moment["at"])
    explicit = await facts.add(
        _fact("Пользователь пьёт чай", "explicit", when=now),
        facts_limit=20,
    )
    fresh = await facts.add(
        _fact("Пользователь ведёт блог", "file", when=now),
        facts_limit=20,
    )
    moment["at"] = datetime(2024, 1, 1, tzinfo=UTC)
    stale = await facts.add(
        _fact("Пользователь пишет на Go", "file", when=moment["at"]),
        facts_limit=20,
    )
    replaced = await facts.add(
        _fact("Пользователь жил в Омске", "file", when=moment["at"]),
        facts_limit=20,
    )
    moment["at"] = now
    current = await facts.replace(
        replaced.id,
        _fact("Пользователь живёт в Казани", "file", when=now),
        facts_limit=20,
    )
    files = FakeFileStorage(dim=3)
    removed = await run_cleanup(facts, files, None, now=now)
    left = {row.fact for row in await facts.list_active(1)}
    assert "Пользователь пьёт чай" in left
    assert "Пользователь ведёт блог" in left
    assert "Пользователь живёт в Казани" in left
    assert "Пользователь пишет на Go" not in left
    assert explicit.id in {row.id for row in await facts.list_active(1)}
    assert fresh.id in {row.id for row in await facts.list_active(1)}
    assert current.id in {row.id for row in await facts.list_active(1)}
    assert stale.id not in {row.id for row in await facts.list_active(1)}
    assert removed["fact_decay"] >= 1
    assert removed["superseded"] >= 1
