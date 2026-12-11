"""Очистка не трогает явные факты, готовые файлы и свежие сироты."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.memory.cleanup import run_cleanup
from app.memory.file_storage import FakeFileStorage, NewMemoryFile
from app.memory.storage import FakeMemoryStorage, NewFact


class _Blobs:
    def __init__(self, objects: dict[str, datetime]) -> None:
        self.objects = dict(objects)
        self.deleted: list[str] = []

    async def list_prefix(self, prefix: str) -> list[tuple[str, datetime]]:
        return [
            (key, moment)
            for key, moment in self.objects.items()
            if key.startswith(prefix)
        ]

    async def delete_object(self, object_key: str) -> None:
        self.deleted.append(object_key)
        self.objects.pop(object_key, None)


def _fact(user_id: int, text: str, source: str) -> NewFact:
    return NewFact(
        user_id=user_id,
        fact=text,
        embedding=(1.0, 0.0, 0.0),
        embedding_model="baai/bge-m3",
        source_kind=source,
    )


@pytest.mark.asyncio
async def test_cleanup_keeps_explicit_and_ready_and_young_orphans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DECAY_ENABLED", "1")
    moment = {"at": datetime(2024, 1, 1, tzinfo=UTC)}
    facts = FakeMemoryStorage(dim=3, clock=lambda: moment["at"])
    files = FakeFileStorage(dim=3, clock=lambda: moment["at"])
    explicit = await facts.add(
        _fact(1, "Пользователь пьёт чай", "explicit"), facts_limit=20
    )
    dialogue = await facts.add(
        _fact(1, "Пользователь смотрит кино", "dialogue"), facts_limit=20
    )
    fresh = await facts.add(
        _fact(1, "Пользователь любит дождь", "dialogue"), facts_limit=20
    )
    await facts.replace(
        dialogue.id,
        _fact(1, "Пользователь смотрит театр", "dialogue"),
        facts_limit=20,
    )
    ready = await files.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="keep.md",
            mime="text/plain",
            size_bytes=4,
            sha256="a" * 64,
            s3_key="memory/1/keep",
            kind="text",
        )
    )
    await files.mark_processing(1, ready.id)
    await files.save_chunks(1, ready.id, [])
    failed = await files.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="bad.md",
            mime="text/plain",
            size_bytes=4,
            sha256="b" * 64,
            s3_key="memory/1/bad",
            kind="text",
        )
    )
    await files.mark_failed(1, failed.id, "parse")
    now = moment["at"] + timedelta(days=200)
    moment["at"] = now - timedelta(days=10)
    await facts.touch(1, [fresh.id])
    blobs = _Blobs(
        {
            "memory/1/keep": moment["at"],
            "memory/1/bad": moment["at"],
            "memory/orphan-old": now - timedelta(hours=48),
            "memory/orphan-new": now - timedelta(hours=2),
        }
    )
    counts = await run_cleanup(facts, files, blobs, now=now)
    assert counts["fact_decay"] >= 1
    left = await facts.list_active(1)
    texts = {item.fact for item in left}
    assert "Пользователь пьёт чай" in texts
    assert explicit.id
    assert "Пользователь смотрит кино" not in texts
    assert fresh.fact in texts or "Пользователь любит дождь" in texts
    names = {row.filename for row in await files.list_files(1)}
    assert "keep.md" in names
    assert "bad.md" not in names
    assert "memory/1/bad" in blobs.deleted
    assert "memory/orphan-old" in blobs.deleted
    assert "memory/orphan-new" not in blobs.deleted
    assert "memory/1/keep" not in blobs.deleted


@pytest.mark.asyncio
async def test_decay_disabled_deletes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DECAY_ENABLED", "0")
    moment = datetime(2020, 1, 1, tzinfo=UTC)
    facts = FakeMemoryStorage(dim=3, clock=lambda: moment)
    files = FakeFileStorage(dim=3, clock=lambda: moment)
    await facts.add(_fact(1, "Пользователь смотрит кино", "dialogue"), facts_limit=20)
    counts = await run_cleanup(
        facts,
        files,
        _Blobs({}),
        now=moment + timedelta(days=400),
    )
    assert counts == {}
    assert len(await facts.list_active(1)) == 1


@pytest.mark.asyncio
async def test_superseded_explicit_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DECAY_ENABLED", "1")
    moment = datetime(2024, 1, 1, tzinfo=UTC)
    facts = FakeMemoryStorage(dim=3, clock=lambda: moment)
    files = FakeFileStorage(dim=3, clock=lambda: moment)
    old = await facts.add(
        _fact(1, "Пользователь жил в Омске", "explicit"), facts_limit=20
    )
    await facts.replace(
        old.id,
        _fact(1, "Пользователь живёт в Томске", "explicit"),
        facts_limit=20,
    )
    dialogue = await facts.add(
        _fact(1, "Пользователь смотрит кино", "dialogue"), facts_limit=20
    )
    await facts.replace(
        dialogue.id,
        _fact(1, "Пользователь смотрит театр", "dialogue"),
        facts_limit=20,
    )
    counts = await run_cleanup(
        facts,
        files,
        None,
        now=moment + timedelta(days=200),
    )
    assert counts["superseded"] == 1
    _active, superseded = await facts.summary(1)
    assert superseded == 1
    texts = {item.fact for item in await facts.list_active(1)}
    assert texts == {"Пользователь живёт в Томске"}
