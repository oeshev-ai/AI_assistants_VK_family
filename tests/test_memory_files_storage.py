"""Файлы памяти: изоляция, повтор sha, каскад чанков и квота."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.memory.file_storage import (
    DuplicateFile,
    FakeFileStorage,
    NewChunk,
    NewMemoryFile,
)
from app.memory.migrate import load_migrations, migration_statements


def _file(user_id: int, sha: str, *, name: str = "a.txt") -> NewMemoryFile:
    return NewMemoryFile(
        user_id=user_id,
        filename=name,
        mime="text/plain",
        size_bytes=4,
        sha256=sha,
        s3_key=f"memory/{user_id}/{sha}/{name}",
        kind="text",
    )


def _chunk(text: str, *, page: int | None = None) -> NewChunk:
    return NewChunk(
        ord=0,
        page=page,
        content=text,
        embedding=(1.0, 0.0, 0.0),
        embedding_model="baai/bge-m3",
    )


def test_files_migration_has_no_dollar_quotes() -> None:
    sql = dict(load_migrations())[2]
    statements = migration_statements(sql)
    assert len(statements) == 7
    assert all(statement.endswith(";") for statement in statements)
    joined = "\n".join(statements)
    assert "memory_files" in joined
    assert "memory_chunks" in joined
    assert "$$" not in sql


@pytest.mark.asyncio
async def test_files_are_isolated_and_sha_is_per_user() -> None:
    store = FakeFileStorage(dim=3)
    own = await store.insert_queued(_file(1, "a" * 64))
    await store.insert_queued(_file(2, "a" * 64, name="other.txt"))
    with pytest.raises(DuplicateFile):
        await store.insert_queued(_file(1, "a" * 64, name="again.txt"))
    assert [row.id for row in await store.list_files(1)] == [own.id]
    assert await store.find_sha(2, "a" * 64) is not None
    assert await store.delete(2, own.id) is None
    assert await store.get(2, own.id) is None
    assert await store.count_for(1) == 1
    assert await store.count_for(2) == 1


@pytest.mark.asyncio
async def test_delete_file_drops_chunks() -> None:
    moment = {"at": datetime(2026, 6, 1, tzinfo=UTC)}
    store = FakeFileStorage(dim=3, clock=lambda: moment["at"])
    saved = await store.insert_queued(_file(1, "b" * 64, name="notes.md"))
    await store.mark_processing(1, saved.id)
    await store.save_chunks(1, saved.id, [_chunk("заметка про чай", page=2)])
    hits = await store.vector_candidates(1, (1.0, 0.0, 0.0), limit=5)
    assert hits and hits[0].content == "заметка про чай"
    assert hits[0].page == 2
    removed = await store.delete(1, saved.id)
    assert removed is not None
    assert await store.vector_candidates(1, (1.0, 0.0, 0.0), limit=5) == []
    assert await store.text_candidates(1, "чай", limit=5) == []
    assert await store.count_for(1) == 0


@pytest.mark.asyncio
async def test_other_user_chunks_are_not_searchable() -> None:
    store = FakeFileStorage(dim=3)
    saved = await store.insert_queued(_file(2, "c" * 64))
    await store.mark_processing(2, saved.id)
    await store.save_chunks(2, saved.id, [_chunk("секретный пароль")])
    assert await store.text_candidates(1, "секретный", limit=5) == []
    assert await store.vector_candidates(1, (1.0, 0.0, 0.0), limit=5) == []
