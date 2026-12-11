"""Зависший processing и старый queued становятся interrupted."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.memory.cleanup import recover_stale_processing, stale_limit
from app.memory.file_errors import failure_text
from app.memory.file_storage import FakeFileStorage, NewMemoryFile, bind_file_store
from app.memory.notices import deliver_ingest_notices, reset_notices, watch_ingest


def _store(moment: dict[str, datetime]) -> FakeFileStorage:
    return FakeFileStorage(dim=3, clock=lambda: moment["at"])


def _new(name: str, digest: str) -> NewMemoryFile:
    return NewMemoryFile(
        user_id=1,
        filename=name,
        mime="text/plain",
        size_bytes=4,
        sha256=digest,
        s3_key=f"memory/1/{name}",
        kind="text",
    )


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DECAY_ENABLED", "0")


def _later(start: datetime) -> datetime:
    return start + stale_limit() + timedelta(seconds=1)


@pytest.mark.asyncio
async def test_young_processing_stays(enabled: None) -> None:
    start = datetime(2026, 6, 1, tzinfo=UTC)
    moment = {"at": start}
    files = _store(moment)
    row = await files.insert_queued(_new("live.md", "a" * 64))
    await files.mark_processing(1, row.id)
    counts = await recover_stale_processing(files, now=start + timedelta(seconds=30))
    assert (await files.get(1, row.id)).status == "processing"
    assert counts["interrupted"] == 0


@pytest.mark.asyncio
async def test_old_processing_becomes_interrupted(enabled: None) -> None:
    start = datetime(2026, 6, 1, tzinfo=UTC)
    moment = {"at": start}
    files = _store(moment)
    row = await files.insert_queued(_new("dead.md", "b" * 64))
    await files.mark_processing(1, row.id)
    counts = await recover_stale_processing(files, now=_later(start))
    saved = await files.get(1, row.id)
    assert saved is not None
    assert saved.status == "failed"
    assert saved.error_code == "interrupted"
    assert failure_text("interrupted") == "обработка прервалась"
    assert counts["interrupted"] == 1


@pytest.mark.asyncio
async def test_old_queued_becomes_interrupted(enabled: None) -> None:
    start = datetime(2026, 6, 1, tzinfo=UTC)
    moment = {"at": start}
    files = _store(moment)
    row = await files.insert_queued(_new("wait.md", "c" * 64))
    counts = await recover_stale_processing(files, now=_later(start))
    saved = await files.get(1, row.id)
    assert saved is not None
    assert saved.status == "failed"
    assert saved.error_code == "interrupted"
    assert counts["interrupted"] == 1


@pytest.mark.asyncio
async def test_stale_facts_fail(enabled: None) -> None:
    start = datetime(2026, 6, 1, tzinfo=UTC)
    moment = {"at": start}
    files = _store(moment)
    processing = await files.insert_queued(_new("facts.md", "e" * 64))
    await files.mark_processing(1, processing.id)
    await files.save_chunks(1, processing.id, [])
    assert await files.claim_facts(1, processing.id)
    await files.mark_facts_processing(1, processing.id)
    counts = await recover_stale_processing(files, now=_later(start))
    done = await files.get(1, processing.id)
    assert done is not None
    assert done.status == "ready"
    assert done.facts_status == "failed"
    assert counts["facts_failed"] >= 1


@pytest.mark.asyncio
async def test_notice_expires_without_a_message(
    enabled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_notices()
    bind_file_store(FakeFileStorage())
    clock = {"now": 0.0}
    monkeypatch.setattr("app.memory.notices.monotonic", lambda: clock["now"])
    watch_ingest(7, 1, "file-1")
    clock["now"] = stale_limit().total_seconds() + 1
    bot = SimpleNamespace(send_message=AsyncMock())
    try:
        await deliver_ingest_notices(bot)
    finally:
        reset_notices()
        bind_file_store(None)
    bot.send_message.assert_not_called()
    from app.memory import notices

    assert notices._pending == []
