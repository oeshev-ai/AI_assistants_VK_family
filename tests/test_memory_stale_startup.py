"""Стартовый sweep: processing, который пережил рестарт, становится interrupted."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.infra.scheduler import sweep_stale_memory
from app.memory.cleanup import stale_limit
from app.memory.file_storage import FakeFileStorage, NewMemoryFile


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")


@pytest.mark.asyncio
async def test_startup_sweep_interrupts_processing(enabled: None) -> None:
    start = datetime(2026, 6, 1, tzinfo=UTC)
    moment = {"at": start}
    files = FakeFileStorage(dim=3, clock=lambda: moment["at"])
    row = await files.insert_queued(
        NewMemoryFile(
            user_id=3,
            filename="stuck.md",
            mime="text/plain",
            size_bytes=4,
            sha256="a" * 64,
            s3_key="memory/3/stuck.md",
            kind="text",
        )
    )
    await files.mark_processing(3, row.id)
    later = start + stale_limit() + timedelta(seconds=5)
    counts = await sweep_stale_memory(files, now=later)
    saved = await files.get(3, row.id)
    assert saved is not None
    assert saved.status == "failed"
    assert saved.error_code == "interrupted"
    assert counts["interrupted"] == 1
