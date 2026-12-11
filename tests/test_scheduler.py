"""Расписание очистки памяти и отмена планировщика."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from app.infra.scheduler import cleanup_due, scheduler_loop, stale_due, stop_scheduler
from app.infra.settings import reset_settings_cache


def test_cleanup_runs_once_per_utc_day() -> None:
    hour = 3
    morning = datetime(2026, 6, 2, hour, 10, tzinfo=UTC)
    assert cleanup_due(morning, None, hour)
    assert not cleanup_due(morning, morning, hour)
    next_day = datetime(2026, 6, 3, hour, 0, tzinfo=UTC)
    assert cleanup_due(next_day, morning, hour)
    assert not cleanup_due(datetime(2026, 6, 2, hour + 1, tzinfo=UTC), None, hour)


def test_stale_runs_once_each_hour_on_minute_zero() -> None:
    ten = datetime(2026, 6, 2, 10, 0, tzinfo=UTC)
    assert stale_due(ten, None)
    assert not stale_due(ten, ten)
    assert not stale_due(datetime(2026, 6, 2, 10, 30, tzinfo=UTC), None)
    assert stale_due(datetime(2026, 6, 2, 11, 0, tzinfo=UTC), ten)


@pytest.mark.asyncio
async def test_scheduler_can_be_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "0")
    reset_settings_cache()
    stop = asyncio.Event()
    task = asyncio.create_task(
        scheduler_loop(stop, facts=None, files=None, blobs=None, redis=None)
    )
    await stop_scheduler(task, stop)
    assert task.done()
