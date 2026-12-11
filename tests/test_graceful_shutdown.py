"""Остановка ждёт уже начатую медиа-задачу, но не дольше таймаута."""

from __future__ import annotations

import asyncio

import pytest

from app.infra.job_queue import drain_media_tasks, generate_image, reset_media_semaphore
from app.infra.settings import reset_settings_cache


class _Slow:
    def __init__(self, started: asyncio.Event, release: asyncio.Event) -> None:
        self._started = started
        self._release = release

    async def generate_image(
        self,
        *,
        prompt: str,
        model: str | None,
        size: str,
        background: str | None,
    ) -> list[str]:
        del prompt, model, size, background
        self._started.set()
        await self._release.wait()
        return ["ok"]


@pytest.fixture
def media_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDIA_MAX_CONCURRENT", "2")
    monkeypatch.setenv("MEDIA_TASK_SHUTDOWN_TIMEOUT", "30")
    reset_settings_cache()
    reset_media_semaphore()


@pytest.mark.asyncio
async def test_drain_waits_for_inflight_image(media_limit: None) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    task = asyncio.create_task(
        generate_image(_Slow(started, release), "p", None, "1024x1024")
    )
    await started.wait()
    release.set()
    await drain_media_tasks(timeout=1)
    assert await task == ["ok"]


@pytest.mark.asyncio
async def test_drain_cancels_after_timeout(media_limit: None) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    task = asyncio.create_task(
        generate_image(_Slow(started, release), "p", None, "1024x1024")
    )
    await started.wait()
    await drain_media_tasks(timeout=0.05)
    with pytest.raises(asyncio.CancelledError):
        await task
