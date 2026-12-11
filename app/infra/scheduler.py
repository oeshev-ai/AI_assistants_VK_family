"""Периодическая очистка памяти в процессе бота. Один процесс — без распределённого лока."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import structlog

from app.memory.cleanup import recover_stale_processing, run_cleanup

logger = structlog.get_logger("scheduler")

_TICK_SECONDS = 20.0


async def sweep_stale_memory(
    files: Any, *, now: datetime | None = None
) -> dict[str, int]:
    """Зависший processing (и старый queued) становится interrupted."""
    if files is None:
        return {}
    return await recover_stale_processing(files, now=now)


def cleanup_due(now: datetime, last_day: datetime | None, hour: int) -> bool:
    """Раз в сутки, в заданный час UTC. Повтор в том же дне не запускается."""
    if now.hour != hour:
        return False
    if last_day is not None and last_day.date() == now.date():
        return False
    return True


def stale_due(now: datetime, last_stamp: datetime | None) -> bool:
    """Раз в час, на нулевой минуте. В том же часе повтор не нужен."""
    if now.minute != 0:
        return False
    if last_stamp is None:
        return True
    return (last_stamp.year, last_stamp.month, last_stamp.day, last_stamp.hour) != (
        now.year,
        now.month,
        now.day,
        now.hour,
    )


async def scheduler_loop(
    stop: asyncio.Event,
    *,
    facts: Any,
    files: Any,
    blobs: Any,
    redis: Any | None,
    clock: Any | None = None,
) -> None:
    """Стартовый sweep, затем cleanup раз в сутки и stale раз в час."""
    from app.infra.settings import get_settings

    now_fn = clock or (lambda: datetime.now(UTC))
    try:
        await sweep_stale_memory(files, now=now_fn())
    except Exception:
        logger.exception("memory_stale_startup_failed")
    last_cleanup: datetime | None = None
    last_stale: datetime | None = now_fn()
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=_TICK_SECONDS)
            return
        except TimeoutError:
            pass
        now = now_fn()
        settings = get_settings()
        if settings.memory_enabled and stale_due(now, last_stale):
            last_stale = now
            try:
                await sweep_stale_memory(files, now=now)
            except Exception:
                logger.exception("memory_stale_tick_failed")
        if (
            settings.memory_enabled
            and settings.memory_decay_enabled
            and facts is not None
            and files is not None
            and cleanup_due(now, last_cleanup, settings.memory_cleanup_cron_hour)
        ):
            last_cleanup = now
            try:
                await run_cleanup(facts, files, blobs, now=now, redis=redis)
            except Exception:
                logger.exception("memory_cleanup_tick_failed")


def start_scheduler(
    *,
    facts: Any,
    files: Any,
    blobs: Any,
    redis: Any | None,
) -> tuple[asyncio.Task[None], asyncio.Event]:
    stop = asyncio.Event()
    task = asyncio.create_task(
        scheduler_loop(stop, facts=facts, files=files, blobs=blobs, redis=redis)
    )
    logger.info("scheduler_started")
    return task, stop


async def stop_scheduler(
    task: asyncio.Task[None] | None, stop: asyncio.Event | None
) -> None:
    if stop is not None:
        stop.set()
    if task is None:
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    logger.info("scheduler_stopped")
