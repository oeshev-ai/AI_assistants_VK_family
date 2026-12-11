"""Ежедневная очистка. Явные факты, в том числе замещённые, и готовые файлы не удаляются.

Факты из файла затухают по тем же срокам, что факты из диалога.

Планировщик бота вызывает очистку раз в сутки. ``MEMORY_DECAY_ENABLED=0``
выключает все удаления. В лог попадают только счётчики.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol

import structlog

from app.infra.settings import get_settings
from app.memory.file_storage import FileStore
from app.memory.storage import FactStore

logger = structlog.get_logger("memory.cleanup")

_LAST_KEY = "memory:last_cleanup_at"
_ORPHAN_AGE = timedelta(hours=24)
_STALE_MARGIN = timedelta(minutes=2)
_last_cleanup_at: datetime | None = None


class _Blobs(Protocol):
    async def list_prefix(self, prefix: str) -> list[tuple[str, datetime]] | None: ...

    async def delete_object(self, object_key: str) -> None: ...


def last_cleanup_at() -> datetime | None:
    return _last_cleanup_at


async def displayed_cleanup_at(redis: object | None = None) -> datetime | None:
    """Метка из переданного Redis. Без него — штамп этого процесса."""
    getter = getattr(redis, "get", None) if redis is not None else None
    if getter is None:
        return _last_cleanup_at
    try:
        raw = await getter(_LAST_KEY)
    except Exception:
        raw = None
    if isinstance(raw, bytes):
        raw = raw.decode()
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return _last_cleanup_at
    return _last_cleanup_at


async def _remember(moment: datetime, redis: object | None) -> None:
    global _last_cleanup_at
    _last_cleanup_at = moment
    if redis is None:
        return
    setter = getattr(redis, "set", None)
    if setter is None:
        return
    try:
        await setter(_LAST_KEY, moment.isoformat())
    except Exception as exc:
        logger.warning("memory_cleanup_stamp_failed", error=type(exc).__name__)


def _aware(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment


async def run_cleanup(
    facts: FactStore,
    files: FileStore,
    blobs: _Blobs | None,
    *,
    now: datetime | None = None,
    redis: object | None = None,
) -> dict[str, int]:
    """Удаления по правилам этапа. ``MEMORY_DECAY_ENABLED=0`` ничего не стирает."""
    settings = get_settings()
    if not settings.memory_enabled or not settings.memory_decay_enabled:
        return {}
    moment = now or datetime.now(UTC)
    superseded = await facts.delete_superseded_before(
        moment - timedelta(days=settings.memory_superseded_keep_days)
    )
    dialogue = await facts.delete_stale_dialogue(
        moment - timedelta(days=settings.memory_fact_decay_days)
    )
    failed_keys = await files.delete_failed_before(
        moment - timedelta(days=settings.memory_failed_keep_days)
    )
    failed = 0
    if blobs is not None:
        for key in failed_keys:
            try:
                await blobs.delete_object(key)
                failed += 1
            except Exception as exc:
                logger.warning("memory_cleanup_s3_failed", error=type(exc).__name__)
    else:
        failed = len(failed_keys)
    orphans = await _drop_orphans(files, blobs, now=moment)
    await _remember(moment, redis)
    logger.info(
        "memory_cleanup",
        superseded=superseded,
        fact_decay=dialogue,
        failed_file=len(failed_keys),
        orphan_s3=orphans,
    )
    return {
        "superseded": superseded,
        "fact_decay": dialogue,
        "failed_file": len(failed_keys),
        "orphan_s3": orphans,
        "s3_deleted": failed,
    }


async def _drop_orphans(
    files: FileStore, blobs: _Blobs | None, *, now: datetime
) -> int:
    if blobs is None:
        return 0
    listed = await blobs.list_prefix("memory/")
    if listed is None:
        return 0
    cutoff = now - _ORPHAN_AGE
    aged = [
        key
        for key, modified in listed
        if key.startswith("memory/") and _aware(modified) < cutoff
    ]
    known = await files.s3_keys_among(aged)
    removed = 0
    for key in aged:
        if key in known:
            continue
        try:
            await blobs.delete_object(key)
        except Exception as exc:
            logger.warning("memory_cleanup_s3_failed", error=type(exc).__name__)
            continue
        removed += 1
    return removed


def stale_limit() -> timedelta:
    """Дольше живой задачи: cron не снимает ингест, который ещё идёт."""
    wait = int(get_settings().polza_total_wait_seconds)
    return timedelta(seconds=max(600, wait + 180)) + _STALE_MARGIN


def _stale_before(now: datetime) -> datetime:
    return now - stale_limit()


async def recover_stale_processing(
    files: FileStore,
    *,
    now: datetime | None = None,
) -> dict[str, int]:
    """Снимает зависший processing и старый queued: файл можно прислать снова.

    ``MEMORY_DECAY_ENABLED`` здесь ни при чём — это не затухание.
    """
    if not get_settings().memory_enabled:
        return {}
    moment = now or datetime.now(UTC)
    before = _stale_before(moment)
    interrupted = await files.fail_stale_processing(before)
    facts_failed = await files.fail_stale_facts(before)
    counts = {"interrupted": interrupted, "facts_failed": facts_failed}
    logger.info("memory_stale_recovered", **counts)
    return counts
