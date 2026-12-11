"""Доставка «Сохранено» после сохранения файла. Источник статуса — строка в Postgres.

Пока задача ``queued`` или ``processing``, сообщение не шлём.
Бот помнит chat_id у себя: в таблице файлов его нет.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic

import structlog

from app.memory.cleanup import stale_limit
from app.memory.file_errors import failure_text
from app.memory.file_storage import current_file_store

logger = structlog.get_logger("memory.notices")


@dataclass(slots=True)
class _Pending:
    chat_id: int
    user_id: int
    file_id: str
    queued_at: float


_pending: list[_Pending] = []
_facts_pending: list[_Pending] = []


def reset_notices() -> None:
    _pending.clear()
    _facts_pending.clear()


def watch_ingest(chat_id: int, user_id: int, file_id: str) -> None:
    _pending.append(
        _Pending(
            chat_id=chat_id,
            user_id=user_id,
            file_id=file_id,
            queued_at=monotonic(),
        )
    )


def watch_file_facts(chat_id: int, user_id: int, file_id: str) -> None:
    _facts_pending.append(
        _Pending(
            chat_id=chat_id,
            user_id=user_id,
            file_id=file_id,
            queued_at=monotonic(),
        )
    )


def _expired(item: _Pending) -> bool:
    return monotonic() - item.queued_at >= stale_limit().total_seconds()


async def deliver_ingest_notices(bot: object) -> None:
    store = current_file_store()
    if store is None:
        return
    still: list[_Pending] = []
    for item in list(_pending):
        if _expired(item):
            logger.info("memory_notice_expired", file_id=item.file_id)
            continue
        try:
            row = await store.get(item.user_id, item.file_id)
        except Exception as exc:
            logger.warning("memory_notice_read_failed", error=type(exc).__name__)
            still.append(item)
            continue
        if row is None or row.status in {"queued", "processing"}:
            still.append(item)
            continue
        if row.status == "ready":
            text = f"Сохранено: {row.chunks_count} фрагментов"
        else:
            text = f"Не удалось сохранить файл: {failure_text(row.error_code)}"
        try:
            await bot.send_message(item.chat_id, text)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("memory_notice_send_failed", error=type(exc).__name__)
            still.append(item)
            continue
        logger.info(
            "memory_notice_sent",
            file_id=item.file_id,
            status=row.status,
        )
    _pending[:] = still
    await _deliver_fact_notices(bot, store)


async def _deliver_fact_notices(bot: object, store: object) -> None:
    from app.memory.file_facts import facts_notice

    still: list[_Pending] = []
    for item in list(_facts_pending):
        if _expired(item):
            logger.info("memory_notice_expired", file_id=item.file_id)
            continue
        try:
            row = await store.get(item.user_id, item.file_id)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("memory_notice_read_failed", error=type(exc).__name__)
            still.append(item)
            continue
        if row is None:
            continue
        state = str(getattr(row, "facts_status", "none"))
        if state in {"none", "queued", "processing"}:
            still.append(item)
            continue
        text = facts_notice(
            str(row.filename),
            status="done" if state == "done" else "failed",
            added=int(getattr(row, "facts_count", 0)),
        )
        try:
            await bot.send_message(item.chat_id, text)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("memory_notice_send_failed", error=type(exc).__name__)
            still.append(item)
            continue
        logger.info(
            "memory_file_facts_notice_sent",
            file_id=item.file_id,
            status=state,
        )
    _facts_pending[:] = still


async def ingest_notice_loop(
    bot: object,
    *,
    stop: asyncio.Event | None = None,
    interval: float = 20.0,
) -> None:
    stopper = stop or asyncio.Event()
    while not stopper.is_set():
        try:
            await deliver_ingest_notices(bot)
        except Exception:
            logger.exception("memory_notice_tick_failed")
        try:
            await asyncio.wait_for(stopper.wait(), timeout=interval)
        except TimeoutError:
            continue
