"""Фоновое извлечение после ответа. Ход чата его не ждёт.

Сильная ссылка на задачу живёт в наборе, пока колбэк её не отпустит.
Больше четырёх сразу не ставим: лишние пропускаются.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import structlog

from app.infra.settings import get_settings
from app.llm.assist_ai import AssistAIClient
from app.memory.extractor import extract_turn, recent_dialogue
from app.memory.storage import FactStore

logger = structlog.get_logger("memory.extract_jobs")

_TASKS: set[asyncio.Task[None]] = set()
_MAX_IN_FLIGHT = 4
_in_flight = 0
_store: FactStore | None = None


def bind_fact_store(store: FactStore | None) -> None:
    """Пул памяти для фона. ``None`` — извлекать нечего."""
    global _store
    _store = store


def current_fact_store() -> FactStore | None:
    return _store


def schedule_turn_extract(
    assistant: AssistAIClient,
    user_id: int,
    messages: Sequence[dict[str, Any]],
    answer: str,
) -> None:
    settings = get_settings()
    store = _store
    if store is None or not settings.memory_enabled or not settings.memory_auto_extract:
        return
    dialogue = recent_dialogue(messages, answer)
    if not dialogue:
        return
    global _in_flight
    if _in_flight >= _MAX_IN_FLIGHT:
        logger.info("memory_extract", status="limited")
        return
    _in_flight += 1
    task = asyncio.create_task(_run(store, assistant, user_id, dialogue))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


async def drain_memory_extract() -> None:
    """Отменяет фон до закрытия пула, чтобы не писать в закрытую БД."""
    tasks = set(_TASKS)
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def _run(
    store: FactStore,
    assistant: AssistAIClient,
    user_id: int,
    dialogue: list[tuple[str, str]],
) -> None:
    global _in_flight
    try:
        await extract_turn(store, assistant, user_id, dialogue)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("memory_extract_failed", error=type(exc).__name__)
    finally:
        _in_flight -= 1
