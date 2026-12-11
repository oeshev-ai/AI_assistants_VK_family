"""Сколько токенов уже занял ход, пока инструмент ещё не ответил.

Чтение контекста не ходит в базу. Поиск по файлам ужимает свой ответ,
чтобы вместе с уже собранным входом не вылезти за лимит хода.
"""

from __future__ import annotations

from contextvars import ContextVar

_USED: ContextVar[int] = ContextVar("memory_turn_input_tokens", default=0)


def note_turn_input_tokens(count: int) -> None:
    _USED.set(max(0, count))


def turn_input_tokens() -> int:
    return _USED.get()
