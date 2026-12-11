"""Текущий пользователь хода. Инструменты и лимиты читают его без учёта денег."""

from __future__ import annotations

from contextvars import ContextVar

_request_user: ContextVar[int | None] = ContextVar("request_user_id", default=None)


def bind_request_user(user_id: int | None) -> None:
    """Запоминает владельца текущего хода. ``None`` снимает привязку."""
    _request_user.set(user_id)


def current_request_user() -> int | None:
    """Пользователь хода или ``None``, если ход ещё не привязан."""
    return _request_user.get()
