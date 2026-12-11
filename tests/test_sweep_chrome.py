"""Уборка служебных реплик не трогает сообщение /menu."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.bot.constants import _CHROME, _MENU_ANCHOR, _SCREEN_SETTINGS
from app.bot.runtime import _sweep_chrome


class _State:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = dict(data)

    async def get_data(self) -> dict[str, Any]:
        return dict(self.data)

    async def update_data(
        self, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        if data:
            kwargs.update(data)
        self.data.update(kwargs)
        return dict(self.data)

    async def set_data(self, data: dict[str, Any]) -> None:
        self.data = dict(data)


class _Bot:
    def __init__(self) -> None:
        self.deleted: list[int] = []

    async def delete_message(self, *, chat_id: int, message_id: int) -> None:
        self.deleted.append(message_id)


def _message(bot: _Bot) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(id=3), bot=bot)


@pytest.mark.asyncio
async def test_sweep_deletes_chrome_and_keeps_menu_anchor() -> None:
    bot = _Bot()
    state = _State({_CHROME: [11, 12], _MENU_ANCHOR: 40, _SCREEN_SETTINGS: 11})
    await _sweep_chrome(
        _message(bot),  # type: ignore[arg-type]
        state,  # type: ignore[arg-type]
    )
    assert bot.deleted == [11, 12]
    assert state.data[_MENU_ANCHOR] == 40
    assert state.data[_CHROME] == []
    assert _SCREEN_SETTINGS not in state.data


@pytest.mark.asyncio
async def test_sweep_skips_menu_anchor_even_if_listed_in_chrome() -> None:
    bot = _Bot()
    state = _State({_CHROME: [11, 40], _MENU_ANCHOR: 40})
    await _sweep_chrome(
        _message(bot),  # type: ignore[arg-type]
        state,  # type: ignore[arg-type]
    )
    assert 40 not in bot.deleted
    assert 11 in bot.deleted
    assert state.data[_MENU_ANCHOR] == 40
    assert state.data[_CHROME] == []
