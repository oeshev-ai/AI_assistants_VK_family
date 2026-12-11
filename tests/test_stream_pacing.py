"""Правки стрима реже лимита VK, индикатор typing не гаснет."""

from __future__ import annotations

import asyncio

import pytest

from app.bot import runtime as R
from app.bot import text_delivery
from app.bot.constants import STREAM_TYPING_INTERVAL
from app.infra.settings import get_settings


def test_stream_pacing_stays_under_vk_edit_limit() -> None:
    assert 1.5 <= get_settings().stream_edit_interval <= 2.5
    assert STREAM_TYPING_INTERVAL == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_typing_repeats_until_the_turn_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(text_delivery, "STREAM_TYPING_INTERVAL", 0.05)
    actions: list[tuple[int, str]] = []

    class _Bot:
        async def send_chat_action(self, *, chat_id: int, action: str) -> None:
            actions.append((chat_id, action))

    async with R._typing_while(_Bot(), 7):  # type: ignore[arg-type]
        await asyncio.sleep(0.12)

    assert [action for _chat, action in actions].count("typing") >= 2
    assert {chat for chat, _action in actions} == {7}
    sent = len(actions)
    await asyncio.sleep(0.08)
    assert len(actions) == sent
