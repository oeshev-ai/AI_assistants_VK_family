"""Имена персоны и темы остаются на кнопках, не в тексте сообщений."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.bot.persona_header import bind_persona_header
from app.storage.assistant_storage import InMemoryAssistantStorage
from app.vk.types import Bot, Chat, Message


@pytest.mark.asyncio
async def test_chrome_bot_sends_text_without_persona_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.bot.main import _REPLY_MARKUP_UNSET, _ChromeBot

    def _bucket(reply_markup: object, with_buttons: str, plain: str) -> str:
        has_buttons = (
            reply_markup is not None and reply_markup is not _REPLY_MARKUP_UNSET
        )
        return with_buttons if has_buttons else plain

    captured: dict[str, Any] = {}

    async def fake_send(
        self: Bot,
        chat_id: int,
        text: str,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        key = _bucket(reply_markup, "send", "plain_send")
        captured[key] = text
        return Message(message_id="m1", chat=Chat(id=chat_id), text=text, bot=self)

    async def fake_edit(
        self: Bot,
        text: str,
        *,
        chat_id: int,
        message_id: str | int,
        reply_markup: object = None,
    ) -> Message:
        key = _bucket(reply_markup, "edit", "plain_edit")
        captured[key] = text
        return Message(
            message_id=str(message_id), chat=Chat(id=chat_id), text=text, bot=self
        )

    async def fake_bytes(
        self: Bot,
        chat_id: int,
        *,
        kind: str,
        payload: object,
        filename: str,
        caption: str | None,
        reply_markup: object | None,
    ) -> Message:
        key = _bucket(reply_markup, "caption", "plain_caption")
        captured[key] = caption
        return Message(message_id="m2", chat=Chat(id=chat_id), bot=self)

    monkeypatch.setattr(Bot, "send_message", fake_send)
    monkeypatch.setattr(Bot, "edit_message_text", fake_edit)
    monkeypatch.setattr(Bot, "_send_bytes", fake_bytes)

    storage = InMemoryAssistantStorage()
    bind_persona_header(storage)
    bot = _ChromeBot(SimpleNamespace())
    try:
        await bot.send_message(9, "Ответ")
        await bot.edit_message_text("Статус", chat_id=9, message_id="m1")
        await bot._send_bytes(
            9,
            kind="image",
            payload=b"x",
            filename="a.jpg",
            caption=None,
            reply_markup=None,
        )
        menu = object()
        await bot.send_message(9, "Главное меню", reply_markup=menu)
        await bot.edit_message_text(
            "Настройки", chat_id=9, message_id="m1", reply_markup=menu
        )
        await bot._send_bytes(
            9,
            kind="image",
            payload=b"x",
            filename="a.jpg",
            caption="Картинка",
            reply_markup=menu,
        )
    finally:
        bind_persona_header(None)

    assert captured["send"] == "Главное меню"
    assert captured["edit"] == "Настройки"
    assert captured["caption"] == "Картинка"
    assert captured["plain_send"] == "Ответ"
    assert captured["plain_edit"] == "Статус"
    assert captured["plain_caption"] is None


@pytest.mark.asyncio
async def test_kept_reply_carries_chat_keyboard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.bot.constants import _KEEP_OUTGOING
    from app.bot.main import _ChromeBot

    captured: dict[str, Any] = {}

    async def fake_send(
        self: Bot,
        chat_id: int,
        text: str,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        captured["text"] = text
        captured["markup"] = reply_markup
        return Message(message_id="m1", chat=Chat(id=chat_id), text=text, bot=self)

    monkeypatch.setattr(Bot, "send_message", fake_send)
    storage = InMemoryAssistantStorage()
    bind_persona_header(storage)
    bot = _ChromeBot(SimpleNamespace())
    token = _KEEP_OUTGOING.set(True)
    try:
        await bot.send_message(9, "Ответ")
    finally:
        _KEEP_OUTGOING.reset(token)
        bind_persona_header(None)
    from app.bot.constants import _LAST_MENU_MESSAGE

    markup = captured["markup"]
    assert captured["text"] == "Ответ"
    assert _LAST_MENU_MESSAGE.get() == "m1"
    _LAST_MENU_MESSAGE.set(None)
    assert markup.persistent is True
    assert [row[0].callback_data for row in markup.inline_keyboard] == [
        "menu:assistants",
        "menu:topics",
        "menu:settings",
    ]
