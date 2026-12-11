"""Смена персоны или темы обновляет кнопки и не пишет имена в чат."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.bot.constants import _MENU_ANCHOR
from app.bot.handlers.assistants import on_asst_use
from app.bot.handlers.topics import on_topic_use
from app.bot.selection_notice import send_active_selection
from app.storage.assistant_storage import (
    InMemoryAssistantStorage,
    default_assistant_profile,
)
from app.storage.topic_history import InMemoryTopicStorage
from app.vk.types import Chat, Message


class _State:
    def __init__(self) -> None:
        self.data: dict[str, object] = {_MENU_ANCHOR: "menu.1"}

    async def get_data(self) -> dict[str, object]:
        return dict(self.data)

    async def update_data(self, payload: dict[str, object]) -> None:
        self.data.update(payload)


class _Bot:
    def __init__(self) -> None:
        self.markups: list[object] = []

    async def edit_message_reply_markup(
        self,
        *,
        chat_id: int,
        message_id: str | int,
        reply_markup: object | None = None,
    ) -> None:
        del chat_id, message_id
        self.markups.append(reply_markup)


def _profile(storage_id: str = "coder"):
    return default_assistant_profile().model_copy(
        update={"id": storage_id, "name": "Сеньор", "icon": "🧑‍💻"}
    )


@pytest.mark.asyncio
async def test_switch_updates_keyboard_without_a_chat_line() -> None:
    storage = InMemoryAssistantStorage()
    topics = InMemoryTopicStorage()
    await storage.save_assistant(3, _profile())
    await storage.set_active_assistant(3, "coder")
    topic_id = await topics.create_topic(3, "coder", "General")
    await topics.set_active_topic(3, "coder", topic_id)
    bot = _Bot()
    sent: list[str] = []

    async def answer(text: str, reply_markup: object = None, **_kwargs: object) -> None:
        del reply_markup
        sent.append(text)

    message = Message(message_id="screen.1", chat=Chat(id=3), bot=bot)  # type: ignore[arg-type]
    message.answer = answer  # type: ignore[method-assign]
    await send_active_selection(message, storage, topics, "coder", _State())
    assert sent == []
    assert bot.markups
    labels = [row[0].text for row in bot.markups[0].inline_keyboard]  # type: ignore[attr-defined]
    assert labels[0].startswith("Персоны [")
    assert "Сеньор" in labels[0]
    assert labels[1].startswith("Темы [")
    assert "Общая" in labels[1]


@pytest.mark.asyncio
async def test_switch_without_anchor_does_not_post_main_menu() -> None:
    storage = InMemoryAssistantStorage()
    topics = InMemoryTopicStorage()
    await storage.save_assistant(3, _profile())
    await storage.set_active_assistant(3, "coder")
    bot = _Bot()
    sent: list[str] = []

    async def answer(text: str, reply_markup: object = None, **_kwargs: object) -> None:
        del reply_markup
        sent.append(text)

    message = Message(message_id="screen.1", chat=Chat(id=3), bot=bot)  # type: ignore[arg-type]
    message.answer = answer  # type: ignore[method-assign]
    state = _State()
    state.data = {}
    await send_active_selection(message, storage, topics, "coder", state)
    assert sent == []
    assert bot.markups == []


@pytest.mark.asyncio
async def test_persona_choice_does_not_announce_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.bot.runtime as runtime

    storage = InMemoryAssistantStorage()
    topics = InMemoryTopicStorage()
    await storage.save_assistant(4, _profile())
    topic_id = await topics.create_topic(4, "coder", "Работа")
    await topics.set_active_topic(4, "coder", topic_id)
    sent: list[str] = []

    async def answer(text: str, reply_markup: object = None, **_kwargs: object) -> None:
        del reply_markup
        sent.append(text)

    bot = _Bot()
    message = SimpleNamespace(chat=SimpleNamespace(id=4), answer=answer, bot=bot)
    monkeypatch.setattr(runtime, "_query_message", lambda _query: message)
    monkeypatch.setattr(runtime, "_close_screen", AsyncMock())
    query = SimpleNamespace(data="asst:use:coder", answer=AsyncMock())
    await on_asst_use(
        query,  # type: ignore[arg-type]
        assistant_storage=storage,
        topic_storage=topics,
        state=_State(),  # type: ignore[arg-type]
    )
    assert sent == []
    assert bot.markups


@pytest.mark.asyncio
async def test_topic_choice_does_not_announce_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.bot.runtime as runtime

    storage = InMemoryAssistantStorage()
    topics = InMemoryTopicStorage()
    await storage.save_assistant(5, _profile())
    await storage.set_active_assistant(5, "coder")
    topic_id = await topics.create_topic(5, "coder", "Работа")
    sent: list[str] = []

    async def answer(text: str, reply_markup: object = None, **_kwargs: object) -> None:
        del reply_markup
        sent.append(text)

    bot = _Bot()
    message = SimpleNamespace(chat=SimpleNamespace(id=5), answer=answer, bot=bot)
    monkeypatch.setattr(runtime, "_query_message", lambda _query: message)
    monkeypatch.setattr(runtime, "_close_screen", AsyncMock())
    monkeypatch.setattr(
        runtime, "_persona_id_for_query", AsyncMock(return_value="coder")
    )
    query = SimpleNamespace(data=f"topic:use:coder:{topic_id}", answer=AsyncMock())
    await on_topic_use(
        query,  # type: ignore[arg-type]
        topic_storage=topics,
        assistant_storage=storage,
        state=_State(),  # type: ignore[arg-type]
    )
    assert await topics.get_active_topic(5, "coder") == topic_id
    assert sent == []
    assert bot.markups
