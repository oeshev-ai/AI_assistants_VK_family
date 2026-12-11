"""Повтор «Готово» не создаёт вторую персону, если активация упала после save."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.bot.constants import _MENU_ANCHOR
from app.bot.handlers.assistants import on_asst_new_commit
from app.bot.states import NewAssistantSG
from app.storage.assistant_storage import (
    DEFAULT_ASSISTANT_ID,
    AssistantStorageError,
    InMemoryAssistantStorage,
)
from app.storage.topic_history import InMemoryTopicStorage


class _State:
    def __init__(self) -> None:
        self.current: str | None = NewAssistantSG.models.state
        self.data: dict[str, Any] = {
            "flow_name": "Алиса",
            "flow_prompt": "Ты внимательный собеседник.",
            "flow_icon": "🧓",
            _MENU_ANCHOR: "menu.1",
        }

    async def get_state(self) -> str | None:
        return self.current

    async def set_state(self, value: str | None) -> None:
        self.current = value

    async def get_data(self) -> dict[str, Any]:
        return dict(self.data)

    async def update_data(
        self, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        if isinstance(data, dict):
            self.data.update(data)
        if kwargs:
            self.data.update(kwargs)
        return dict(self.data)


def _custom_ids(profiles: list[Any]) -> list[str]:
    return [item.id for item in profiles if item.id != DEFAULT_ASSISTANT_ID]


@pytest.mark.asyncio
async def test_commit_retries_same_id_when_activation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.bot.runtime as runtime

    storage = InMemoryAssistantStorage()
    chat_id = 7
    state = _State()
    real_set = storage.set_active_assistant
    attempts = {"n": 0}

    async def flaky_set(saved_chat: int, profile_id: str) -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise AssistantStorageError("Профили персон временно недоступны.")
        await real_set(saved_chat, profile_id)

    monkeypatch.setattr(storage, "set_active_assistant", flaky_set)
    monkeypatch.setattr(runtime, "_query_message", lambda query: query.message)
    reset_flow = AsyncMock()
    monkeypatch.setattr(runtime, "_reset_flow", reset_flow)
    monkeypatch.setattr(runtime, "_cleanup_wizard_ui", AsyncMock())
    monkeypatch.setattr(runtime, "_open_settings", AsyncMock())

    class _MenuBot:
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

    menu_bot = _MenuBot()
    message = SimpleNamespace(
        chat=SimpleNamespace(id=chat_id),
        message_id=10,
        answer=AsyncMock(),
        edit_text=AsyncMock(),
        bot=menu_bot,
    )
    query = SimpleNamespace(message=message, answer=AsyncMock())
    topics = InMemoryTopicStorage()

    await on_asst_new_commit(
        query,  # type: ignore[arg-type]
        assistant_storage=storage,
        topic_storage=topics,
        state=state,  # type: ignore[arg-type]
    )
    saved = _custom_ids(await storage.list_assistants(chat_id))
    assert saved == [state.data["flow_id"]]
    assert state.current == NewAssistantSG.models.state
    active = await storage.get_active_assistant(chat_id)
    assert active is not None
    assert active.id == DEFAULT_ASSISTANT_ID
    query.answer.assert_awaited_with(
        "Профили персон временно недоступны.", show_alert=True
    )
    reset_flow.assert_not_awaited()

    await on_asst_new_commit(
        query,  # type: ignore[arg-type]
        assistant_storage=storage,
        topic_storage=topics,
        state=state,  # type: ignore[arg-type]
    )
    assert _custom_ids(await storage.list_assistants(chat_id)) == saved
    active = await storage.get_active_assistant(chat_id)
    assert active is not None
    assert active.id == saved[0]
    reset_flow.assert_awaited()
    assert menu_bot.markups
    label = menu_bot.markups[-1].inline_keyboard[0][0].text  # type: ignore[attr-defined]
    assert "Алиса" in label
