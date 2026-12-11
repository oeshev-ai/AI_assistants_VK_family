"""Меню /menu одно: повтор заменяет прежнее сообщение и не висит после каждого ответа."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.bot.constants import (
    _CHROME_BUCKET,
    _MENU_ANCHOR,
    _MENU_BODY,
    _MENU_STALE,
    _SCREEN_MEMORY,
    _SCREEN_SETTINGS,
)
from app.bot.models import _reply_menu
from app.bot.runtime import (
    _apply_reply_menu,
    _CleanChat,
    _drop_menu_anchor,
    _upsert_screen,
)
from app.bot.states import MemoryFileSG, RememberSG
from app.vk.fsm import FSMContext, MemoryStorage
from app.vk.types import (
    Chat,
    File,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)


class _State:
    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self.data = dict(data or {})

    async def get_data(self) -> dict[str, Any]:
        return dict(self.data)

    async def update_data(
        self, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        if data:
            kwargs.update(data)
        self.data.update(kwargs)
        return dict(self.data)


class _Bot:
    def __init__(self) -> None:
        self.deleted: list[object] = []
        self.sent = 0
        self.edits: list[tuple[object, str]] = []
        self.markup_edits: list[tuple[object, object]] = []

    async def delete_message(self, *, chat_id: int, message_id: object) -> None:
        self.deleted.append(message_id)

    async def edit_message_text(
        self,
        text: str,
        *,
        chat_id: int,
        message_id: object,
        reply_markup: object = None,
    ) -> None:
        self.edits.append((message_id, text))

    async def edit_message_reply_markup(
        self,
        *,
        chat_id: int,
        message_id: object,
        reply_markup: object = None,
    ) -> None:
        del chat_id
        self.markup_edits.append((message_id, reply_markup))

    async def send_message(
        self, chat_id: int, text: str, reply_markup: object = None, **_kwargs: object
    ) -> SimpleNamespace:
        self.sent += 1
        return SimpleNamespace(
            message_id=f"menu.{self.sent}",
            chat=SimpleNamespace(id=chat_id),
            text=text,
            reply_markup=reply_markup,
        )


def _menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Персоны [A]", callback_data="menu:assistants")]
        ]
    )


def _message(bot: _Bot) -> SimpleNamespace:
    async def answer(text: str, reply_markup: object = None, **_kwargs: object):
        return await bot.send_message(7, text, reply_markup=reply_markup)

    return SimpleNamespace(chat=SimpleNamespace(id=7), bot=bot, answer=answer)


@pytest.mark.asyncio
async def test_apply_reply_menu_updates_keyboard_in_place() -> None:
    bot = _Bot()
    state = _State({_MENU_ANCHOR: "old.1", _MENU_STALE: ["old.2"]})
    menu = _menu()
    await _apply_reply_menu(_message(bot), menu, state)  # type: ignore[arg-type]
    assert state.data[_MENU_ANCHOR] == "old.1"
    assert bot.markup_edits == [("old.1", menu)]
    assert bot.sent == 0
    assert bot.deleted == []


@pytest.mark.asyncio
async def test_keyboard_edit_uses_the_visible_message() -> None:
    from app.bot.ui_chrome import _try_edit_chat_keyboard

    history = {
        "items": [
            {
                "from_id": 4,
                "conversation_message_id": 31,
                "text": "выбери",
            },
            {
                "from_id": -1,
                "conversation_message_id": 12,
                "text": "Ответ",
            },
            {
                "from_id": -1,
                "conversation_message_id": 30,
                "text": "Настройки",
            },
        ]
    }

    class _HistoryBot(_Bot):
        def __init__(self) -> None:
            super().__init__()

            async def call(method: str, **_params: object) -> dict[str, object]:
                assert method == "messages.getHistory"
                return history

            self.client = SimpleNamespace(group_id=1, call=call)

    bot = _HistoryBot()
    state = _State({_MENU_ANCHOR: "old.1"})
    menu = _menu()
    edited = await _try_edit_chat_keyboard(_message(bot), menu, state)  # type: ignore[arg-type]
    assert edited is True
    assert bot.markup_edits == [(12, menu)]
    assert state.data[_MENU_ANCHOR] == 12


@pytest.mark.asyncio
async def test_cached_menu_body_skips_history() -> None:
    from app.bot.ui_chrome import _try_edit_chat_keyboard

    class _Quiet(_Bot):
        def __init__(self) -> None:
            super().__init__()

            async def call(*_args: object, **_kwargs: object) -> None:
                raise AssertionError("history")

            self.client = SimpleNamespace(group_id=1, call=call)
            self.snapshot: object = None

        async def edit_message_reply_markup(
            self,
            *,
            chat_id: int,
            message_id: object,
            reply_markup: object = None,
            snapshot: object = None,
        ) -> None:
            del chat_id
            self.markup_edits.append((message_id, reply_markup))
            self.snapshot = snapshot

    bot = _Quiet()
    state = _State({_MENU_ANCHOR: 12, _MENU_BODY: {"text": "Ответ", "attachment": ""}})
    menu = _menu()
    edited = await _try_edit_chat_keyboard(_message(bot), menu, state)  # type: ignore[arg-type]
    assert edited is True
    assert bot.markup_edits == [(12, menu)]
    assert bot.snapshot == {"text": "Ответ", "attachment": ""}


@pytest.mark.asyncio
async def test_keyboard_edit_keeps_the_message_text() -> None:
    from app.vk.types import Bot

    seen: list[dict[str, Any]] = []

    class _Client:
        group_id = 9

        async def call(self, method: str, **_params: object) -> dict[str, object]:
            assert method == "messages.getByConversationMessageId"
            return {
                "items": [
                    {
                        "conversation_message_id": 15,
                        "from_id": -9,
                        "text": "Ответ персоны",
                        "attachments": [
                            {
                                "type": "doc",
                                "doc": {"owner_id": -9, "id": 3, "access_key": "k"},
                            }
                        ],
                    }
                ]
            }

        async def edit_message(
            self, peer_id: int, cmid: int, body: dict[str, Any]
        ) -> None:
            del peer_id, cmid
            seen.append(body)

    bot = Bot(_Client())  # type: ignore[arg-type]
    await bot.edit_message_reply_markup(chat_id=4, message_id=15, reply_markup=_menu())
    assert seen[0]["text"] == "Ответ персоны"
    assert seen[0]["attachment"] == "doc-9_3_k"
    assert "Персоны [A]" in seen[0]["keyboard"]


@pytest.mark.asyncio
async def test_apply_reply_menu_sends_when_nothing_to_edit() -> None:
    bot = _Bot()
    state = _State()
    await _apply_reply_menu(_message(bot), _menu(), state)  # type: ignore[arg-type]
    assert state.data[_MENU_ANCHOR] == "menu.1"
    assert bot.sent == 1


@pytest.mark.asyncio
async def test_drop_menu_anchor_clears_current_menu() -> None:
    bot = _Bot()
    state = _State({_MENU_ANCHOR: "menu.9", _MENU_STALE: ["menu.8"]})
    await _drop_menu_anchor(_message(bot), state)  # type: ignore[arg-type]
    assert state.data[_MENU_ANCHOR] is None
    assert state.data[_MENU_STALE] == []
    assert bot.deleted == ["menu.9", "menu.8"]


def _fsm() -> FSMContext:
    return FSMContext(MemoryStorage(), chat_id=7, user_id=1)


@pytest.mark.asyncio
async def test_message_clears_the_previous_menu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def drop(*_args: object) -> None:
        calls.append("drop")

    async def pin(*_args: object) -> None:
        calls.append("pin")

    monkeypatch.setattr("app.bot.ui_chrome._drop_menu_anchor", drop)
    monkeypatch.setattr("app.bot.ui_chrome._apply_reply_menu", pin)

    async def boom(_event: object, _data: dict[str, Any]) -> None:
        raise RuntimeError("network")

    message = Message(message_id="user.1", chat=Chat(id=7), text="привет")
    with pytest.raises(RuntimeError, match="network"):
        await _CleanChat()(boom, message, {"state": _fsm()})
    assert calls == []


@pytest.mark.asyncio
async def test_reply_does_not_pin_the_menu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def drop(*_args: object) -> None:
        calls.append("drop")

    async def pin(*_args: object) -> None:
        calls.append("pin")

    monkeypatch.setattr("app.bot.ui_chrome._drop_menu_anchor", drop)
    monkeypatch.setattr("app.bot.ui_chrome._apply_reply_menu", pin)

    async def ok(_event: object, _data: dict[str, Any]) -> None:
        return None

    message = Message(message_id="user.1", chat=Chat(id=7), text="привет")
    await _CleanChat()(ok, message, {"state": _fsm()})
    assert calls == []


@pytest.mark.asyncio
async def test_kept_keyboard_message_becomes_the_anchor() -> None:
    from app.bot.constants import _LAST_MENU_MESSAGE

    state = _fsm()

    async def ok(_event: object, _data: dict[str, Any]) -> None:
        _LAST_MENU_MESSAGE.set(42)

    message = Message(message_id="user.1", chat=Chat(id=7), text="привет")
    await _CleanChat()(ok, message, {"state": state})
    assert (await state.get_data())[_MENU_ANCHOR] == 42


def test_reply_menu_has_personas_topics_and_settings() -> None:
    menu = _reply_menu("Стандартный", "Общая")
    assert menu.inline_keyboard[0][0].text.startswith("Персоны [")
    assert menu.inline_keyboard[1][0].text.startswith("Темы [")
    last = [(button.text, button.callback_data) for button in menu.inline_keyboard[2]]
    assert last == [("Настройки", "menu:settings"), ("Помощь", "menu:help")]
    assert menu.persistent is True


def _screen_markup() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Модель", callback_data="set:model")]
        ]
    )


@pytest.mark.asyncio
async def test_upsert_screen_leaves_the_chat_keyboard() -> None:
    bot = _Bot()
    state = _State({_MENU_ANCHOR: "menu.9", _MENU_STALE: ["menu.8"]})
    bucket: list[object] = []
    token = _CHROME_BUCKET.set(bucket)  # type: ignore[arg-type]
    try:
        await _upsert_screen(
            _message(bot),  # type: ignore[arg-type]
            state,  # type: ignore[arg-type]
            _SCREEN_SETTINGS,
            "Настройки",
            _screen_markup(),
        )
    finally:
        _CHROME_BUCKET.reset(token)
    assert bot.edits == []
    assert bot.sent == 1
    assert bot.deleted == []
    assert state.data[_MENU_ANCHOR] == "menu.9"
    assert state.data[_SCREEN_SETTINGS] == "menu.1"
    assert bucket == []


@pytest.mark.asyncio
async def test_upsert_screen_answers_when_no_message_to_edit() -> None:
    bot = _Bot()
    state = _State()
    await _upsert_screen(
        _message(bot),  # type: ignore[arg-type]
        state,  # type: ignore[arg-type]
        _SCREEN_SETTINGS,
        "Настройки",
        _screen_markup(),
    )
    assert bot.edits == []
    assert bot.sent == 1
    assert state.data[_SCREEN_SETTINGS] == "menu.1"


@pytest.mark.asyncio
async def test_upsert_screen_replaces_the_pressed_screen() -> None:
    bot = _Bot()
    state = _State({_SCREEN_SETTINGS: "settings.1"})
    message = _message(bot)
    message.message_id = "settings.1"
    await _upsert_screen(
        message,  # type: ignore[arg-type]
        state,  # type: ignore[arg-type]
        _SCREEN_MEMORY,
        "Память",
        _screen_markup(),
    )
    assert bot.edits == [("settings.1", "Память")]
    assert bot.sent == 0
    assert state.data[_SCREEN_MEMORY] == "settings.1"
    assert state.data[_SCREEN_SETTINGS] == "settings.1"


@pytest.mark.asyncio
async def test_add_file_lets_a_photo_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def noop(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.bot.ui_chrome._drop_menu_anchor", noop)
    monkeypatch.setattr("app.bot.ui_chrome._sweep_chrome", noop)
    state = _fsm()
    await state.set_state(MemoryFileSG.upload)
    seen: list[str] = []

    async def ok(_event: object, _data: dict[str, Any]) -> None:
        seen.append("ok")

    photo = Message(
        message_id="user.2",
        chat=Chat(id=7),
        photo=[File("https://example/photo.jpg", mime_type="image/jpeg")],
    )
    await _CleanChat()(ok, photo, {"state": state})
    assert seen == ["ok"]

    await state.set_state(RememberSG.text)
    sent: list[str] = []

    async def answer(text: str, **_kwargs: object) -> None:
        sent.append(text)

    photo.answer = answer  # type: ignore[method-assign]
    await _CleanChat()(ok, photo, {"state": state})
    assert seen == ["ok"]
    assert sent[0].startswith("Сначала завершите текущий шаг")
