"""Экран памяти: страницы, удаление, чужой callback и выключенный флаг."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from app.bot.handlers import commands
from app.bot.handlers.memory import (
    _ASK,
    _DB,
    _DB_CHANGE,
    _DB_SAVE,
    cmd_memory,
    cmd_remember,
    memory_commands,
    on_memory_delete,
    on_memory_forget_ask,
    on_memory_forget_yes,
    on_memory_page,
    on_memory_remember,
    sg_remember_text,
)
from app.bot.handlers.memory_files import (
    _ADD_PROMPT,
    _ASK_NUMBER,
    on_memory_add_file,
    on_memory_facts_ask,
)
from app.bot.models import _reply_menu
from app.bot.screens.memory import _memory_home_markup, _memory_markup
from app.bot.screens.settings import _settings_hub_view
from app.bot.states import RememberSG
from app.memory.storage import FakeMemoryStorage, NewFact
from app.vk.fsm import FSMContext, MemoryStorage
from app.vk.types import Chat, Message, User


def _clock() -> tuple[FakeMemoryStorage, dict[str, datetime]]:
    moment = {"at": datetime(2026, 1, 1, tzinfo=UTC)}

    def now() -> datetime:
        return moment["at"]

    return FakeMemoryStorage(dim=4, clock=now), moment


async def _add(
    store: FakeMemoryStorage, moment: dict[str, datetime], user_id: int, text: str
) -> Any:
    moment["at"] = moment["at"] + timedelta(seconds=1)
    return await store.add(
        NewFact(
            user_id=user_id,
            fact=text,
            embedding=(1.0, 0.0, 0.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="explicit",
        ),
        facts_limit=200,
    )


def _message(user_id: int, text: str = "") -> Message:
    return Message(
        message_id="m1",
        chat=Chat(id=70),
        from_user=User(id=user_id),
        text=text,
    )


class _Query:
    def __init__(self, data: str, user_id: int, message: Message) -> None:
        self.data = data
        self.message = message
        self.from_user = User(id=user_id)
        self.alerts: list[str | None] = []

    async def answer(self, text: str | None = None, show_alert: bool = False) -> None:
        del show_alert
        self.alerts.append(text)


def test_memory_hidden_when_disabled() -> None:
    menu = _reply_menu("Стандартный", "Общая")
    payloads = [row[0].callback_data for row in menu.inline_keyboard]
    assert payloads == ["menu:assistants", "menu:topics", "menu:settings"]
    assert memory_commands() == []


def test_memory_button_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    menu = _reply_menu("Стандартный", "Общая")
    payloads = [row[0].callback_data for row in menu.inline_keyboard]
    assert payloads == ["menu:assistants", "menu:topics", "menu:settings"]
    profile = SimpleNamespace(name="Стандартный", icon="")
    _text, hub = _settings_hub_view(profile)  # type: ignore[arg-type]
    hub_rows = [(row[0].text, row[0].callback_data) for row in hub.inline_keyboard]
    assert hub_rows[2] == ("📚 Каталог персон", "preset:list")
    assert hub_rows[3] == ("Память", "menu:memory")
    assert hub_rows[4][0] == "🟢Готово"
    home_text, home = _memory_home_markup()
    assert home_text == "Память"
    assert [row[0].text for row in home.inline_keyboard] == [
        "Факты",
        "Файлы",
        "Сводка",
        "Назад",
    ]
    assert home.inline_keyboard[3][0].callback_data == "mem:settings"
    assert [item.command for item in memory_commands()] == ["memory", "remember"]


@pytest.mark.asyncio
async def test_remember_and_add_file_use_cancel_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_FILE_FACTS_ENABLED", "1")
    edits: list[tuple[str, object]] = []

    async def edit(_message: object, text: str, markup: object) -> None:
        edits.append((text, markup))

    monkeypatch.setattr("app.bot.handlers.memory.R._edit_inline", edit)
    monkeypatch.setattr("app.bot.handlers.memory_files.R._edit_inline", edit)
    state = FSMContext(MemoryStorage(), 70, 1)
    message = _message(1)
    await on_memory_remember(
        _Query("mem:remember", 1, message),  # type: ignore[arg-type]
        state,
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    await on_memory_add_file(
        _Query("mem:file:add", 1, message),  # type: ignore[arg-type]
        state,
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    await on_memory_facts_ask(
        _Query("mem:facts:ask:0", 1, message),  # type: ignore[arg-type]
        state,
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert "/cancel" not in _ASK
    assert "/cancel" not in _ADD_PROMPT
    assert "/cancel" not in _ASK_NUMBER
    assert [text for text, _markup in edits] == [_ASK, _ADD_PROMPT, _ASK_NUMBER]
    buttons = [
        markup.inline_keyboard[0][0]  # type: ignore[attr-defined]
        for _text, markup in edits
    ]
    assert [button.text for button in buttons] == ["Отмена", "Отмена", "Отмена"]
    assert [button.callback_data for button in buttons] == [
        "mem:remember:cancel",
        "mem:file:cancel",
        "mem:facts:cancel",
    ]


@pytest.mark.asyncio
async def test_memory_off_does_not_read_store() -> None:
    class _Boom:
        async def list_active(self, user_id: int) -> list[object]:
            del user_id
            raise AssertionError("store")

    sent: list[str] = []

    class _Msg:
        chat = Chat(id=70)
        from_user = User(id=1)
        text = "/memory"

        async def answer(self, text: str, **_kwargs: object) -> None:
            sent.append(text)

    await cmd_memory(_Msg(), SimpleNamespace(), _Boom())  # type: ignore[arg-type]
    assert sent == ["Память выключена."]


@pytest.mark.asyncio
async def test_list_is_paged_by_five(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    store, moment = _clock()
    for index in range(10):
        await _add(store, moment, 1, f"факт {index}")
    edits: list[str] = []

    async def edit(_message: object, text: str, _markup: object) -> None:
        edits.append(text)

    monkeypatch.setattr("app.bot.handlers.memory.R._edit_inline", edit)
    message = _message(1)
    facts = await store.list_active(1)
    first, markup = _memory_markup(facts, 0)
    assert "факт 9" in first
    assert "факт 0" not in first
    trash = [button.text for row in markup.inline_keyboard for button in row]
    assert trash[:4] == [f"🗑 {number}" for number in range(1, 5)]
    assert markup.inline_keyboard[1][0].callback_data == "mem:page:1"
    labels = [row[0].text for row in markup.inline_keyboard]
    assert labels[-3:] == ["Забудь всё", "Запомни", "Назад"]
    query = _Query("mem:page:1", 1, message)
    await on_memory_page(query, memory_store=store)  # type: ignore[arg-type]
    assert "факт 5" in edits[0]
    assert "факт 9" not in edits[0]
    assert "▶️" not in edits[0]


@pytest.mark.asyncio
async def test_delete_and_forget_all_keep_other_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    store, moment = _clock()
    own = await _add(store, moment, 1, "Мой факт")
    await _add(store, moment, 2, "Чужой факт")
    edits: list[str] = []

    async def edit(_message: object, text: str, _markup: object) -> None:
        edits.append(text)

    monkeypatch.setattr("app.bot.handlers.memory.R._edit_inline", edit)
    message = _message(1)
    ask = _Query("mem:forget", 1, message)
    await on_memory_forget_ask(ask, memory_store=store)  # type: ignore[arg-type]
    assert await store.list_active(1)
    assert "Удалить все сохранённые факты?" in edits[0]

    delete = _Query(f"mem:del:0:{own.id}", 1, message)
    await on_memory_delete(delete, memory_store=store)  # type: ignore[arg-type]
    assert await store.list_active(1) == []
    assert [row.fact for row in await store.list_active(2)] == ["Чужой факт"]

    await _add(store, moment, 1, "Ещё факт")
    yes = _Query("mem:forget:yes", 1, message)
    await on_memory_forget_yes(yes, memory_store=store)  # type: ignore[arg-type]
    assert await store.list_active(1) == []
    assert [row.fact for row in await store.list_active(2)] == ["Чужой факт"]
    assert "Память пуста." in edits[-1]


@pytest.mark.asyncio
async def test_foreign_callback_does_not_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    store, moment = _clock()
    secret = await _add(store, moment, 2, "Секрет")
    edits: list[str] = []

    async def edit(*_args: object, **_kwargs: object) -> None:
        edits.append("edited")

    monkeypatch.setattr("app.bot.handlers.memory.R._edit_inline", edit)
    query = _Query(f"mem:del:0:{secret.id}", 1, _message(9))
    await on_memory_delete(query, memory_store=store)  # type: ignore[arg-type]
    assert query.alerts == ["Факт не найден."]
    assert edits == []
    assert [row.fact for row in await store.list_active(2)] == ["Секрет"]


@pytest.mark.asyncio
async def test_db_down_answers_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")

    class _Down:
        async def list_active(self, user_id: int) -> list[object]:
            del user_id
            raise OSError("down")

        async def delete(self, user_id: int, fact_id: str) -> bool:
            del user_id, fact_id
            raise OSError("down")

        async def delete_all(self, user_id: int) -> int:
            del user_id
            raise OSError("down")

    sent: list[str] = []

    class _Bot:
        async def send_message(
            self,
            chat_id: int,
            text: str,
            reply_markup: object = None,
            **_kwargs: object,
        ) -> SimpleNamespace:
            del chat_id, reply_markup
            sent.append(text)
            return SimpleNamespace(message_id="out", text=text)

    message = _message(1)
    message.bot = _Bot()  # type: ignore[assignment]
    page = _Query("mem:page:0", 1, message)
    await on_memory_page(page, memory_store=_Down())  # type: ignore[arg-type]
    assert sent == [_DB]

    sent.clear()
    delete = _Query("mem:del:0:11111111-1111-1111-1111-111111111111", 1, message)
    await on_memory_delete(delete, memory_store=_Down())  # type: ignore[arg-type]
    assert sent == [_DB_CHANGE]
    assert delete.alerts == [None]

    sent.clear()
    yes = _Query("mem:forget:yes", 1, message)
    await on_memory_forget_yes(yes, memory_store=_Down())  # type: ignore[arg-type]
    assert sent == [_DB_CHANGE]

    async def boom(*_args: object, **_kwargs: object) -> str:
        raise OSError("down")

    monkeypatch.setattr("app.bot.handlers.memory.remember_explicit", boom)
    sent.clear()

    class _Msg:
        chat = Chat(id=70)
        from_user = User(id=1)
        text = "/remember Любит чай"

        async def answer(self, text: str, **_kwargs: object) -> None:
            sent.append(text)

    await cmd_remember(
        _Msg(),  # type: ignore[arg-type]
        FSMContext(MemoryStorage(), 70, 1),
        assistant=SimpleNamespace(),  # type: ignore[arg-type]
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert sent == [_DB_SAVE]


@pytest.mark.asyncio
async def test_remember_uses_explicit_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    seen: list[str] = []

    async def remember(*_args: object, **_kwargs: object) -> str:
        seen.append(str(_args[-1]))
        return "duplicate"

    async def extract(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("extractor")

    monkeypatch.setattr("app.bot.handlers.memory.remember_explicit", remember)
    monkeypatch.setattr("app.memory.extractor.extract_turn", extract)
    sent: list[str] = []

    class _Msg:
        chat = Chat(id=70)
        from_user = User(id=4)
        text = "/remember Любит чай"

        async def answer(self, text: str, **_kwargs: object) -> None:
            sent.append(text)

    state = FSMContext(MemoryStorage(), 70, 4)
    await cmd_remember(
        _Msg(),  # type: ignore[arg-type]
        state,
        assistant=SimpleNamespace(),  # type: ignore[arg-type]
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert seen == ["Любит чай"]
    assert sent == ["Уже помню"]
    assert await state.get_state() is None

    sent.clear()
    seen.clear()

    async def added(*_args: object, **_kwargs: object) -> str:
        seen.append(str(_args[-1]))
        return "added"

    monkeypatch.setattr("app.bot.handlers.memory.remember_explicit", added)
    phrase = _Msg()
    phrase.text = "Любит кофе"
    await state.set_state(RememberSG.text)
    await sg_remember_text(
        phrase,  # type: ignore[arg-type]
        state,
        assistant=SimpleNamespace(),  # type: ignore[arg-type]
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert seen == ["Любит кофе"]
    assert sent == ["Запомнила."]


@pytest.mark.asyncio
async def test_cancel_remember_returns_to_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    opened: list[int] = []

    async def fake_open(
        _message: object, _state: object, _store: object, **_kwargs: object
    ) -> bool:
        opened.append(1)
        return True

    class _Hub:
        async def cancel_chat(self, *_args: object, **_kwargs: object) -> bool:
            return False

    class _Pending:
        async def clear_user(self, _chat_id: int, _user_id: int) -> bool:
            return False

    monkeypatch.setattr(commands, "open_memory", fake_open)
    monkeypatch.setattr(commands, "get_album_hub", lambda: _Hub())
    state = FSMContext(MemoryStorage(), 70, 4)
    await state.set_state(RememberSG.text)
    await commands.cmd_cancel(
        _message(4, "/cancel"),
        state,
        assistant_storage=SimpleNamespace(),  # type: ignore[arg-type]
        topic_storage=SimpleNamespace(),  # type: ignore[arg-type]
        pending_media=_Pending(),  # type: ignore[arg-type]
        memory_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert opened == [1]
    assert await state.get_state() is None


def test_long_page_stays_under_text_limit() -> None:
    from app.bot.vk_text import MAX_TEXT_SAFE, split_max_text
    from app.memory.storage import StoredFact

    now = datetime(2026, 1, 1, tzinfo=UTC)
    facts = [
        StoredFact(
            id=f"00000000-0000-0000-0000-{index:012d}",
            user_id=1,
            fact="а" * 300,
            embedding=(1.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="explicit",
            source_ref=None,
            confidence=1.0,
            status="active",
            superseded_by=None,
            created_at=now,
            last_used_at=now,
        )
        for index in range(5)
    ]
    text, _markup = _memory_markup(facts, 0)
    assert split_max_text(text, MAX_TEXT_SAFE) == [text]
