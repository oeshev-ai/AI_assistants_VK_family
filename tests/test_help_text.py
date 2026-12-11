"""Короткое приветствие и отдельная справка /help."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.bot.constants import help_text, welcome_text
from app.bot.handlers.commands import cmd_help, cmd_start, on_menu_help_button
from app.bot.handlers.register import _register_handlers
from app.bot.screens.memory import _EMPTY
from app.bot.vk_text import MAX_TEXT_SAFE
from app.infra.settings import get_settings
from app.vk.types import Chat, Message


def test_welcome_and_help_are_different_texts() -> None:
    welcome = welcome_text(search_enabled=False)
    help_body = help_text(False, False, False)
    assert welcome != help_body
    assert len(welcome) < 700
    assert len(help_body) < 4096
    assert "/cancel" in help_body
    assert "/help" not in welcome
    assert "/menu" not in welcome
    assert "Главное меню" in welcome
    assert "Главное меню" in help_body
    assert "/settings" not in welcome
    assert "/settings" not in help_body
    assert "/assistants" not in help_body
    assert "5/час" not in help_body
    assert "до 15 за раз" in help_body
    assert "одновременно до 3" in help_body
    assert "напишите „продолжи“" in help_body
    assert "Команды учить не надо" in help_body
    assert "DOCX" in help_body
    assert "сканы" in help_body
    assert "WAV, M4A, OGG, AAC, FLAC, OPUS" in help_body
    assert "MP3 этот чат не принимает" in help_body
    assert "само не остаётся" not in help_body
    assert "«Настройки» и «Помощь»" in help_body
    assert "настройки и помощь" in welcome


def test_help_omits_memory_and_search_when_disabled() -> None:
    welcome = welcome_text(search_enabled=False)
    body = help_text(False, False, False)
    assert "🧠 Память" not in body
    assert "🔎 Поиск" not in body
    assert "Выделить факты" not in body
    assert "Найди свежие новости" not in body
    assert "/remember" not in body
    assert "/memory" not in body
    assert "ищу в интернете" not in welcome
    assert "• Память:" not in body


def test_help_includes_memory_limits_from_settings() -> None:
    settings = get_settings()
    body = help_text(True, False, True)
    assert "🧠 Память" in body
    assert "Настройки → Память" in body
    assert "🧠 «Память» — факты, файлы и сводка" in body
    assert "«Запомни»" in body
    assert "«Добавить файл»" in body
    assert "«Выделить факты»" in body
    assert "Сводка" in body
    assert f"до {settings.memory_files_limit} файлов" in body
    assert f"≤{settings.memory_file_max_mb} МБ" in body
    assert f"до {settings.memory_facts_limit} активных фактов" in body
    assert "Запомни, что мой проект на Postgres" in body
    assert "/remember" not in body
    assert "/memory" not in body


def test_help_includes_search_example() -> None:
    body = help_text(False, True, False)
    welcome = welcome_text(search_enabled=True)
    assert "🔎 Поиск — ищу в интернете свежие сведения." in body
    assert "Найди свежие новости о …" in body
    assert "ищу в интернете" in welcome
    assert "🧠 Память" not in body


def test_help_hides_file_facts_button() -> None:
    body = help_text(True, False, False)
    assert "🧠 Память" in body
    assert "Выделить факты" not in body


def test_full_help_fits_max_text() -> None:
    body = help_text(True, True, True)
    assert len(body) + 200 <= MAX_TEXT_SAFE


def test_empty_memory_hint_is_button_only() -> None:
    assert "/remember" not in _EMPTY
    assert "«Запомни»" in _EMPTY


def test_help_command_is_not_wired_to_start() -> None:
    import inspect

    from app.vk.dispatcher import Dispatcher

    source = inspect.getsource(_register_handlers)
    assert 'register(cmd_help, Command("help"))' in source
    assert 'register(cmd_menu, Command("menu"))' in source
    assert 'register(cmd_start, Command("help"))' not in source
    assert 'Command("settings")' not in source
    assert 'Command("assistants")' not in source
    assert 'Command("topics")' not in source
    assert "CommandStart()" in source
    dispatcher = Dispatcher()
    _register_handlers(dispatcher)


@pytest.mark.asyncio
async def test_cmd_help_answers_help_without_new_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, Any] = {}

    async def menu(*args: object, **kwargs: object) -> str:
        sent["menu_args"] = args
        sent["ensure_topic"] = kwargs.get("ensure_topic", False)
        return "menu"

    class _Message:
        chat = SimpleNamespace(id=4)

        async def answer(self, text: str, reply_markup: object = None) -> None:
            sent["text"] = text
            sent["markup"] = reply_markup

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("MEMORY_ENABLED", raising=False)
    monkeypatch.setattr("app.bot.handlers.commands.R._menu_for", menu)
    await cmd_help(
        _Message(),  # type: ignore[arg-type]
        assistant_storage=None,  # type: ignore[arg-type]
        topic_storage=None,  # type: ignore[arg-type]
    )
    assert sent["text"] == help_text(False, False, False)
    assert sent["markup"] is None
    assert sent["ensure_topic"] is False
    assert sent["menu_args"][0] == 4


@pytest.mark.asyncio
async def test_help_button_sends_the_same_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, Any] = {}

    async def menu(*_args: object, **kwargs: object) -> str:
        sent["ensure_topic"] = kwargs.get("ensure_topic", False)
        return "menu"

    class _Message(Message):
        def __init__(self) -> None:
            super().__init__(message_id="1", chat=Chat(id=4))

        async def answer(self, text: str, reply_markup: object = None) -> None:  # type: ignore[override]
            sent["text"] = text
            sent["markup"] = reply_markup

    class _Query:
        def __init__(self) -> None:
            self.message = _Message()
            self.answered = False

        async def answer(
            self, text: str | None = None, show_alert: bool = False
        ) -> None:
            del text, show_alert
            self.answered = True

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("MEMORY_ENABLED", raising=False)
    monkeypatch.setattr("app.bot.handlers.commands.R._menu_for", menu)
    query = _Query()
    await on_menu_help_button(
        query,  # type: ignore[arg-type]
        assistant_storage=None,  # type: ignore[arg-type]
        topic_storage=None,  # type: ignore[arg-type]
    )
    assert query.answered is True
    assert sent["text"] == help_text(False, False, False)
    assert sent["markup"] is None
    assert sent["ensure_topic"] is False


@pytest.mark.asyncio
async def test_cmd_start_answers_welcome(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    async def menu(*_args: object, **kwargs: object) -> str:
        sent["ensure_topic"] = kwargs.get("ensure_topic", False)
        return "menu"

    async def reset(_state: object) -> None:
        sent["reset"] = True

    class _Message:
        chat = SimpleNamespace(id=4)

        async def answer(self, text: str, reply_markup: object = None) -> None:
            sent["text"] = text

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr("app.bot.handlers.commands.R._menu_for", menu)
    monkeypatch.setattr("app.bot.handlers.commands.R._reset_flow", reset)
    await cmd_start(
        _Message(),  # type: ignore[arg-type]
        state=None,  # type: ignore[arg-type]
        assistant_storage=None,  # type: ignore[arg-type]
        topic_storage=None,  # type: ignore[arg-type]
    )
    assert sent["text"] == welcome_text(False)
    assert sent["text"] != help_text(False, False, False)
    assert sent["ensure_topic"] is True
    assert sent["reset"] is True


def test_menu_label_matches_only_the_button_text() -> None:
    from app.bot.handlers.commands import menu_label_kind

    assert menu_label_kind("Настройки") == "settings"
    assert menu_label_kind("Помощь") == "help"
    assert menu_label_kind("Персоны [✍️ Копирайтер]") == "assistants"
    assert menu_label_kind("Темы [Общая]") == "topics"
    assert menu_label_kind("Настройки звука") is None
    assert menu_label_kind("Помощь мне выбрать") is None
    assert menu_label_kind("Темы [Общая] и ещё текст") is None


@pytest.mark.asyncio
async def test_menu_label_opens_the_screen_not_the_chat() -> None:
    from app.bot.handlers.commands import on_menu_label
    from app.bot.states import NewAssistantSG
    from app.vk.dispatcher import Dispatcher
    from app.vk.types import Chat, Message

    dispatcher = Dispatcher()
    _register_handlers(dispatcher)
    names = [handler.callback.__name__ for handler in dispatcher.message.handlers]
    assert names.index("on_menu_label") < names.index("handle_text")
    assert names.index("on_menu_label") < names.index("sg_new_assistant_name")

    menu = Message(message_id=1, chat=Chat(id=1), text="Настройки")
    chat = Message(message_id=2, chat=Chat(id=1), text="Настройки звука")
    wizard = NewAssistantSG.name.state
    for event, state, expected in (
        (menu, wizard, "on_menu_label"),
        (chat, None, "handle_text"),
    ):
        chosen = ""
        for handler in dispatcher.message.handlers:
            matched, _extra = await handler.check(event, raw_state=state)
            if matched:
                chosen = handler.callback.__name__
                break
        assert chosen == expected

    opened: list[str] = []

    async def settings(*_args: object, **_kwargs: object) -> None:
        opened.append("settings")

    import app.bot.handlers.settings as settings_mod

    # Импорт внутри хендлера, поэтому подмена на модуле настроек.
    original = settings_mod.on_menu_settings
    settings_mod.on_menu_settings = settings  # type: ignore[assignment]
    try:
        await on_menu_label(
            menu,
            assistant_storage=None,  # type: ignore[arg-type]
            topic_storage=None,  # type: ignore[arg-type]
            state=None,  # type: ignore[arg-type]
        )
    finally:
        settings_mod.on_menu_settings = original  # type: ignore[assignment]
    assert opened == ["settings"]
