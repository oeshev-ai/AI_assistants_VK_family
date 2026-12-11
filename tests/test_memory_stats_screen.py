"""Сводка: счётчики своего пользователя и ни одного текста факта."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.bot.handlers.memory_files import on_memory_stats_tab
from app.bot.screens.memory import _stats_markup
from app.memory.file_storage import FakeFileStorage, NewMemoryFile
from app.memory.storage import FakeMemoryStorage, NewFact
from app.vk.types import Chat, Message, User


class _Query:
    def __init__(self, user_id: int, message: object) -> None:
        self.data = "mem:tab:stats"
        self.from_user = User(id=user_id)
        self.message = message
        self.answers: list[str | None] = []

    async def answer(self, text: str | None = None, show_alert: bool = False) -> None:
        del show_alert
        self.answers.append(text)


def test_stats_text_has_counts_without_fact_text() -> None:
    text, markup = _stats_markup(
        active=2,
        superseded=1,
        files_by_status={"ready": 3, "failed": 1},
        size_bytes=2048,
        chunks=9,
        cleaned="ещё не было",
    )
    assert "активные 2" in text
    assert "замещённые 1" in text
    assert "готово 3" in text
    assert "ошибка 1" in text
    assert "Фрагменты: 9" in text
    assert "секретный факт" not in text
    assert markup.inline_keyboard[0][0].text == "Назад"
    assert markup.inline_keyboard[0][0].callback_data == "mem:home"


@pytest.mark.asyncio
async def test_stats_screen_is_scoped_to_the_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    moment = datetime(2024, 5, 1, tzinfo=UTC)
    facts = FakeMemoryStorage(dim=3, clock=lambda: moment)
    files = FakeFileStorage(dim=3, clock=lambda: moment)
    await facts.add(
        NewFact(
            user_id=1,
            fact="секретный факт пользователя",
            embedding=(1.0, 0.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="explicit",
        ),
        facts_limit=20,
    )
    await facts.add(
        NewFact(
            user_id=2,
            fact="чужой факт",
            embedding=(1.0, 0.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="explicit",
        ),
        facts_limit=20,
    )
    await files.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="own.md",
            mime="text/plain",
            size_bytes=10,
            sha256="e" * 64,
            s3_key="memory/1/own",
            kind="text",
        )
    )
    await files.insert_queued(
        NewMemoryFile(
            user_id=2,
            filename="other.md",
            mime="text/plain",
            size_bytes=99,
            sha256="f" * 64,
            s3_key="memory/2/other",
            kind="text",
        )
    )
    edits: list[str] = []

    async def edit(_message: object, text: str, _markup: object) -> None:
        edits.append(text)

    monkeypatch.setattr("app.bot.handlers.memory_files.R._edit_inline", edit)
    monkeypatch.setattr(
        "app.bot.handlers.memory_files.R._query_message",
        lambda _query: Message(
            message_id="m",
            chat=Chat(id=1),
            from_user=User(id=9),
            text="",
        ),
    )
    await on_memory_stats_tab(
        _Query(1, object()), memory_store=facts, memory_files=files
    )
    assert edits
    assert "секретный факт" not in edits[0]
    assert "чужой факт" not in edits[0]
    assert "активные 1" in edits[0]
    assert "other.md" not in edits[0]
