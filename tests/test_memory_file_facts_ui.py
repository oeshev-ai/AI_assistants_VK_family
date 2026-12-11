"""Кнопка «Выделить факты»: guard, чужой callback, уведомление."""

from __future__ import annotations

import pytest

from app.bot.handlers.memory_files import on_memory_file_facts
from app.bot.screens.memory import _files_markup, _memory_markup
from app.memory.file_facts import request_file_facts
from app.memory.file_storage import (
    FakeFileStorage,
    NewChunk,
    NewMemoryFile,
    bind_file_store,
)
from app.memory.notices import deliver_ingest_notices, reset_notices, watch_file_facts
from app.memory.storage import FakeMemoryStorage, NewFact
from app.vk.types import Chat, Message, User


class _Query:
    def __init__(self, data: str, user_id: int, message: Message) -> None:
        self.data = data
        self.message = message
        self.from_user = User(id=user_id)
        self.alerts: list[str | None] = []

    async def answer(self, text: str | None = None, show_alert: bool = False) -> None:
        del show_alert
        self.alerts.append(text)


def _message() -> Message:
    sent: list[str] = []
    message = Message(
        message_id="m1",
        chat=Chat(id=70),
        from_user=User(id=1),
        text="",
    )

    async def answer(text: str, **_kwargs: object) -> None:
        sent.append(text)

    message.answer = answer  # type: ignore[method-assign]
    message.sent = sent  # type: ignore[attr-defined]
    return message


async def _ready(store: FakeFileStorage, user_id: int = 1) -> str:
    row = await store.insert_queued(
        NewMemoryFile(
            user_id=user_id,
            filename="brief.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            size_bytes=8,
            sha256=f"{user_id:064x}"[-64:],
            s3_key=f"memory/{user_id}/brief.docx",
            kind="docx",
        )
    )
    await store.mark_processing(user_id, row.id)
    await store.save_chunks(
        user_id,
        row.id,
        [
            NewChunk(
                ord=0,
                page=None,
                content="текст",
                embedding=(1.0, 0.0, 0.0),
                embedding_model="baai/bge-m3",
            )
        ],
    )
    return row.id


@pytest.mark.asyncio
async def test_button_guard_and_foreign_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_FILE_FACTS_ENABLED", "1")
    monkeypatch.setenv("MEMORY_EMBEDDING_DIM", "3")
    files = FakeFileStorage(dim=3)
    facts = FakeMemoryStorage(dim=3)
    file_id = await _ready(files)
    text, markup = _files_markup(await files.list_files(1), 0, limit=50)
    assert "brief.docx" in text
    labels = [button.text for row in markup.inline_keyboard for button in row]
    assert "Выделить факты" in labels
    assert "Добавить файл" in labels
    assert markup.inline_keyboard[0][0].callback_data == f"mem:askfdel:0:{file_id}"
    assert markup.inline_keyboard[0][0].text == "🗑 1"

    def _background(**_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.memory.file_facts._start_background", _background)
    message = _message()
    own = _Query(f"mem:facts:{file_id}", 1, message)
    await on_memory_file_facts(
        own,  # type: ignore[arg-type]
        assistant=object(),  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
    )
    assert message.sent[-1] == "Выделяю факты…"  # type: ignore[attr-defined]
    row = await files.get(1, file_id)
    assert row is not None and row.facts_status == "queued"

    again = _Query(f"mem:facts:{file_id}", 1, message)
    await on_memory_file_facts(
        again,  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
    )
    assert message.sent[-1] == "Факты уже выделяются."  # type: ignore[attr-defined]

    other = _Query(f"mem:facts:{file_id}", 2, message)
    await on_memory_file_facts(
        other,  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
    )
    assert message.sent[-1] == "Файл не найден."  # type: ignore[attr-defined]
    assert (await files.get(1, file_id)).facts_status == "queued"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_hourly_limit_and_notice_and_source_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_FILE_FACTS_ENABLED", "1")
    monkeypatch.setenv("MEMORY_FILE_FACTS_HOURLY_LIMIT", "1")
    monkeypatch.setenv("MEMORY_EMBEDDING_DIM", "3")
    files = FakeFileStorage(dim=3)
    facts = FakeMemoryStorage(dim=3)
    file_id = await _ready(files, 909)

    def _background(**_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.memory.file_facts._start_background", _background)
    first = await request_file_facts(
        909, file_id, files=files, facts=facts, assistant=object(), chat_id=70
    )
    assert first == "Выделяю факты…"
    second = await request_file_facts(
        909, file_id, files=files, facts=facts, assistant=None, chat_id=70
    )
    assert second == "Слишком много выделений за час."

    await files.finish_facts(909, file_id, status="done", count=2)
    reset_notices()
    bind_file_store(files)
    watch_file_facts(70, 909, file_id)

    class _Bot:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send_message(self, chat_id: int, text: str) -> None:
            del chat_id
            self.sent.append(text)

    bot = _Bot()
    try:
        await deliver_ingest_notices(bot)
    finally:
        reset_notices()
        bind_file_store(None)
    assert bot.sent == ["Выделено 2 фактов из «brief.docx»"]

    fact = await facts.add(
        NewFact(
            user_id=909,
            fact="Пользователь ведёт блог",
            embedding=(1.0, 0.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="file",
            source_ref=file_id,
        ),
        facts_limit=20,
    )
    body, _markup = _memory_markup([fact], 0)
    assert "📄 из файла" in body
    assert "Пользователь ведёт блог" in body


@pytest.mark.asyncio
async def test_facts_button_hidden_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_FILE_FACTS_ENABLED", "0")
    files = FakeFileStorage(dim=3)
    file_id = await _ready(files)
    _text, markup = _files_markup(await files.list_files(1), 0, limit=50)
    labels = [button.text for row in markup.inline_keyboard for button in row]
    assert "Выделить факты" not in labels
    message = _message()
    query = _Query(f"mem:facts:{file_id}", 1, message)
    await on_memory_file_facts(
        query,  # type: ignore[arg-type]
        memory_store=FakeMemoryStorage(dim=3),
        memory_files=files,
    )
    assert message.sent[-1] == "Выделение фактов выключено."  # type: ignore[attr-defined]
    assert (await files.get(1, file_id)).facts_status == "none"  # type: ignore[union-attr]
