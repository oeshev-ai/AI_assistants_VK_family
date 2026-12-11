"""Экран файлов: список, удаление, «Забудь всё» вместе с объектом."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.bot.handlers.memory import on_memory_forget_yes
from app.bot.handlers.memory_files import on_memory_file_delete, on_memory_files_tab
from app.bot.screens.memory import _files_markup
from app.memory.file_storage import FakeFileStorage, NewMemoryFile
from app.memory.storage import FakeMemoryStorage, NewFact
from app.vk.types import Chat, Message, User


class _Bucket:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def delete_object(self, object_key: str) -> None:
        self.deleted.append(object_key)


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


@pytest.mark.asyncio
async def test_files_screen_lists_and_deletes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    moment = {"at": datetime(2026, 12, 4, tzinfo=UTC)}
    files = FakeFileStorage(dim=3, clock=lambda: moment["at"])
    facts = FakeMemoryStorage(dim=3)
    row = await files.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="notes.md",
            mime="text/markdown",
            size_bytes=2048,
            sha256="a" * 64,
            s3_key="memory/1/file/notes.md",
            kind="text",
        )
    )
    await files.insert_queued(
        NewMemoryFile(
            user_id=2,
            filename="secret.md",
            mime="text/markdown",
            size_bytes=10,
            sha256="b" * 64,
            s3_key="memory/2/file/secret.md",
            kind="text",
        )
    )
    text, markup = _files_markup(await files.list_files(1), 0, limit=50)
    assert "notes.md" in text
    assert "Файлов: 1/50" in text
    assert "secret.md" not in text
    assert markup.inline_keyboard[0][0].callback_data == f"mem:askfdel:0:{row.id}"
    edits: list[str] = []

    async def edit(_message: object, body: str, _markup: object) -> None:
        edits.append(body)

    monkeypatch.setattr("app.bot.handlers.memory_files.R._edit_inline", edit)
    message = _message()
    bucket = _Bucket()
    query = _Query(f"mem:fdel:0:{row.id}", 2, message)
    await on_memory_file_delete(
        query,  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
        s3_storage=bucket,  # type: ignore[arg-type]
    )
    assert query.alerts == ["Файл не найден."]
    assert bucket.deleted == []
    assert await files.get(1, row.id) is not None

    own = _Query(f"mem:fdel:0:{row.id}", 1, message)
    await on_memory_file_delete(
        own,  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
        s3_storage=bucket,  # type: ignore[arg-type]
    )
    assert bucket.deleted == ["memory/1/file/notes.md"]
    assert await files.count_for(1) == 0
    assert "Сохранённых файлов нет" in edits[-1]
    tab = _Query("mem:tab:files", 1, message)
    await on_memory_files_tab(
        tab,  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
    )
    assert "Файлов: 0/50" in edits[-1]


@pytest.mark.asyncio
async def test_forget_all_removes_files_and_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    files = FakeFileStorage(dim=3)
    facts = FakeMemoryStorage(dim=3)
    await facts.add(
        NewFact(
            user_id=1,
            fact="Пользователь любит чай",
            embedding=(1.0, 0.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="explicit",
        ),
        facts_limit=10,
    )
    await facts.add(
        NewFact(
            user_id=2,
            fact="Чужой факт",
            embedding=(0.0, 1.0, 0.0),
            embedding_model="baai/bge-m3",
            source_kind="explicit",
        ),
        facts_limit=10,
    )
    await files.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="a.txt",
            mime="text/plain",
            size_bytes=1,
            sha256="c" * 64,
            s3_key="memory/1/a.txt",
            kind="text",
        )
    )
    await files.insert_queued(
        NewMemoryFile(
            user_id=2,
            filename="b.txt",
            mime="text/plain",
            size_bytes=1,
            sha256="d" * 64,
            s3_key="memory/2/b.txt",
            kind="text",
        )
    )
    edits: list[str] = []

    async def edit(_message: object, body: str, _markup: object) -> None:
        edits.append(body)

    monkeypatch.setattr("app.bot.handlers.memory.R._edit_inline", edit)
    bucket = _Bucket()
    query = _Query("mem:forget:yes", 1, _message())
    await on_memory_forget_yes(
        query,  # type: ignore[arg-type]
        memory_store=facts,
        memory_files=files,
        s3_storage=bucket,
    )
    assert await facts.list_active(1) == []
    assert [row.fact for row in await facts.list_active(2)] == ["Чужой факт"]
    assert await files.count_for(1) == 0
    assert await files.count_for(2) == 1
    assert bucket.deleted == ["memory/1/a.txt"]
    assert "Память пуста." in edits[-1]
