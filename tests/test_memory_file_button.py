"""Кнопка сохранения: владелец, срок токена, повтор файла."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.bot.handlers.memory_files import accept_memory_photos
from app.bot.states import MemoryFileSG
from app.memory.file_storage import FakeFileStorage, NewMemoryFile, bind_file_store
from app.memory.save_flow import accept_save
from app.memory.save_offer import put_offer, reset_offers
from app.vk.fsm import FSMContext, MemoryStorage
from app.vk.types import Chat, File, Message, User


class _Bucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def upload_bytes(
        self, *, object_key: str, data: bytes, content_type: str
    ) -> None:
        del content_type
        self.objects[object_key] = data

    async def upload_file(
        self, *, object_key: str, file_path: str, content_type: str
    ) -> None:
        del content_type
        self.objects[object_key] = Path(file_path).read_bytes()

    async def download_file(
        self,
        object_key: str,
        destination: Path,
        *,
        max_bytes: int | None = None,
    ) -> None:
        del max_bytes
        destination.write_bytes(self.objects[object_key])

    async def delete_object(self, object_key: str) -> None:
        self.deleted.append(object_key)
        self.objects.pop(object_key, None)


def _message(user_id: int) -> Message:
    return Message(
        message_id="m1",
        chat=Chat(id=70),
        from_user=User(id=user_id),
        text="",
    )


@pytest.fixture(autouse=True)
def _clean() -> None:
    reset_offers()
    bind_file_store(None)
    yield
    reset_offers()
    bind_file_store(None)


@pytest.mark.asyncio
async def test_foreign_callback_and_expired_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    store = FakeFileStorage(dim=3)
    bucket = _Bucket()
    offer = put_offer(
        user_id=1,
        chat_id=70,
        filename="notes.md",
        mime="text/markdown",
        kind="text",
        size_bytes=5,
        data=b"hello",
        now=1_000.0,
    )
    foreign = await accept_save(
        offer.token,
        2,
        storage=bucket,
        store=store,
        now=1_001.0,
    )
    assert foreign == "Сохранить этот файл не получилось."
    assert bucket.objects == {}
    expired = await accept_save(
        offer.token,
        1,
        storage=bucket,
        store=store,
        now=1_000.0 + 15 * 60 + 1,
    )
    assert "устарела" in expired


@pytest.mark.asyncio
async def test_duplicate_file_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    data = "уже есть".encode()
    digest = hashlib.sha256(data).hexdigest()
    store = FakeFileStorage(dim=3)
    await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="notes.md",
            mime="text/markdown",
            size_bytes=len(data),
            sha256=digest,
            s3_key="memory/1/old/notes.md",
            kind="text",
        )
    )
    offer = put_offer(
        user_id=1,
        chat_id=70,
        filename="notes.md",
        mime="text/markdown",
        kind="text",
        size_bytes=len(data),
        data=data,
    )
    text = await accept_save(offer.token, 1, storage=_Bucket(), store=store)
    assert text == "Уже сохранён"
    assert await store.count_for(1) == 1


@pytest.mark.asyncio
async def test_failed_file_can_be_saved_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    data = b"same-photo"
    digest = hashlib.sha256(data).hexdigest()
    store = FakeFileStorage(dim=3)
    failed = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="photo.jpg",
            mime="image/jpeg",
            size_bytes=len(data),
            sha256=digest,
            s3_key="memory/1/old/photo.jpg",
            kind="vision",
        )
    )
    await store.mark_failed(1, failed.id, "vision_empty")

    class _Client:
        pass

    monkeypatch.setattr("app.llm.assist_ai.AssistAIClient", _Client)

    async def _hold(**_kwargs: object) -> dict[str, str]:
        return {"status": "ready"}

    monkeypatch.setattr("app.infra.job_queue.ingest_file", _hold)
    bucket = _Bucket()
    offer = put_offer(
        user_id=1,
        chat_id=70,
        filename="photo.jpg",
        mime="image/jpeg",
        kind="vision",
        size_bytes=len(data),
        data=data,
    )
    text = await accept_save(
        offer.token, 1, storage=bucket, store=store, assistant=_Client()
    )
    assert text != "Уже сохранён"
    assert await store.get(1, failed.id) is None
    assert "memory/1/old/photo.jpg" in bucket.deleted
    rows = await store.list_files(1)
    assert len(rows) == 1
    assert rows[0].status == "queued"


@pytest.mark.asyncio
async def test_save_callback_uses_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    from app.bot.handlers.memory_files import on_memory_save

    offer = put_offer(
        user_id=5,
        chat_id=70,
        filename="notes.md",
        mime="text/markdown",
        kind="text",
        size_bytes=4,
        data=b"text",
    )
    sent: list[str] = []

    class _Query:
        data = f"mem:save:{offer.token}"
        message = _message(9)
        from_user = User(id=9)

        async def answer(
            self, text: str | None = None, show_alert: bool = False
        ) -> None:
            del text, show_alert

    async def answer(text: str, **_kwargs: object) -> None:
        sent.append(text)

    _Query.message.answer = answer  # type: ignore[method-assign]
    await on_memory_save(
        _Query(), memory_files=FakeFileStorage(dim=3), s3_storage=_Bucket()
    )  # type: ignore[arg-type]
    assert sent == ["Сохранить этот файл не получилось."]


@pytest.mark.asyncio
async def test_save_callback_tells_user_before_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    from app.bot.handlers.memory_files import on_memory_save
    from app.memory.save_flow import SAVING_PROGRESS

    offer = put_offer(
        user_id=5,
        chat_id=70,
        filename="notes.md",
        mime="text/markdown",
        kind="text",
        size_bytes=4,
        data=b"text",
    )
    order: list[str] = []

    class _SlowBucket(_Bucket):
        async def upload_bytes(
            self, *, object_key: str, data: bytes, content_type: str
        ) -> None:
            order.append("upload")
            await super().upload_bytes(
                object_key=object_key, data=data, content_type=content_type
            )

    class _Client:
        pass

    monkeypatch.setattr("app.llm.assist_ai.AssistAIClient", _Client)

    async def queued(**_kwargs: object) -> dict[str, str]:
        order.append("ingest")
        return {"status": "failed", "error_code": "db"}

    monkeypatch.setattr("app.infra.job_queue.ingest_file", queued)

    class _Query:
        data = f"mem:save:{offer.token}"
        message = _message(5)
        from_user = User(id=5)

        async def answer(
            self, text: str | None = None, show_alert: bool = False
        ) -> None:
            del text, show_alert

    async def answer(text: str, **_kwargs: object) -> None:
        order.append(text)

    _Query.message.answer = answer  # type: ignore[method-assign]
    await on_memory_save(
        _Query(),  # type: ignore[arg-type]
        assistant=_Client(),  # type: ignore[arg-type]
        memory_files=FakeFileStorage(dim=3),
        s3_storage=_SlowBucket(),
    )
    assert order[0] == SAVING_PROGRESS
    assert order.index("upload") > 0
    assert order.index("ingest") > order.index("upload")


@pytest.mark.asyncio
async def test_saved_photo_stops_waiting_for_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = FSMContext(MemoryStorage(), 70, 1)
    await state.set_state(MemoryFileSG.upload)

    async def download(*_args: object, **_kwargs: object) -> bytes:
        return b"jpeg"

    async def saved(*_args: object, **_kwargs: object) -> str:
        return "Сохранено: 1 фрагментов"

    opened: list[int] = []

    async def files_screen(*_args: object, **_kwargs: object) -> None:
        opened.append(1)

    monkeypatch.setattr("app.bot.upload_flow.download_attachment", download)
    monkeypatch.setattr("app.bot.handlers.memory_files.accept_save", saved)
    monkeypatch.setattr("app.bot.handlers.memory_files.open_files", files_screen)
    sent: list[str] = []

    async def answer(text: str, **_kwargs: object) -> None:
        sent.append(text)

    message = Message(
        message_id="u1",
        chat=Chat(id=70),
        from_user=User(id=1),
        photo=[
            File("https://example/p.jpg", file_name="p.jpg", mime_type="image/jpeg")
        ],
    )
    message.bot = object()  # type: ignore[assignment]
    message.answer = answer  # type: ignore[method-assign]
    await accept_memory_photos(
        message,
        state,
        None,
        object(),
        FakeFileStorage(dim=3),
    )
    assert await state.get_state() is None
    assert opened == [1]
    assert sent == ["Сохранено: 1 фрагментов"]


@pytest.mark.asyncio
async def test_failed_memory_upload_leaves_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.llm.vision import VisionError

    state = FSMContext(MemoryStorage(), 70, 1)
    await state.set_state(MemoryFileSG.upload)
    seen: dict[str, object] = {}

    async def download(*_args: object, **kwargs: object) -> bytes:
        seen["max_bytes"] = kwargs.get("max_bytes")
        raise VisionError("Файл слишком большой. Максимум — 50 МБ.")

    opened: list[int] = []

    async def files_screen(*_args: object, **_kwargs: object) -> None:
        opened.append(1)

    monkeypatch.setattr("app.bot.upload_flow.download_attachment", download)
    monkeypatch.setattr("app.bot.handlers.memory_files.open_files", files_screen)
    sent: list[str] = []

    async def answer(text: str, **_kwargs: object) -> None:
        sent.append(text)

    from app.bot.handlers.memory_files import accept_memory_upload

    message = Message(
        message_id="u2",
        chat=Chat(id=70),
        from_user=User(id=1),
        document=File(
            "https://example/doc.pdf",
            file_name="doc.pdf",
            mime_type="application/pdf",
            file_size=30 * 1024 * 1024,
        ),
    )
    message.bot = object()  # type: ignore[assignment]
    message.answer = answer  # type: ignore[method-assign]
    await accept_memory_upload(
        message,
        state,
        None,
        object(),
        FakeFileStorage(dim=3),
    )
    assert seen["max_bytes"] == 50 * 1024 * 1024
    assert sent == ["Файл слишком большой. Максимум — 50 МБ."]
    assert await state.get_state() is None
    assert opened == [1]
