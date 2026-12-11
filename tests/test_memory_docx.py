"""DOCX: абзацы и таблицы, сигнатура ZIP, ингест и кнопка сохранения."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from app.bot.handlers.media import handle_document
from app.bot.screens.memory import save_offer_markup
from app.memory.file_storage import FakeFileStorage, NewMemoryFile, bind_file_store
from app.memory.ingest import run_ingest
from app.memory.parse import docx_signature_matches, docx_text, is_docx_document
from app.memory.save_flow import accept_save
from app.memory.save_offer import offer_file_message, put_offer, reset_offers


def _docx_bytes() -> bytes:
    from docx import Document

    document = Document()
    document.add_paragraph("Абзац один")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Город"
    table.rows[0].cells[1].text = "Казань"
    document.add_paragraph("Абзац два")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _zip_without_document() -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("word/other.xml", "<x/>")
    return buffer.getvalue()


def test_docx_text_keeps_paragraphs_and_table_rows(tmp_path: Path) -> None:
    path = tmp_path / "notes.docx"
    path.write_bytes(_docx_bytes())
    text = docx_text(path)
    assert text.index("Абзац один") < text.index("Город | Казань")
    assert text.index("Город | Казань") < text.index("Абзац два")


def test_docx_signature_accepts_only_word_document() -> None:
    assert is_docx_document(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "notes.bin",
    )
    assert is_docx_document("application/octet-stream", "notes.docx")
    assert not is_docx_document("text/plain", "notes.txt")
    payload = _docx_bytes()
    assert payload.startswith(b"PK\x03\x04")
    assert docx_signature_matches(payload) is True
    assert docx_signature_matches(b"not a zip") is False
    assert docx_signature_matches(_zip_without_document()) is False


class _Disk:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    async def download_file(
        self,
        object_key: str,
        destination: Path,
        *,
        max_bytes: int | None = None,
    ) -> None:
        del object_key, max_bytes
        destination.write_bytes(self.payload)


class _Embed:
    async def embed(
        self, texts: list[str], *, user_id: int | None = None
    ) -> tuple[tuple[float, ...], ...]:
        del user_id
        return tuple((1.0, 0.0, 0.0) for _text in texts)


class _Bucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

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
        self.objects.pop(object_key, None)


@pytest.mark.asyncio
async def test_docx_ingest_is_searchable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_CHUNK_TOKENS", "200")
    monkeypatch.setenv("MEMORY_CHUNK_OVERLAP", "0")
    store = FakeFileStorage(dim=3)
    row = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="notes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            size_bytes=20,
            sha256="d" * 64,
            s3_key="memory/1/notes.docx",
            kind="docx",
        )
    )
    status = await run_ingest(
        store=store,
        storage=_Disk(_docx_bytes()),
        embedder=_Embed(),
        file_id=row.id,
        user_id=1,
        s3_key="memory/1/notes.docx",
        kind="docx",
        filename="notes.docx",
    )
    assert status == "ready"
    ready = await store.get(1, row.id)
    assert ready is not None and ready.chunks_count >= 1
    hits = await store.text_candidates(1, "Казань", limit=5)
    assert hits and "Казань" in hits[0].content
    assert hits[0].page is None


@pytest.mark.asyncio
async def test_docx_button_and_bad_signature_never_queues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    store = FakeFileStorage(dim=3)
    bind_file_store(store)
    markups: list[object] = []

    async def send(text: str, **kwargs: object) -> None:
        del text
        markups.append(kwargs.get("reply_markup"))

    try:
        offered = await offer_file_message(
            send,
            user_id=1,
            chat_id=70,
            filename="notes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            kind="docx",
            data=_docx_bytes(),
            markup_for=save_offer_markup,
        )
        assert offered is True
        button = markups[0].inline_keyboard[0][0]  # type: ignore[attr-defined]
        assert str(button.callback_data).startswith("mem:save:")
        offer = put_offer(
            user_id=1,
            chat_id=70,
            filename="fake.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            kind="docx",
            size_bytes=4,
            data=b"nope",
        )
        text = await accept_save(
            offer.token,
            1,
            storage=_Bucket(),
            store=store,
        )
        assert "не сохраняет" in text
        assert await store.count_for(1) == 0
    finally:
        reset_offers()
        bind_file_store(None)


@pytest.mark.asyncio
async def test_handle_document_offers_docx_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    seen: dict[str, object] = {}

    async def download(_bot: object, _file_id: str, **_kwargs: object) -> bytes:
        return _docx_bytes()

    async def offer(_send: object, **kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    async def not_busy(message: object, state: object) -> bool:
        del message, state
        return False

    async def allow(user_id: int) -> bool:
        del user_id
        return True

    monkeypatch.setattr("app.bot.handlers.media.R._reject_if_busy", not_busy)
    monkeypatch.setattr("app.bot.handlers.media.rate_limiter.check_text_limit", allow)
    monkeypatch.setattr("app.bot.handlers.media.download_attachment", download)
    monkeypatch.setattr("app.memory.save_offer.offer_file_message", offer)

    class _User:
        id = 7

    class _Chat:
        id = 70

    class _Document:
        mime_type = (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        file_name = "brief.docx"
        file_size = 120
        file_id = "f-docx"

    class _Message:
        document = _Document()
        bot = object()
        from_user = _User()
        chat = _Chat()
        caption = ""
        photo = None

        async def answer(self, text: str, **_kwargs: object) -> None:
            del text

    await handle_document(
        _Message(),  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
    )
    assert seen["kind"] == "docx"
    assert seen["filename"] == "brief.docx"


@pytest.mark.asyncio
async def test_chat_pdf_uses_memory_file_cap_not_20mb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.bot.handlers.media import chat_document_limit, handle_document

    assert chat_document_limit("application/pdf") == 50 * 1024 * 1024
    assert chat_document_limit("image/png") == 20 * 1024 * 1024
    seen: dict[str, object] = {}

    async def download(_bot: object, _file_id: str, **kwargs: object) -> bytes:
        seen["max_bytes"] = kwargs.get("max_bytes")
        return b"%PDF-1.4"

    async def not_busy(message: object, state: object) -> bool:
        del message, state
        return False

    async def allow(user_id: int) -> bool:
        del user_id
        return True

    async def vision(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.bot.handlers.media.R._reject_if_busy", not_busy)
    monkeypatch.setattr("app.bot.handlers.media.rate_limiter.check_text_limit", allow)
    monkeypatch.setattr("app.bot.handlers.media.download_attachment", download)
    monkeypatch.setattr("app.bot.handlers.media.process_pdf", lambda _data: [b"png"])
    monkeypatch.setattr("app.bot.handlers.media.R._process_vision_message", vision)
    monkeypatch.setattr(
        "app.memory.save_offer.offer_pdf_memory",
        lambda *_args, **_kwargs: _async_true(),
    )

    class _User:
        id = 7

    class _Chat:
        id = 70

    class _Document:
        mime_type = "application/pdf"
        file_name = "long.pdf"
        file_size = 25 * 1024 * 1024
        file_id = "f-pdf"

    replies: list[str] = []

    class _Message:
        document = _Document()
        bot = object()
        from_user = _User()
        chat = _Chat()
        caption = ""
        photo = None

        async def answer(self, text: str, **_kwargs: object) -> None:
            replies.append(text)

    await handle_document(
        _Message(),  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
    )
    assert seen["max_bytes"] == 50 * 1024 * 1024
    assert replies == []


async def _async_true() -> bool:
    return True
