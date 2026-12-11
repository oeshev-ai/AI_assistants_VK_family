"""Кнопка «Сохранить в память» и разбор файла.

Пока память выключена, сюда не входят ни база, ни S3.
Повтор того же файла отвечает «уже сохранён» и второй объект не кладёт.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

import structlog

from app.infra.rate_limiter import rate_limiter
from app.infra.settings import get_settings
from app.memory.file_errors import failure_text
from app.memory.file_storage import (
    DuplicateFile,
    FileStore,
    NewMemoryFile,
    current_file_store,
)
from app.memory.parse import (
    docx_signature_matches,
    is_docx_document,
    is_image_document,
    is_pdf_document,
    is_text_document,
)
from app.memory.save_offer import SaveOffer, peek_offer, take_offer

logger = structlog.get_logger("memory.save")

_SAVING = "Сохраняю…"
# До конца загрузки в хранилище кнопка больше ничего не пишет.
SAVING_PROGRESS = (
    "Сохраняю файл в память. Большой файл может загружаться несколько минут — "
    "напишу, когда он будет готов."
)
_DUPLICATE = "Уже сохранён"
_DENIED = "Сохранить этот файл не получилось."


class _Uploader(Protocol):
    async def upload_bytes(
        self, *, object_key: str, data: bytes, content_type: str
    ) -> None: ...

    async def upload_file(
        self, *, object_key: str, file_path: str, content_type: str
    ) -> None: ...

    async def download_file(
        self,
        object_key: str,
        destination: Path,
        *,
        max_bytes: int | None = None,
    ) -> None: ...

    async def delete_object(self, object_key: str) -> None: ...


def _safe_name(filename: str) -> str:
    base = Path(filename).name.replace("\\", "_").replace("/", "_")
    cleaned = "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in base)
    cleaned = cleaned.strip(" .") or "file"
    return cleaned[:120]


def memory_object_key(user_id: int, file_id: str, filename: str) -> str:
    return f"memory/{user_id}/{file_id}/{_safe_name(filename)}"


def _kind_ok(offer: SaveOffer) -> bool:
    if offer.kind == "transcript":
        return True
    if offer.kind in {"pdf", "scan"}:
        return is_pdf_document(offer.mime, offer.filename)
    if offer.kind == "text":
        return is_text_document(offer.mime, offer.filename)
    if offer.kind == "docx":
        return is_docx_document(offer.mime, offer.filename)
    if offer.kind == "vision":
        return is_image_document(offer.mime, offer.filename)
    return False


async def accept_save(
    token: str,
    user_id: int,
    *,
    storage: _Uploader | None,
    store: FileStore | None = None,
    assistant: object | None = None,
    now: float | None = None,
    on_accepted: Callable[[], Awaitable[None]] | None = None,
) -> str:
    """Текст для чата. Чужой токен ничего не меняет."""
    settings = get_settings()
    if not settings.memory_enabled:
        return "Память выключена."
    offer = peek_offer(token, now=now)
    if offer is None:
        return "Кнопка устарела. Пришлите файл ещё раз."
    if offer.user_id != user_id:
        return _DENIED
    files = store if store is not None else current_file_store()
    if files is None or storage is None:
        return "Не удалось открыть память. Попробуйте позже."
    limit = settings.memory_file_max_mb * 1024 * 1024
    if offer.size_bytes > limit or (offer.data is not None and len(offer.data) > limit):
        logger.info("memory_ingest", status="rejected", reason="size")
        return f"Файл больше {settings.memory_file_max_mb} МБ."
    if not _kind_ok(offer):
        logger.info("memory_ingest", status="rejected", reason="type")
        return failure_text("type")
    if offer.kind == "docx" and not await _docx_bytes_ok(offer, storage):
        logger.info("memory_ingest", status="rejected", reason="type")
        return failure_text("type")
    if offer.kind == "scan":
        refusal = _scan_refusal(offer.data)
        if refusal is not None:
            logger.info("memory_vision", status="rejected")
            return refusal
    try:
        if await files.count_for(user_id) >= settings.memory_files_limit:
            logger.info("memory_ingest", status="rejected", reason="quota")
            return failure_text("quota")
    except Exception as exc:
        logger.warning("memory_save_count_failed", error=type(exc).__name__)
        return "Не удалось открыть память. Попробуйте позже."
    taken = take_offer(token, now=now)
    if taken is None:
        return "Кнопка устарела. Пришлите файл ещё раз."
    if on_accepted is not None:
        try:
            await on_accepted()
        except Exception as exc:
            logger.warning("memory_save_progress_failed", error=type(exc).__name__)
    try:
        return await _store_offer(
            taken,
            user_id=user_id,
            storage=storage,
            files=files,
            assistant=assistant,
        )
    except Exception as exc:
        logger.warning("memory_save_failed", error=type(exc).__name__)
        return "Не удалось сохранить файл. Попробуйте позже."


async def _store_offer(
    offer: SaveOffer,
    *,
    user_id: int,
    storage: _Uploader,
    files: FileStore,
    assistant: object | None,
) -> str:
    import uuid

    settings = get_settings()
    file_id = str(uuid.uuid4())
    digest, size = await _materialize_hash(offer, storage, settings.memory_file_max_mb)
    if size > settings.memory_file_max_mb * 1024 * 1024:
        logger.info("memory_ingest", status="rejected", reason="size")
        return f"Файл больше {settings.memory_file_max_mb} МБ."
    existing = await files.find_sha(user_id, digest)
    if existing is not None and existing.status != "failed":
        logger.info("memory_ingest", status="rejected", reason="duplicate")
        return _DUPLICATE
    if existing is not None:
        # Ошибочная карточка не готова и не должна закрывать повтор того же файла.
        removed = await files.delete(user_id, existing.id)
        if removed is not None:
            await _drop(storage, removed.s3_key)
    if not await rate_limiter.check_memory_ingest_limit(user_id):
        logger.info("memory_ingest", status="rejected", reason="hourly")
        return failure_text("hourly")
    key = memory_object_key(user_id, file_id, offer.filename)
    try:
        await _put_original(offer, storage, key, size)
    except Exception as exc:
        logger.warning("memory_save_s3_failed", error=type(exc).__name__)
        return failure_text("s3")
    try:
        await files.insert_queued(
            NewMemoryFile(
                user_id=user_id,
                filename=_safe_name(offer.filename),
                mime=offer.mime or "application/octet-stream",
                size_bytes=size,
                sha256=digest,
                s3_key=key,
                kind=offer.kind,
                file_id=file_id,
            )
        )
    except DuplicateFile:
        await _drop(storage, key)
        logger.info("memory_ingest", status="rejected", reason="duplicate")
        return _DUPLICATE
    except Exception as exc:
        await _drop(storage, key)
        logger.warning("memory_save_insert_failed", error=type(exc).__name__)
        return failure_text("db")
    return await _run_saved(
        file_id=file_id,
        user_id=user_id,
        s3_key=key,
        kind=offer.kind,
        filename=_safe_name(offer.filename),
        storage=storage,
        files=files,
        assistant=assistant,
    )


async def _materialize_hash(
    offer: SaveOffer, storage: _Uploader, max_mb: int
) -> tuple[str, int]:
    if offer.data is not None:
        return hashlib.sha256(offer.data).hexdigest(), len(offer.data)
    if not offer.s3_key:
        raise ValueError("guard_offer_bytes")
    limit = max_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "source"
        await storage.download_file(offer.s3_key, path, max_bytes=limit)
        return _hash_file(path), path.stat().st_size


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


async def _put_original(
    offer: SaveOffer, storage: _Uploader, key: str, size: int
) -> None:
    del size
    mime = offer.mime or "application/octet-stream"
    if offer.data is not None:
        await storage.upload_bytes(object_key=key, data=offer.data, content_type=mime)
        return
    if not offer.s3_key:
        raise ValueError("guard_offer_bytes")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "source"
        await storage.download_file(offer.s3_key, path)
        await storage.upload_file(
            object_key=key, file_path=str(path), content_type=mime
        )


async def _docx_bytes_ok(offer: SaveOffer, storage: _Uploader) -> bool:
    """Сигнатура до сохранения. Несовпадение расширения и байтов — отказ."""
    if offer.data is not None:
        return docx_signature_matches(offer.data)
    if not offer.s3_key:
        return False
    limit = get_settings().memory_file_max_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "source"
        await storage.download_file(offer.s3_key, path, max_bytes=limit)
        return docx_signature_matches(path.read_bytes())


def _scan_refusal(data: bytes | None) -> str | None:
    from app.memory.parse import pdf_overview

    if data is None:
        return failure_text("type")
    overview = pdf_overview(data)
    if overview is None:
        return failure_text("parse")
    _has_text, pages = overview
    limit = get_settings().memory_vision_max_pages
    if pages > limit:
        return (
            f"В скане {pages} стр. Память сохраняет описание не больше {limit} страниц."
        )
    if pages < 1:
        return failure_text("vision_empty")
    return None


async def _drop(storage: _Uploader, key: str) -> None:
    try:
        await storage.delete_object(key)
    except Exception as exc:
        logger.warning("memory_save_orphan", error=type(exc).__name__)


async def _run_saved(
    *,
    file_id: str,
    user_id: int,
    s3_key: str,
    kind: str,
    filename: str,
    storage: _Uploader,
    files: FileStore,
    assistant: object | None,
) -> str:
    from app.infra.job_queue import ingest_file
    from app.llm.assist_ai import AssistAIClient

    if not isinstance(assistant, AssistAIClient):
        await files.mark_failed(user_id, file_id, "embed")
        logger.info("memory_ingest", status="failed", reason="embed")
        return failure_text("embed")
    result = await ingest_file(
        file_id=file_id,
        user_id=user_id,
        s3_key=s3_key,
        kind=kind,
        filename=filename,
        store=files,
        storage=storage,
        assistant=assistant,
    )
    status = (
        "ready"
        if result.get("status") == "ready"
        else str(result.get("error_code") or "db")
    )
    row = await files.get(user_id, file_id)
    if status == "ready" and row is not None:
        return f"Сохранено: {row.chunks_count} фрагментов"
    code = status if status != "ready" else "db"
    return f"Не удалось сохранить файл: {failure_text(code)}"


def saved_notice(chunks: int) -> str:
    return f"Сохранено: {chunks} фрагментов"


def failed_notice(code: str | None) -> str:
    return f"Не удалось сохранить файл: {failure_text(code)}"
