"""Фоновая нарезка файла из S3 в чанки.

Семафор держит одновременно не больше ``MEMORY_INGEST_MAX_CONCURRENT``
разборов. Байты стримятся на диск: в очередь уходит только ключ объекта.
Текст чанка в лог не пишется.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Protocol

import structlog

from app.infra.settings import get_settings
from app.memory.chunking import TooManyChunks, chunk_pages
from app.memory.file_storage import (
    FileStore,
    MissingFile,
    NewChunk,
    current_file_store,
)
from app.memory.parse import (
    NoTextLayer,
    ParseFailed,
    docx_text,
    pdf_pages,
    read_text_file,
)

logger = structlog.get_logger("memory.ingest")

_gate: asyncio.Semaphore | None = None


class _Downloader(Protocol):
    async def download_file(
        self,
        object_key: str,
        destination: Path,
        *,
        max_bytes: int | None = None,
    ) -> None: ...


class _Embedder(Protocol):
    async def embed(
        self, texts: list[str], *, user_id: int | None = None
    ) -> tuple[tuple[float, ...], ...]: ...


class EmptyDocument(Exception):
    """После разбора не осталось текста."""


def reset_ingest_gate() -> None:
    global _gate
    _gate = None


def ingest_gate() -> asyncio.Semaphore:
    global _gate
    if _gate is None:
        _gate = asyncio.Semaphore(get_settings().memory_ingest_max_concurrent)
    return _gate


async def run_ingest(
    *,
    store: FileStore,
    storage: _Downloader,
    embedder: _Embedder,
    file_id: str,
    user_id: int,
    s3_key: str,
    kind: str,
    filename: str,
    assistant: object | None = None,
) -> str:
    """``ready`` или код отказа. Статус в базе уже записан."""
    async with ingest_gate():
        return await _ingest_body(
            store=store,
            storage=storage,
            embedder=embedder,
            file_id=file_id,
            user_id=user_id,
            s3_key=s3_key,
            kind=kind,
            filename=filename,
            assistant=assistant,
        )


async def _ingest_body(
    *,
    store: FileStore,
    storage: _Downloader,
    embedder: _Embedder,
    file_id: str,
    user_id: int,
    s3_key: str,
    kind: str,
    filename: str,
    assistant: object | None = None,
) -> str:
    del filename
    if not await store.mark_processing(user_id, file_id):
        row = await store.get(user_id, file_id)
        if row is not None and row.status == "ready":
            return "ready"
        return "failed"
    settings = get_settings()
    limit = settings.memory_file_max_mb * 1024 * 1024
    if kind in {"vision", "scan"}:
        return await _ingest_vision(
            store=store,
            storage=storage,
            embedder=embedder,
            file_id=file_id,
            user_id=user_id,
            s3_key=s3_key,
            kind=kind,
            limit=limit,
            assistant=assistant,
        )
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source"
            await storage.download_file(s3_key, path, max_bytes=limit)
            pages = _pages(path, kind)
            chunks = chunk_pages(
                pages,
                target_chars=int(
                    settings.memory_chunk_tokens * settings.chars_per_token
                ),
                overlap_chars=int(
                    settings.memory_chunk_overlap * settings.chars_per_token
                ),
                max_chunks=settings.memory_max_chunks_per_file,
            )
            if not chunks:
                raise EmptyDocument
            vectors = await embedder.embed(
                [text for _ord, _page, text in chunks],
                user_id=user_id,
            )
            if len(vectors) != len(chunks):
                raise ValueError("guard_embedding_count")
            model = settings.memory_embedding_model
            new_chunks = [
                NewChunk(
                    ord=ord_,
                    page=page,
                    content=text,
                    embedding=vector,
                    embedding_model=model,
                )
                for (ord_, page, text), vector in zip(chunks, vectors, strict=True)
            ]
            count = await store.save_chunks(user_id, file_id, new_chunks)
    except NoTextLayer:
        await _fail(store, user_id, file_id, "no_text_layer")
        return "no_text_layer"
    except EmptyDocument:
        await _fail(store, user_id, file_id, "empty")
        return "empty"
    except TooManyChunks:
        await _fail(store, user_id, file_id, "too_many_chunks")
        return "too_many_chunks"
    except ParseFailed:
        await _fail(store, user_id, file_id, "parse")
        return "parse"
    except MissingFile:
        await _fail(store, user_id, file_id, "db")
        return "db"
    except Exception as exc:
        code = _failure_code(exc)
        logger.warning(
            "memory_ingest_failed",
            file_id=file_id,
            error=type(exc).__name__,
        )
        await _fail(store, user_id, file_id, code)
        return code
    logger.info("memory_ingest_ready", file_id=file_id, chunks=count)
    return "ready"


async def _ingest_vision(
    *,
    store: FileStore,
    storage: _Downloader,
    embedder: _Embedder,
    file_id: str,
    user_id: int,
    s3_key: str,
    kind: str,
    limit: int,
    assistant: object | None,
) -> str:
    from app.llm.vision import VisionError
    from app.memory.vision import VisionFailed, describe_image

    settings = get_settings()
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source"
            await storage.download_file(s3_key, path, max_bytes=limit)
            data = path.read_bytes()
            row = await store.get(user_id, file_id)
            mime = row.mime if row is not None and row.mime else "image/jpeg"
            images = _vision_images(
                data, kind, settings.memory_vision_max_pages, mime=mime
            )
            if assistant is None:
                raise VisionFailed("vision")
            captions: list[tuple[int | None, str]] = []
            for page, image, mime in images:
                text = await describe_image(assistant, image, mime, user_id=user_id)
                captions.append((page, text))
            vectors = await embedder.embed(
                [text for _page, text in captions],
                user_id=user_id,
            )
            if len(vectors) != len(captions):
                raise ValueError("guard_embedding_count")
            model = settings.memory_embedding_model
            new_chunks = [
                NewChunk(
                    ord=index,
                    page=page,
                    content=text,
                    embedding=vector,
                    embedding_model=model,
                )
                for index, ((page, text), vector) in enumerate(
                    zip(captions, vectors, strict=True)
                )
            ]
            count = await store.save_chunks(user_id, file_id, new_chunks)
    except VisionFailed as exc:
        await _fail(store, user_id, file_id, exc.code)
        return exc.code
    except (NoTextLayer, EmptyDocument, ParseFailed, VisionError):
        await _fail(store, user_id, file_id, "parse")
        return "parse"
    except TooManyChunks:
        await _fail(store, user_id, file_id, "too_many_chunks")
        return "too_many_chunks"
    except MissingFile:
        await _fail(store, user_id, file_id, "db")
        return "db"
    except Exception as exc:
        code = _failure_code(exc)
        logger.warning(
            "memory_ingest_failed",
            file_id=file_id,
            error=type(exc).__name__,
        )
        await _fail(store, user_id, file_id, code)
        return code
    logger.info("memory_ingest_ready", file_id=file_id, chunks=count)
    return "ready"


def _vision_images(
    data: bytes, kind: str, max_pages: int, *, mime: str
) -> list[tuple[int | None, bytes, str]]:
    from app.llm.vision import process_pdf
    from app.memory.parse import pdf_overview
    from app.memory.vision import VisionFailed

    if kind == "vision":
        return [(None, data, mime or "image/jpeg")]
    overview = pdf_overview(data)
    if overview is None:
        raise ParseFailed
    _has_text, pages = overview
    if pages > max_pages:
        raise VisionFailed("too_many_pages")
    if pages < 1:
        raise VisionFailed("vision_empty")
    rendered = process_pdf(data, max_pages=pages)
    return [
        (index, image, "image/png") for index, image in enumerate(rendered, start=1)
    ]


def _pages(path: Path, kind: str) -> list[tuple[int | None, str]]:
    if kind == "pdf":
        return [(page, text) for page, text in pdf_pages(path)]
    if kind == "docx":
        text = docx_text(path).strip()
        if not text:
            raise EmptyDocument
        return [(None, text)]
    if kind not in {"text", "transcript"}:
        raise ParseFailed
    text = read_text_file(path).strip()
    if not text:
        raise EmptyDocument
    return [(None, text)]


def _failure_code(exc: Exception) -> str:
    name = exc.__class__.__name__
    if name in {"AssistAIError", "ValueError"}:
        return "embed"
    if "S3" in name:
        return "s3"
    return "db"


async def _fail(store: FileStore, user_id: int, file_id: str, code: str) -> None:
    try:
        await store.mark_failed(user_id, file_id, code)
    except Exception as exc:
        logger.warning(
            "memory_ingest_status_failed",
            file_id=file_id,
            error=type(exc).__name__,
        )
    logger.info("memory_ingest_failed", file_id=file_id, error_code=code)


async def ingest_file_task(
    file_id: str,
    user_id: int,
    s3_key: str,
    kind: str,
    filename: str,
    *,
    store: FileStore | None = None,
    storage: _Downloader | None = None,
    assistant: object | None = None,
) -> dict[str, str]:
    """Разбор файла. В аргументах нет байтов."""
    from app.infra.request_user import bind_request_user
    from app.llm.assist_ai import AssistAIClient
    from app.memory.embeddings import MemoryEmbeddings
    from app.storage.s3_storage import get_storage

    bind_request_user(user_id)
    files = store if store is not None else current_file_store()
    blobs = storage if storage is not None else get_storage()
    if files is None or blobs is None or not isinstance(assistant, AssistAIClient):
        logger.warning("memory_ingest_unconfigured", file_id=file_id)
        return {"status": "failed", "error_code": "db"}
    status = await run_ingest(
        store=files,
        storage=blobs,
        embedder=MemoryEmbeddings(assistant),
        file_id=file_id,
        user_id=user_id,
        s3_key=s3_key,
        kind=kind,
        filename=filename,
        assistant=assistant,
    )
    if status == "ready":
        return {"status": "ready"}
    return {"status": "failed", "error_code": status}
