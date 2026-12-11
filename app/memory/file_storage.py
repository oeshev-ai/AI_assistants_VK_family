"""Файлы и чанки памяти. Любой запрос фильтрует ``user_id``.

Вектор пишется так же, как у фактов: строка ``'[...]'`` и ``::vector``.
Пул бота общий с фактами и здесь не закрывается. Пул воркера — отдельный,
миграции на нём не запускаются.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import replace as replace_file
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

import asyncpg
import structlog

from app.memory.storage import vector_literal

if TYPE_CHECKING:
    from app.memory.storage import MemoryFactStorage

logger = structlog.get_logger("memory.files")

_KINDS = frozenset({"pdf", "text", "transcript", "vision", "scan", "docx"})
_STATUSES = frozenset({"queued", "processing", "ready", "failed"})
_FACT_STATUSES = frozenset({"none", "queued", "processing", "done", "failed"})
_WORD = re.compile(r"\w+", re.UNICODE)


class DuplicateFile(Exception):
    """Тот же sha256 уже лежит у этого пользователя."""


class MissingFile(LookupError):
    """Чужой или неизвестный файл."""


@dataclass(frozen=True, slots=True)
class NewMemoryFile:
    user_id: int
    filename: str
    mime: str
    size_bytes: int
    sha256: str
    s3_key: str
    kind: str
    file_id: str | None = None


@dataclass(frozen=True, slots=True)
class StoredFile:
    id: str
    user_id: int
    filename: str
    mime: str
    size_bytes: int
    sha256: str
    s3_key: str
    kind: str
    status: str
    error_code: str | None
    chunks_count: int
    created_at: datetime
    ready_at: datetime | None
    facts_status: str = "none"
    facts_count: int = 0
    processing_at: datetime | None = None
    facts_processing_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class NewChunk:
    ord: int
    page: int | None
    content: str
    embedding: tuple[float, ...]
    embedding_model: str


@dataclass(frozen=True, slots=True)
class StoredChunk:
    id: str
    file_id: str
    user_id: int
    ord: int
    page: int | None
    content: str
    filename: str


class FileStore(Protocol):
    async def count_for(self, user_id: int) -> int: ...

    async def find_sha(self, user_id: int, sha256: str) -> StoredFile | None: ...

    async def insert_queued(self, new: NewMemoryFile) -> StoredFile: ...

    async def mark_processing(self, user_id: int, file_id: str) -> bool: ...

    async def mark_failed(
        self, user_id: int, file_id: str, error_code: str
    ) -> None: ...

    async def save_chunks(
        self, user_id: int, file_id: str, chunks: Sequence[NewChunk]
    ) -> int: ...

    async def get(self, user_id: int, file_id: str) -> StoredFile | None: ...

    async def list_files(self, user_id: int) -> list[StoredFile]: ...

    async def delete(self, user_id: int, file_id: str) -> StoredFile | None: ...

    async def delete_all(self, user_id: int) -> list[str]: ...

    async def vector_candidates(
        self, user_id: int, embedding: Sequence[float], *, limit: int
    ) -> list[StoredChunk]: ...

    async def text_candidates(
        self, user_id: int, query: str, *, limit: int
    ) -> list[StoredChunk]: ...

    async def summary(self, user_id: int) -> tuple[dict[str, int], int, int]: ...

    async def delete_failed_before(self, before: datetime) -> list[str]: ...

    async def fail_stale_processing(self, before: datetime) -> int: ...

    async def fail_stale_facts(self, before: datetime) -> int: ...

    async def stale_queued(self, before: datetime) -> list[StoredFile]: ...

    async def stale_facts_queued(self, before: datetime) -> list[StoredFile]: ...

    async def note_ingest_requeued(
        self, user_id: int, file_id: str, at: datetime
    ) -> None: ...

    async def note_facts_requeued(
        self, user_id: int, file_id: str, at: datetime
    ) -> None: ...

    async def s3_keys_among(self, keys: Sequence[str]) -> set[str]: ...

    async def list_chunk_texts(self, user_id: int, file_id: str) -> list[str]: ...

    async def claim_facts(self, user_id: int, file_id: str) -> bool: ...

    async def mark_facts_processing(self, user_id: int, file_id: str) -> bool: ...

    async def finish_facts(
        self, user_id: int, file_id: str, *, status: str, count: int
    ) -> None: ...

    async def close(self) -> None: ...


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def _tokens(text: str) -> set[str]:
    return {part.casefold() for part in _WORD.findall(text) if len(part) > 1}


def _check_file(new: NewMemoryFile) -> None:
    if new.kind not in _KINDS:
        raise ValueError("guard_file_kind")
    if new.size_bytes < 0:
        raise ValueError("guard_file_size")
    if not new.sha256 or not new.s3_key or not new.filename.strip():
        raise ValueError("guard_file_fields")


def _check_chunk(chunk: NewChunk, dim: int) -> None:
    if not chunk.content.strip():
        raise ValueError("guard_chunk_content")
    if not chunk.embedding_model.strip():
        raise ValueError("guard_embedding_model")
    vector_literal(chunk.embedding, dim)


class _ChunkRow:
    def __init__(self, chunk: NewChunk, *, file_id: str, user_id: int) -> None:
        self.id = str(uuid.uuid4())
        self.file_id = file_id
        self.user_id = user_id
        self.ord = chunk.ord
        self.page = chunk.page
        self.content = chunk.content
        self.embedding = tuple(float(item) for item in chunk.embedding)
        self.embedding_model = chunk.embedding_model


class FakeFileStorage:
    """Память процесса для тестов. Изоляция и каскад такие же, как в Postgres."""

    def __init__(
        self,
        *,
        dim: int = 1024,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._dim = dim
        self._files: dict[str, StoredFile] = {}
        self._chunks: list[_ChunkRow] = []
        self._clock = clock or (lambda: datetime.now(UTC))
        self.fail_chunks = False

    async def count_for(self, user_id: int) -> int:
        return sum(1 for row in self._files.values() if row.user_id == user_id)

    async def find_sha(self, user_id: int, sha256: str) -> StoredFile | None:
        for row in self._files.values():
            if row.user_id == user_id and row.sha256 == sha256:
                return row
        return None

    async def insert_queued(self, new: NewMemoryFile) -> StoredFile:
        _check_file(new)
        if await self.find_sha(new.user_id, new.sha256) is not None:
            raise DuplicateFile
        now = self._clock()
        stored = StoredFile(
            id=new.file_id or str(uuid.uuid4()),
            user_id=new.user_id,
            filename=new.filename,
            mime=new.mime,
            size_bytes=new.size_bytes,
            sha256=new.sha256,
            s3_key=new.s3_key,
            kind=new.kind,
            status="queued",
            error_code=None,
            chunks_count=0,
            created_at=now,
            ready_at=None,
        )
        self._files[stored.id] = stored
        return stored

    async def mark_processing(self, user_id: int, file_id: str) -> bool:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id or row.status != "queued":
            return False
        self._files[file_id] = _replace(
            row, status="processing", processing_at=self._clock()
        )
        return True

    async def mark_failed(self, user_id: int, file_id: str, error_code: str) -> None:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id or row.status == "ready":
            return
        self._files[file_id] = _replace(row, status="failed", error_code=error_code)
        _publish(self)

    async def save_chunks(
        self, user_id: int, file_id: str, chunks: Sequence[NewChunk]
    ) -> int:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id:
            raise MissingFile
        if row.status not in {"queued", "processing"}:
            raise MissingFile
        for chunk in chunks:
            _check_chunk(chunk, self._dim)
        if self.fail_chunks:
            self.fail_chunks = False
            raise OSError("chunks")
        self._chunks = [item for item in self._chunks if item.file_id != file_id]
        for chunk in chunks:
            self._chunks.append(_ChunkRow(chunk, file_id=file_id, user_id=user_id))
        self._files[file_id] = _replace(
            row,
            status="ready",
            error_code=None,
            chunks_count=len(chunks),
            ready_at=self._clock(),
        )
        _publish(self)
        return len(chunks)

    async def list_chunk_texts(self, user_id: int, file_id: str) -> list[str]:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id:
            return []
        rows = [item for item in self._chunks if item.file_id == file_id]
        rows.sort(key=lambda item: item.ord)
        return [item.content for item in rows]

    async def claim_facts(self, user_id: int, file_id: str) -> bool:
        """Готовый файл и статус none/done/failed. Ноль строк — уже идёт разбор."""
        row = self._files.get(file_id)
        if (
            row is None
            or row.user_id != user_id
            or row.status != "ready"
            or row.facts_status not in {"none", "done", "failed"}
        ):
            return False
        self._files[file_id] = _replace(
            row, facts_status="queued", facts_processing_at=self._clock()
        )
        return True

    async def mark_facts_processing(self, user_id: int, file_id: str) -> bool:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id or row.facts_status != "queued":
            return False
        self._files[file_id] = _replace(
            row, facts_status="processing", facts_processing_at=self._clock()
        )
        return True

    async def finish_facts(
        self, user_id: int, file_id: str, *, status: str, count: int
    ) -> None:
        if status not in {"done", "failed"}:
            raise ValueError("guard_facts_status")
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id:
            return
        self._files[file_id] = _replace(
            row, facts_status=status, facts_count=max(0, count)
        )

    async def get(self, user_id: int, file_id: str) -> StoredFile | None:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id:
            return None
        return row

    async def list_files(self, user_id: int) -> list[StoredFile]:
        rows = [row for row in self._files.values() if row.user_id == user_id]
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows

    async def delete(self, user_id: int, file_id: str) -> StoredFile | None:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id:
            return None
        del self._files[file_id]
        self._chunks = [item for item in self._chunks if item.file_id != file_id]
        _publish(self)
        return row

    async def delete_all(self, user_id: int) -> list[str]:
        keys = [row.s3_key for row in self._files.values() if row.user_id == user_id]
        drop = {row.id for row in self._files.values() if row.user_id == user_id}
        self._files = {
            key: row for key, row in self._files.items() if row.user_id != user_id
        }
        self._chunks = [item for item in self._chunks if item.file_id not in drop]
        _publish(self)
        return keys

    async def vector_candidates(
        self, user_id: int, embedding: Sequence[float], *, limit: int
    ) -> list[StoredChunk]:
        scored: list[tuple[float, StoredChunk]] = []
        for item in self._chunks:
            if item.user_id != user_id or not self._ready(item.file_id, user_id):
                continue
            distance = 1.0 - _cosine(embedding, item.embedding)
            scored.append((distance, self._stored_chunk(item)))
        scored.sort(key=lambda pair: pair[0])
        return [chunk for _distance, chunk in scored[:limit]]

    async def text_candidates(
        self, user_id: int, query: str, *, limit: int
    ) -> list[StoredChunk]:
        needles = _tokens(query)
        if not needles:
            return []
        scored: list[tuple[int, int, StoredChunk]] = []
        for item in self._chunks:
            if item.user_id != user_id or not self._ready(item.file_id, user_id):
                continue
            overlap = len(needles & _tokens(item.content))
            if overlap <= 0:
                continue
            scored.append((-overlap, item.ord, self._stored_chunk(item)))
        scored.sort(key=lambda pair: (pair[0], pair[1]))
        return [chunk for _score, _ord, chunk in scored[:limit]]

    async def summary(self, user_id: int) -> tuple[dict[str, int], int, int]:
        counts: dict[str, int] = {}
        total = 0
        for row in self._files.values():
            if row.user_id != user_id:
                continue
            counts[row.status] = counts.get(row.status, 0) + 1
            total += row.size_bytes
        chunks = sum(1 for item in self._chunks if item.user_id == user_id)
        return counts, total, chunks

    async def delete_failed_before(self, before: datetime) -> list[str]:
        drop = [
            row
            for row in self._files.values()
            if row.status == "failed" and row.created_at < before
        ]
        keys = [row.s3_key for row in drop]
        for row in drop:
            self._files.pop(row.id, None)
            self._chunks = [item for item in self._chunks if item.file_id != row.id]
        if drop:
            _publish(self)
        return keys

    async def fail_stale_processing(self, before: datetime) -> int:
        changed = 0
        for file_id, row in list(self._files.items()):
            if row.status == "processing" and _started_before(
                row.processing_at, before
            ):
                self._files[file_id] = _replace(
                    row, status="failed", error_code="interrupted"
                )
                changed += 1
            elif row.status == "queued" and row.created_at < before:
                self._files[file_id] = _replace(
                    row, status="failed", error_code="interrupted"
                )
                changed += 1
        return changed

    async def fail_stale_facts(self, before: datetime) -> int:
        changed = 0
        for file_id, row in list(self._files.items()):
            stuck_processing = row.facts_status == "processing" and _started_before(
                row.facts_processing_at, before
            )
            stuck_waiting = row.facts_status == "queued" and _started_before(
                row.facts_processing_at, before
            )
            if not stuck_processing and not stuck_waiting:
                continue
            self._files[file_id] = _replace(row, facts_status="failed")
            changed += 1
        return changed

    async def stale_queued(self, before: datetime) -> list[StoredFile]:
        return [
            row
            for row in self._files.values()
            if row.status == "queued"
            and _older(row.processing_at, row.created_at, before)
        ]

    async def stale_facts_queued(self, before: datetime) -> list[StoredFile]:
        return [
            row
            for row in self._files.values()
            if row.facts_status == "queued"
            and _started_before(row.facts_processing_at, before)
        ]

    async def note_ingest_requeued(
        self, user_id: int, file_id: str, at: datetime
    ) -> None:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id or row.status != "queued":
            return
        self._files[file_id] = _replace(row, processing_at=at)

    async def note_facts_requeued(
        self, user_id: int, file_id: str, at: datetime
    ) -> None:
        row = self._files.get(file_id)
        if row is None or row.user_id != user_id or row.facts_status != "queued":
            return
        self._files[file_id] = _replace(row, facts_processing_at=at)

    async def s3_keys_among(self, keys: Sequence[str]) -> set[str]:
        known = {row.s3_key for row in self._files.values()}
        return {key for key in keys if key in known}

    async def close(self) -> None:
        return None

    def _ready(self, file_id: str, user_id: int) -> bool:
        row = self._files.get(file_id)
        return row is not None and row.user_id == user_id and row.status == "ready"

    def _stored_chunk(self, item: _ChunkRow) -> StoredChunk:
        file_row = self._files[item.file_id]
        return StoredChunk(
            id=item.id,
            file_id=item.file_id,
            user_id=item.user_id,
            ord=item.ord,
            page=item.page,
            content=item.content,
            filename=file_row.filename,
        )


def _started_before(stamp: datetime | None, before: datetime) -> bool:
    """Пустой штамп — строка зависла до миграции, её уже пора снимать."""
    return stamp is None or stamp < before


def _older(stamp: datetime | None, fallback: datetime, before: datetime) -> bool:
    return (fallback if stamp is None else stamp) < before


def _replace(row: StoredFile, **changes: Any) -> StoredFile:
    updated = replace_file(row, **changes)
    if updated.status not in _STATUSES:
        raise ValueError("guard_file_status")
    if updated.facts_status not in _FACT_STATUSES:
        raise ValueError("guard_facts_status")
    return updated


def _publish(store: FakeFileStorage) -> None:
    ready = sum(1 for row in store._files.values() if row.status == "ready")
    _set_gauges(ready, len(store._chunks))


def _set_gauges(files: int, chunks: int) -> None:
    logger.debug("memory_files_active", files=files, chunks=chunks)


_FILE_COLUMNS = """
id::text AS id, user_id, filename, mime, size_bytes, sha256, s3_key, kind,
status, error_code, chunks_count, created_at, ready_at, facts_status, facts_count,
processing_at, facts_processing_at
"""


def _select_file(where: str) -> str:
    # Колонки — константа модуля, не пользовательский ввод.
    return f"SELECT {_FILE_COLUMNS} FROM memory_files {where}"  # noqa: S608


class PostgresFileStorage:
    """Запросы к ``memory_files`` / ``memory_chunks``. Пул снаружи."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        dim: int,
        owns_pool: bool = False,
    ) -> None:
        self._pool = pool
        self._dim = dim
        self._owns_pool = owns_pool

    @property
    def pool(self) -> asyncpg.Pool:
        """Общий пул воркера. Закрывает его только хранилище файлов."""
        return self._pool

    @property
    def embedding_dim(self) -> int:
        return self._dim

    async def count_for(self, user_id: int) -> int:
        async with self._pool.acquire() as conn:
            value = await conn.fetchval(
                "SELECT count(*)::int FROM memory_files WHERE user_id = $1",
                user_id,
            )
        return int(value or 0)

    async def find_sha(self, user_id: int, sha256: str) -> StoredFile | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                _select_file("WHERE user_id = $1 AND sha256 = $2"),
                user_id,
                sha256,
            )
        return None if row is None else _file_from_row(row)

    async def insert_queued(self, new: NewMemoryFile) -> StoredFile:
        _check_file(new)
        file_id = uuid.UUID(new.file_id) if new.file_id else uuid.uuid4()
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO memory_files (
                      id, user_id, filename, mime, size_bytes, sha256, s3_key, kind
                    ) VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8)
                    """,
                    file_id,
                    new.user_id,
                    new.filename,
                    new.mime,
                    new.size_bytes,
                    new.sha256,
                    new.s3_key,
                    new.kind,
                )
                row = await conn.fetchrow(
                    _select_file("WHERE id = $1::uuid"),
                    file_id,
                )
        except asyncpg.UniqueViolationError as exc:
            raise DuplicateFile from exc
        if row is None:
            raise MissingFile
        return _file_from_row(row)

    async def mark_processing(self, user_id: int, file_id: str) -> bool:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE memory_files
                SET status = 'processing', processing_at = now()
                WHERE id = $1::uuid AND user_id = $2 AND status = 'queued'
                """,
                uuid.UUID(file_id),
                user_id,
            )
        return _rowcount(status) == 1

    async def mark_failed(self, user_id: int, file_id: str, error_code: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_files
                SET status = 'failed', error_code = $3
                WHERE id = $1::uuid AND user_id = $2 AND status <> 'ready'
                """,
                uuid.UUID(file_id),
                user_id,
                error_code,
            )

    async def save_chunks(
        self, user_id: int, file_id: str, chunks: Sequence[NewChunk]
    ) -> int:
        for chunk in chunks:
            _check_chunk(chunk, self._dim)
        file_uuid = uuid.UUID(file_id)
        async with self._pool.acquire() as conn, conn.transaction():
            current = await conn.fetchrow(
                """
                SELECT status FROM memory_files
                WHERE id = $1::uuid AND user_id = $2
                FOR UPDATE
                """,
                file_uuid,
                user_id,
            )
            if current is None or str(current["status"]) not in {
                "queued",
                "processing",
            }:
                raise MissingFile
            await conn.execute(
                "DELETE FROM memory_chunks WHERE file_id = $1::uuid AND user_id = $2",
                file_uuid,
                user_id,
            )
            for chunk in chunks:
                await conn.execute(
                    """
                    INSERT INTO memory_chunks (
                      id, file_id, user_id, ord, page, content, embedding,
                      embedding_model
                    ) VALUES (
                      $1::uuid, $2::uuid, $3, $4, $5, $6, $7::vector, $8
                    )
                    """,
                    uuid.uuid4(),
                    file_uuid,
                    user_id,
                    chunk.ord,
                    chunk.page,
                    chunk.content,
                    vector_literal(chunk.embedding, self._dim),
                    chunk.embedding_model,
                )
            status = await conn.execute(
                """
                UPDATE memory_files
                SET status = 'ready', chunks_count = $3, error_code = NULL,
                    ready_at = now()
                WHERE id = $1::uuid AND user_id = $2
                """,
                file_uuid,
                user_id,
                len(chunks),
            )
            if _rowcount(status) != 1:
                raise MissingFile
        await self.publish_counts()
        return len(chunks)

    async def list_chunk_texts(self, user_id: int, file_id: str) -> list[str]:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT content FROM memory_chunks
                WHERE file_id = $1::uuid AND user_id = $2
                ORDER BY ord
                """,
                file_uuid,
                user_id,
            )
        return [str(row["content"]) for row in rows]

    async def claim_facts(self, user_id: int, file_id: str) -> bool:
        """Один переход в queued. Повтор, пока статус queued/processing, не берётся."""
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return False
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE memory_files
                SET facts_status = 'queued', facts_processing_at = now()
                WHERE id = $1::uuid AND user_id = $2 AND status = 'ready'
                  AND facts_status IN ('none', 'done', 'failed')
                """,
                file_uuid,
                user_id,
            )
        return _rowcount(status) == 1

    async def mark_facts_processing(self, user_id: int, file_id: str) -> bool:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return False
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE memory_files
                SET facts_status = 'processing', facts_processing_at = now()
                WHERE id = $1::uuid AND user_id = $2 AND facts_status = 'queued'
                """,
                file_uuid,
                user_id,
            )
        return _rowcount(status) == 1

    async def finish_facts(
        self, user_id: int, file_id: str, *, status: str, count: int
    ) -> None:
        if status not in {"done", "failed"}:
            raise ValueError("guard_facts_status")
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_files
                SET facts_status = $3, facts_count = $4
                WHERE id = $1::uuid AND user_id = $2
                """,
                file_uuid,
                user_id,
                status,
                max(0, count),
            )

    async def get(self, user_id: int, file_id: str) -> StoredFile | None:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                _select_file("WHERE id = $1::uuid AND user_id = $2"),
                file_uuid,
                user_id,
            )
        return None if row is None else _file_from_row(row)

    async def list_files(self, user_id: int) -> list[StoredFile]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                _select_file("WHERE user_id = $1 ORDER BY created_at DESC"),
                user_id,
            )
        return [_file_from_row(row) for row in rows]

    async def delete(self, user_id: int, file_id: str) -> StoredFile | None:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return None
        async with self._pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                _select_file("WHERE id = $1::uuid AND user_id = $2 FOR UPDATE"),
                file_uuid,
                user_id,
            )
            if row is None:
                return None
            await conn.execute(
                "DELETE FROM memory_files WHERE id = $1::uuid AND user_id = $2",
                file_uuid,
                user_id,
            )
        await self.publish_counts()
        return _file_from_row(row)

    async def delete_all(self, user_id: int) -> list[str]:
        async with self._pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                "SELECT s3_key FROM memory_files WHERE user_id = $1",
                user_id,
            )
            await conn.execute(
                "DELETE FROM memory_files WHERE user_id = $1",
                user_id,
            )
        await self.publish_counts()
        return [str(row["s3_key"]) for row in rows]

    async def vector_candidates(
        self, user_id: int, embedding: Sequence[float], *, limit: int
    ) -> list[StoredChunk]:
        literal = vector_literal(embedding, self._dim)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.id::text AS id, c.file_id::text AS file_id, c.user_id,
                       c.ord, c.page, c.content, f.filename
                FROM memory_chunks c
                JOIN memory_files f ON f.id = c.file_id
                WHERE c.user_id = $1 AND f.user_id = $1 AND f.status = 'ready'
                ORDER BY c.embedding <=> $2::vector
                LIMIT $3
                """,
                user_id,
                literal,
                limit,
            )
        return [_chunk_from_row(row) for row in rows]

    async def text_candidates(
        self, user_id: int, query: str, *, limit: int
    ) -> list[StoredChunk]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.id::text AS id, c.file_id::text AS file_id, c.user_id,
                       c.ord, c.page, c.content, f.filename
                FROM memory_chunks c
                JOIN memory_files f ON f.id = c.file_id
                WHERE c.user_id = $1 AND f.user_id = $1 AND f.status = 'ready'
                  AND c.tsv @@ plainto_tsquery('russian', $2)
                ORDER BY ts_rank(c.tsv, plainto_tsquery('russian', $2)) DESC
                LIMIT $3
                """,
                user_id,
                query,
                limit,
            )
        return [_chunk_from_row(row) for row in rows]

    async def summary(self, user_id: int) -> tuple[dict[str, int], int, int]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT status, count(*)::int AS n,
                       coalesce(sum(size_bytes), 0)::bigint AS bytes
                FROM memory_files WHERE user_id = $1 GROUP BY status
                """,
                user_id,
            )
            chunks = await conn.fetchval(
                "SELECT count(*)::int FROM memory_chunks WHERE user_id = $1",
                user_id,
            )
        counts = {str(row["status"]): int(row["n"]) for row in rows}
        total = sum(int(row["bytes"]) for row in rows)
        return counts, total, int(chunks or 0)

    async def delete_failed_before(self, before: datetime) -> list[str]:
        async with self._pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                """
                DELETE FROM memory_files
                WHERE status = 'failed' AND created_at < $1
                RETURNING s3_key
                """,
                before,
            )
        await self.publish_counts()
        return [str(row["s3_key"]) for row in rows]

    async def fail_stale_processing(self, before: datetime) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE memory_files
                SET status = 'failed', error_code = 'interrupted'
                WHERE (
                    status = 'processing'
                    AND (processing_at IS NULL OR processing_at < $1)
                ) OR (
                    status = 'queued' AND created_at < $1
                )
                """,
                before,
            )
        return _rowcount(status)

    async def fail_stale_facts(self, before: datetime) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE memory_files SET facts_status = 'failed'
                WHERE (
                    facts_status = 'processing'
                    AND (facts_processing_at IS NULL OR facts_processing_at < $1)
                ) OR (
                    facts_status = 'queued'
                    AND (facts_processing_at IS NULL OR facts_processing_at < $1)
                )
                """,
                before,
            )
        return _rowcount(status)

    async def stale_queued(self, before: datetime) -> list[StoredFile]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                _select_file(
                    "WHERE status = 'queued' "
                    "AND COALESCE(processing_at, created_at) < $1"
                ),
                before,
            )
        return [_file_from_row(row) for row in rows]

    async def stale_facts_queued(self, before: datetime) -> list[StoredFile]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                _select_file(
                    "WHERE facts_status = 'queued' "
                    "AND (facts_processing_at IS NULL OR facts_processing_at < $1)"
                ),
                before,
            )
        return [_file_from_row(row) for row in rows]

    async def note_ingest_requeued(
        self, user_id: int, file_id: str, at: datetime
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_files SET processing_at = $3
                WHERE id = $1::uuid AND user_id = $2 AND status = 'queued'
                """,
                uuid.UUID(file_id),
                user_id,
                at,
            )

    async def note_facts_requeued(
        self, user_id: int, file_id: str, at: datetime
    ) -> None:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_files SET facts_processing_at = $3
                WHERE id = $1::uuid AND user_id = $2 AND facts_status = 'queued'
                """,
                file_uuid,
                user_id,
                at,
            )

    async def s3_keys_among(self, keys: Sequence[str]) -> set[str]:
        """Какие из переданных ключей есть в базе. Полный список файлов не читается."""
        if not keys:
            return set()
        found: set[str] = set()
        async with self._pool.acquire() as conn:
            for offset in range(0, len(keys), 500):
                chunk = list(keys[offset : offset + 500])
                rows = await conn.fetch(
                    "SELECT s3_key FROM memory_files WHERE s3_key = ANY($1::text[])",
                    chunk,
                )
                found.update(str(row["s3_key"]) for row in rows)
        return found

    async def publish_counts(self) -> None:
        try:
            async with self._pool.acquire() as conn:
                files = await conn.fetchval(
                    "SELECT count(*)::int FROM memory_files WHERE status = 'ready'"
                )
                chunks = await conn.fetchval("SELECT count(*)::int FROM memory_chunks")
        except Exception as exc:
            logger.warning("memory_files_gauge_failed", error=type(exc).__name__)
            return
        _set_gauges(int(files or 0), int(chunks or 0))

    async def close(self) -> None:
        if self._owns_pool:
            await self._pool.close()


def _rowcount(status: str) -> int:
    tail = status.rsplit(" ", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _file_from_row(row: Any) -> StoredFile:
    ready = row["ready_at"]
    error = row["error_code"]
    return StoredFile(
        id=str(row["id"]),
        user_id=int(row["user_id"]),
        filename=str(row["filename"]),
        mime=str(row["mime"]),
        size_bytes=int(row["size_bytes"]),
        sha256=str(row["sha256"]),
        s3_key=str(row["s3_key"]),
        kind=str(row["kind"]),
        status=str(row["status"]),
        error_code=None if error is None else str(error),
        chunks_count=int(row["chunks_count"]),
        created_at=row["created_at"],
        ready_at=ready,
        facts_status=str(row["facts_status"]),
        facts_count=int(row["facts_count"]),
        processing_at=row["processing_at"],
        facts_processing_at=row["facts_processing_at"],
    )


def _chunk_from_row(row: Any) -> StoredChunk:
    page = row["page"]
    return StoredChunk(
        id=str(row["id"]),
        file_id=str(row["file_id"]),
        user_id=int(row["user_id"]),
        ord=int(row["ord"]),
        page=None if page is None else int(page),
        content=str(row["content"]),
        filename=str(row["filename"]),
    )


_bound: FileStore | None = None


def bind_file_store(store: FileStore | None) -> None:
    global _bound
    _bound = store


def current_file_store() -> FileStore | None:
    return _bound


def file_store_for(fact_store: object) -> PostgresFileStorage | None:
    """Тот же пул, что у фактов. Чужой объект — не хранилище файлов."""
    pool = getattr(fact_store, "_pool", None)
    dim = getattr(fact_store, "_dim", None)
    if pool is None or not isinstance(dim, int):
        return None
    from app.memory.storage import MemoryFactStorage

    if not isinstance(fact_store, MemoryFactStorage):
        return None
    return PostgresFileStorage(pool, dim=dim)


async def open_worker_memory() -> tuple[
    PostgresFileStorage | None, MemoryFactStorage | None
]:
    """Файлы и факты на одном пуле воркера. Миграции не запускаются.

    Пул закрывает хранилище файлов. Хранилище фактов тот же пул не закрывает.
    """
    files = await open_ingest_store()
    if files is None:
        return None, None
    from app.memory.storage import MemoryFactStorage

    return files, MemoryFactStorage(files.pool, dim=files.embedding_dim)


async def open_ingest_store() -> PostgresFileStorage | None:
    """Пул воркера без миграций. ``MEMORY_ENABLED=0`` соединение не открывает."""
    from app.infra.settings import get_settings

    settings = get_settings()
    if not settings.memory_enabled:
        return None
    url = settings.memory_db_url
    if not url:
        logger.warning("memory_db_skipped", reason="empty")
        return None
    pool: asyncpg.Pool | None = None
    try:
        pool = await asyncpg.create_pool(
            dsn=url,
            min_size=1,
            max_size=5,
            timeout=2.0,
            command_timeout=10.0,
        )
        logger.info("memory_ingest_db_ready")
        store = PostgresFileStorage(
            pool, dim=settings.memory_embedding_dim, owns_pool=True
        )
        await store.publish_counts()
        return store
    except SystemExit:
        raise
    except Exception as exc:
        if pool is not None:
            await pool.close()
        if settings.is_production:
            logger.error("memory_db_failed_fatal", error=type(exc).__name__)
            raise SystemExit(1) from exc
        logger.warning("memory_db_unavailable", error=type(exc).__name__)
        return None
