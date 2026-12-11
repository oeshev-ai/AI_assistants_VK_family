"""Факты в Postgres. Любой запрос фильтрует ``user_id``.

Вектор уходит строкой ``'[...]'`` и приводится ``::vector`` в SQL.
Кодек asyncpg не регистрируем: размерность проверяем сами до записи.
"""

from __future__ import annotations

import copy
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Protocol

import asyncpg
import structlog

logger = structlog.get_logger("memory")

_FACT_MIN = 1
_FACT_MAX = 300
_SOURCE_KINDS = frozenset({"explicit", "dialogue", "file"})
_DECAY_KINDS = frozenset({"dialogue", "file"})


class MemoryFactMissing(LookupError):
    """Чужой, уже снятый или неизвестный факт. Запись не менялась."""


@dataclass(frozen=True, slots=True)
class NewFact:
    user_id: int
    fact: str
    embedding: tuple[float, ...]
    embedding_model: str
    source_kind: str
    source_ref: str | None = None
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class StoredFact:
    id: str
    user_id: int
    fact: str
    embedding: tuple[float, ...]
    embedding_model: str
    source_kind: str
    source_ref: str | None
    confidence: float
    status: str
    superseded_by: str | None
    created_at: datetime
    last_used_at: datetime


class FactStore(Protocol):
    async def add(self, new: NewFact, *, facts_limit: int) -> StoredFact: ...

    async def replace(
        self, old_id: str, new: NewFact, *, facts_limit: int
    ) -> StoredFact: ...

    async def list_active(self, user_id: int) -> list[StoredFact]: ...

    async def nearest(
        self,
        user_id: int,
        embedding: Sequence[float],
        *,
        limit: int,
        min_cosine: float,
    ) -> list[tuple[StoredFact, float]]: ...

    async def touch(self, user_id: int, fact_ids: Sequence[str]) -> None: ...

    async def delete(self, user_id: int, fact_id: str) -> bool: ...

    async def delete_all(self, user_id: int) -> int: ...

    async def summary(self, user_id: int) -> tuple[int, int]: ...

    async def delete_superseded_before(self, before: datetime) -> int: ...

    async def delete_stale_dialogue(self, before: datetime) -> int: ...

    async def close(self) -> None: ...


def vector_literal(values: Sequence[float], dim: int) -> str:
    """Длина и конечность до записи. Несовпадение — факт не пишется."""
    if len(values) != dim:
        raise ValueError("guard_embedding_dim")
    numbers = tuple(float(item) for item in values)
    if any(not math.isfinite(item) for item in numbers):
        raise ValueError("guard_embedding_value")
    return "[" + ",".join(repr(item) for item in numbers) + "]"


def parse_vector(value: object) -> tuple[float, ...]:
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("[") and raw.endswith("]"):
            raw = raw[1:-1]
        if not raw.strip():
            return ()
        return tuple(float(part) for part in raw.split(","))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(float(item) for item in value)
    raise ValueError("guard_embedding_value")


def _validate_fact(new: NewFact, dim: int) -> None:
    text = new.fact
    if not text.strip() or not _FACT_MIN <= len(text) <= _FACT_MAX:
        raise ValueError("guard_fact_length")
    if new.source_kind not in _SOURCE_KINDS:
        raise ValueError("guard_source_kind")
    if not new.embedding_model.strip():
        raise ValueError("guard_embedding_model")
    if not math.isfinite(new.confidence):
        raise ValueError("guard_confidence")
    vector_literal(new.embedding, dim)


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


def _parse_uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise MemoryFactMissing from exc


def _publish_active(count: int) -> None:
    """Счётчик активных фактов без их текста."""
    logger.debug("memory_facts_active", count=count)


def _rowcount(status: str) -> int:
    tail = status.rsplit(" ", 1)[-1]
    return int(tail) if tail.isdigit() else 0


class FakeMemoryStorage:
    """Память процесса для тестов. Те же правила изоляции, что у Postgres."""

    def __init__(
        self,
        *,
        dim: int = 1024,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._dim = dim
        self._rows: dict[str, StoredFact] = {}
        self.fail_after_supersede = False
        self._clock = clock or (lambda: datetime.now(UTC))

    async def add(self, new: NewFact, *, facts_limit: int) -> StoredFact:
        _validate_fact(new, self._dim)
        self._check_limit(facts_limit)

        def body() -> StoredFact:
            self._evict(new.user_id, facts_limit - 1)
            return self._insert(new, superseded_by=None)

        stored = self._mutate(body)
        _publish_active(self._active_total())
        return stored

    async def replace(
        self, old_id: str, new: NewFact, *, facts_limit: int
    ) -> StoredFact:
        _validate_fact(new, self._dim)
        self._check_limit(facts_limit)

        def body() -> StoredFact:
            current = self._rows.get(old_id)
            if (
                current is None
                or current.user_id != new.user_id
                or current.status != "active"
            ):
                raise MemoryFactMissing
            created = self._insert(new, superseded_by=None)
            self._rows[old_id] = replace(
                current, status="superseded", superseded_by=created.id
            )
            if self.fail_after_supersede:
                self.fail_after_supersede = False
                raise RuntimeError("insert failed")
            self._evict(new.user_id, facts_limit - 1, keep_id=created.id)
            return created

        stored = self._mutate(body)
        _publish_active(self._active_total())
        return stored

    async def list_active(self, user_id: int) -> list[StoredFact]:
        rows = [
            row
            for row in self._rows.values()
            if row.user_id == user_id and row.status == "active"
        ]
        return sorted(rows, key=lambda row: row.created_at, reverse=True)

    async def nearest(
        self,
        user_id: int,
        embedding: Sequence[float],
        *,
        limit: int,
        min_cosine: float,
    ) -> list[tuple[StoredFact, float]]:
        vector_literal(embedding, self._dim)
        # Двойник для тестов. Postgres ищет через ``<=>`` и HNSW, не так.
        scored: list[tuple[StoredFact, float]] = []
        for row in await self.list_active(user_id):
            score = _cosine(row.embedding, embedding)
            if score >= min_cosine:
                scored.append((row, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    async def touch(self, user_id: int, fact_ids: Sequence[str]) -> None:
        now = self._clock()
        wanted = set(fact_ids)
        for fact_id, row in list(self._rows.items()):
            if fact_id in wanted and row.user_id == user_id and row.status == "active":
                self._rows[fact_id] = replace(row, last_used_at=now)

    async def delete(self, user_id: int, fact_id: str) -> bool:
        row = self._rows.get(fact_id)
        if row is None or row.user_id != user_id:
            return False
        del self._rows[fact_id]
        _publish_active(self._active_total())
        return True

    async def delete_all(self, user_id: int) -> int:
        doomed = [
            fact_id for fact_id, row in self._rows.items() if row.user_id == user_id
        ]
        for fact_id in doomed:
            del self._rows[fact_id]
        _publish_active(self._active_total())
        return len(doomed)

    async def summary(self, user_id: int) -> tuple[int, int]:
        active = superseded = 0
        for row in self._rows.values():
            if row.user_id != user_id:
                continue
            if row.status == "active":
                active += 1
            elif row.status == "superseded":
                superseded += 1
        return active, superseded

    async def delete_superseded_before(self, before: datetime) -> int:
        """Старые замещённые факты диалога и файлов. Явные остаются."""
        drop = [
            fact_id
            for fact_id, row in self._rows.items()
            if row.status == "superseded"
            and row.source_kind in _DECAY_KINDS
            and row.created_at < before
        ]
        for fact_id in drop:
            del self._rows[fact_id]
        if drop:
            _publish_active(self._active_total())
        return len(drop)

    async def delete_stale_dialogue(self, before: datetime) -> int:
        drop = [
            fact_id
            for fact_id, row in self._rows.items()
            if row.status == "active"
            and row.source_kind in _DECAY_KINDS
            and row.last_used_at < before
        ]
        for fact_id in drop:
            del self._rows[fact_id]
        if drop:
            _publish_active(self._active_total())
        return len(drop)

    async def close(self) -> None:
        return None

    def _insert(self, new: NewFact, *, superseded_by: str | None) -> StoredFact:
        now = self._clock()
        fact_id = str(uuid.uuid4())
        stored = StoredFact(
            id=fact_id,
            user_id=new.user_id,
            fact=new.fact,
            embedding=tuple(new.embedding),
            embedding_model=new.embedding_model,
            source_kind=new.source_kind,
            source_ref=new.source_ref,
            confidence=new.confidence,
            status="active",
            superseded_by=superseded_by,
            created_at=now,
            last_used_at=now,
        )
        self._rows[fact_id] = stored
        return stored

    def _evict(self, user_id: int, keep: int, *, keep_id: str | None = None) -> None:
        active = [
            row
            for row in self._rows.values()
            if row.user_id == user_id and row.status == "active" and row.id != keep_id
        ]
        overflow = len(active) - keep
        if overflow <= 0:
            return
        active.sort(key=lambda row: (row.last_used_at, row.created_at, row.id))
        for row in active[:overflow]:
            self._rows[row.id] = replace(row, status="superseded", superseded_by=None)

    def _active_total(self) -> int:
        return sum(1 for row in self._rows.values() if row.status == "active")

    def _mutate(self, body):  # type: ignore[no-untyped-def]
        snapshot = copy.deepcopy(self._rows)
        try:
            return body()
        except Exception:
            self._rows = snapshot
            raise

    @staticmethod
    def _check_limit(facts_limit: int) -> None:
        if facts_limit < 1:
            raise ValueError("guard_facts_limit")


_INSERT = """
INSERT INTO memory_facts (
  id, user_id, fact, embedding, embedding_model, source_kind, source_ref,
  confidence, status, created_at, last_used_at
) VALUES (
  $1::uuid, $2, $3, $4::vector, $5, $6, $7, $8, 'active', $9, $9
)
"""

_ACTIVE = """
SELECT id::text AS id, user_id, fact, embedding::text AS embedding,
       embedding_model, source_kind, source_ref, confidence, status,
       superseded_by::text AS superseded_by, created_at, last_used_at
FROM memory_facts
WHERE user_id = $1 AND status = 'active'
ORDER BY created_at DESC
"""

_OLDEST = """
SELECT id::text AS id
FROM memory_facts
WHERE user_id = $1 AND status = 'active'
ORDER BY last_used_at ASC, created_at ASC, id ASC
"""

_SUPERSEDE_IDS = """
UPDATE memory_facts
SET status = 'superseded'
WHERE user_id = $1 AND status = 'active' AND id = ANY($2::uuid[])
"""

_SUPERSEDE_ONE = """
UPDATE memory_facts
SET status = 'superseded', superseded_by = $3::uuid
WHERE id = $1::uuid AND user_id = $2 AND status = 'active'
"""


class MemoryFactStorage:
    """Пул asyncpg. Снаружи векторы уже проверены по длине модели."""

    def __init__(self, pool: asyncpg.Pool, *, dim: int) -> None:
        self._pool = pool
        self._dim = dim

    async def add(self, new: NewFact, *, facts_limit: int) -> StoredFact:
        _validate_fact(new, self._dim)
        if facts_limit < 1:
            raise ValueError("guard_facts_limit")
        stored = _stored_from_new(new)
        async with self._pool.acquire() as conn, conn.transaction():
            await _evict_sql(conn, new.user_id, facts_limit - 1)
            await conn.execute(_INSERT, *_insert_args(stored))
        await self.publish_active()
        return stored

    async def replace(
        self, old_id: str, new: NewFact, *, facts_limit: int
    ) -> StoredFact:
        _validate_fact(new, self._dim)
        if facts_limit < 1:
            raise ValueError("guard_facts_limit")
        old_uuid = _parse_uuid(old_id)
        stored = _stored_from_new(new)
        async with self._pool.acquire() as conn, conn.transaction():
            status = await conn.execute(
                _SUPERSEDE_ONE, old_uuid, new.user_id, uuid.UUID(stored.id)
            )
            if _rowcount(status) != 1:
                raise MemoryFactMissing
            await _evict_sql(conn, new.user_id, facts_limit - 1, keep_id=stored.id)
            await conn.execute(_INSERT, *_insert_args(stored))
        await self.publish_active()
        return stored

    async def list_active(self, user_id: int) -> list[StoredFact]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(_ACTIVE, user_id)
        return [_stored_from_row(row) for row in rows]

    async def nearest(
        self,
        user_id: int,
        embedding: Sequence[float],
        *,
        limit: int,
        min_cosine: float,
    ) -> list[tuple[StoredFact, float]]:
        literal = vector_literal(embedding, self._dim)
        # ``memory_facts_hnsw`` (cosine) обслуживает ORDER BY ``<=>`` LIMIT.
        # При ≤200 фактах на пользователя планировщик может обойтись без
        # индекса; косинус в Python здесь не считается.
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id::text AS id, user_id, fact, embedding::text AS embedding,
                       embedding_model, source_kind, source_ref, confidence, status,
                       superseded_by::text AS superseded_by, created_at, last_used_at,
                       1 - (embedding <=> $2::vector) AS cosine
                FROM memory_facts
                WHERE user_id = $1 AND status = 'active'
                  AND 1 - (embedding <=> $2::vector) >= $3
                ORDER BY embedding <=> $2::vector
                LIMIT $4
                """,
                user_id,
                literal,
                min_cosine,
                limit,
            )
        return [(_stored_from_row(row), float(row["cosine"])) for row in rows]

    async def touch(self, user_id: int, fact_ids: Sequence[str]) -> None:
        ids = _uuid_list(fact_ids)
        if not ids:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_facts
                SET last_used_at = now()
                WHERE user_id = $1 AND status = 'active' AND id = ANY($2::uuid[])
                """,
                user_id,
                ids,
            )

    async def delete(self, user_id: int, fact_id: str) -> bool:
        try:
            fact_uuid = _parse_uuid(fact_id)
        except MemoryFactMissing:
            return False
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM memory_facts WHERE user_id = $1 AND id = $2::uuid",
                user_id,
                fact_uuid,
            )
        removed = _rowcount(status) == 1
        if removed:
            await self.publish_active()
        return removed

    async def delete_all(self, user_id: int) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM memory_facts WHERE user_id = $1",
                user_id,
            )
        removed = _rowcount(status)
        await self.publish_active()
        return removed

    async def summary(self, user_id: int) -> tuple[int, int]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT status, count(*)::int AS n
                FROM memory_facts WHERE user_id = $1 GROUP BY status
                """,
                user_id,
            )
        active = superseded = 0
        for row in rows:
            if str(row["status"]) == "active":
                active = int(row["n"])
            elif str(row["status"]) == "superseded":
                superseded = int(row["n"])
        return active, superseded

    async def delete_superseded_before(self, before: datetime) -> int:
        """Старые замещённые факты диалога и файлов. Явные остаются."""
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                DELETE FROM memory_facts
                WHERE status = 'superseded'
                  AND source_kind IN ('dialogue', 'file')
                  AND created_at < $1
                """,
                before,
            )
        removed = _rowcount(status)
        if removed:
            await self.publish_active()
        return removed

    async def delete_stale_dialogue(self, before: datetime) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                """
                DELETE FROM memory_facts
                WHERE status = 'active'
                  AND source_kind IN ('dialogue', 'file')
                  AND last_used_at < $1
                """,
                before,
            )
        removed = _rowcount(status)
        if removed:
            await self.publish_active()
        return removed

    async def publish_active(self) -> None:
        """Общее число активных фактов. Ошибка gauge не мешает уже записанному факту."""
        try:
            async with self._pool.acquire() as conn:
                count = await conn.fetchval(
                    "SELECT count(*)::int FROM memory_facts WHERE status = 'active'"
                )
        except Exception as exc:
            logger.warning("memory_facts_gauge_failed", error=type(exc).__name__)
            return
        _publish_active(int(count or 0))

    async def close(self) -> None:
        await self._pool.close()


def _stored_from_new(new: NewFact) -> StoredFact:
    now = datetime.now(UTC)
    return StoredFact(
        id=str(uuid.uuid4()),
        user_id=new.user_id,
        fact=new.fact,
        embedding=tuple(float(item) for item in new.embedding),
        embedding_model=new.embedding_model,
        source_kind=new.source_kind,
        source_ref=new.source_ref,
        confidence=new.confidence,
        status="active",
        superseded_by=None,
        created_at=now,
        last_used_at=now,
    )


def _insert_args(stored: StoredFact) -> tuple[object, ...]:
    return (
        uuid.UUID(stored.id),
        stored.user_id,
        stored.fact,
        vector_literal(stored.embedding, len(stored.embedding)),
        stored.embedding_model,
        stored.source_kind,
        stored.source_ref,
        stored.confidence,
        stored.created_at,
    )


def _stored_from_row(row: Any) -> StoredFact:
    superseded = row["superseded_by"]
    return StoredFact(
        id=str(row["id"]),
        user_id=int(row["user_id"]),
        fact=str(row["fact"]),
        embedding=parse_vector(row["embedding"]),
        embedding_model=str(row["embedding_model"]),
        source_kind=str(row["source_kind"]),
        source_ref=None if row["source_ref"] is None else str(row["source_ref"]),
        confidence=float(row["confidence"]),
        status=str(row["status"]),
        superseded_by=None if superseded is None else str(superseded),
        created_at=row["created_at"],
        last_used_at=row["last_used_at"],
    )


def _uuid_list(fact_ids: Sequence[str]) -> list[uuid.UUID]:
    parsed: list[uuid.UUID] = []
    for fact_id in fact_ids:
        try:
            parsed.append(uuid.UUID(fact_id))
        except ValueError:
            continue
    return parsed


async def _evict_sql(
    conn: Any, user_id: int, keep: int, *, keep_id: str | None = None
) -> None:
    rows = await conn.fetch(_OLDEST, user_id)
    ids = [str(row["id"]) for row in rows if str(row["id"]) != keep_id]
    overflow = ids[: max(0, len(ids) - keep)]
    if not overflow:
        return
    await conn.execute(
        _SUPERSEDE_IDS,
        user_id,
        [uuid.UUID(fact_id) for fact_id in overflow],
    )


async def open_fact_store() -> MemoryFactStorage | None:
    """Пул и миграции, если память включена. В production сбой — ``SystemExit``.

    ``MEMORY_ENABLED=0`` не открывает соединение. Текст ошибки драйвера в лог
    не пишем: в нём бывает URL с паролем.
    """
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
        from app.memory.migrate import apply_migrations

        async with pool.acquire() as conn:
            applied = await apply_migrations(conn)
        logger.info("memory_db_ready", migrations=len(applied))
        store = MemoryFactStorage(pool, dim=settings.memory_embedding_dim)
        await store.publish_active()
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
