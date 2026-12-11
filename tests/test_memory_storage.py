"""Изоляция фактов, транзакция replace и вытеснение без живого Postgres."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.memory.storage import (
    FakeMemoryStorage,
    MemoryFactMissing,
    MemoryFactStorage,
    NewFact,
    open_fact_store,
    vector_literal,
)

_DIM = 3


def _new(
    user_id: int, fact: str, embedding: tuple[float, ...] | None = None
) -> NewFact:
    return NewFact(
        user_id=user_id,
        fact=fact,
        embedding=embedding or (1.0, 0.0, 0.0),
        embedding_model="baai/bge-m3",
        source_kind="explicit",
    )


async def test_users_cannot_see_replace_or_delete_each_other() -> None:
    store = FakeMemoryStorage(dim=_DIM)
    own = await store.add(_new(1, "Пользователь любит чай"), facts_limit=10)
    other = await store.add(_new(2, "Пользователь любит кофе"), facts_limit=10)

    assert [row.fact for row in await store.list_active(1)] == [own.fact]
    assert await store.delete(1, other.id) is False
    assert await store.delete_all(1) == 1
    assert [row.id for row in await store.list_active(2)] == [other.id]

    with pytest.raises(MemoryFactMissing):
        await store.replace(other.id, _new(1, "Пользователь пьёт воду"), facts_limit=10)
    assert (await store.list_active(2))[0].status == "active"


async def test_replace_is_transactional() -> None:
    store = FakeMemoryStorage(dim=_DIM)
    old = await store.add(_new(1, "Пользователь живёт в Перми"), facts_limit=10)
    store.fail_after_supersede = True
    with pytest.raises(RuntimeError, match="insert failed"):
        await store.replace(
            old.id, _new(1, "Пользователь живёт в Казани"), facts_limit=10
        )
    active = await store.list_active(1)
    assert [row.id for row in active] == [old.id]
    assert active[0].status == "active"
    assert active[0].superseded_by is None

    created = await store.replace(
        old.id, _new(1, "Пользователь живёт в Казани"), facts_limit=10
    )
    assert created.status == "active"
    saved = store._rows[old.id]
    assert saved.status == "superseded"
    assert saved.superseded_by == created.id


async def test_limit_evicts_least_recently_used() -> None:
    moment = {"at": datetime(2026, 1, 1, tzinfo=UTC)}
    store = FakeMemoryStorage(dim=_DIM, clock=lambda: moment["at"])
    first = await store.add(_new(1, "Пользователь знает Python"), facts_limit=2)
    moment["at"] = datetime(2026, 1, 2, tzinfo=UTC)
    second = await store.add(_new(1, "Пользователь знает Go"), facts_limit=2)
    moment["at"] = datetime(2026, 1, 3, tzinfo=UTC)
    await store.touch(1, [first.id])
    moment["at"] = datetime(2026, 1, 4, tzinfo=UTC)
    third = await store.add(_new(1, "Пользователь знает Rust"), facts_limit=2)

    active = {row.id for row in await store.list_active(1)}
    assert active == {first.id, third.id}
    assert store._rows[second.id].status == "superseded"
    assert store._rows[second.id].superseded_by is None
    assert await store.delete_all(2) == 0


async def test_nearest_stays_inside_user() -> None:
    store = FakeMemoryStorage(dim=_DIM)
    await store.add(_new(1, "Пользователь любит чай", (1.0, 0.0, 0.0)), facts_limit=10)
    await store.add(_new(2, "Пользователь любит кофе", (1.0, 0.0, 0.0)), facts_limit=10)
    found = await store.nearest(1, (1.0, 0.0, 0.0), limit=8, min_cosine=0.35)
    assert [row.user_id for row, _score in found] == [1]


def test_vector_literal_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="guard_embedding_dim"):
        vector_literal((1.0, 2.0), 3)
    with pytest.raises(ValueError, match="guard_embedding_value"):
        vector_literal((1.0, float("nan"), 0.0), 3)


class _Conn:
    def __init__(self, update_status: str = "UPDATE 1") -> None:
        self.queries: list[tuple[str, tuple[object, ...]]] = []
        self._update_status = update_status

    def transaction(self) -> _Conn:
        return self

    async def __aenter__(self) -> _Conn:
        return self

    async def __aexit__(self, *_exc: object) -> bool:
        return False

    def acquire(self) -> _Conn:
        return self

    async def execute(self, query: str, *args: object) -> str:
        self.queries.append((query, args))
        if "UPDATE" in query:
            return self._update_status
        if query.lstrip().startswith("DELETE"):
            return "DELETE 1"
        return "INSERT 0 1"

    async def fetch(self, query: str, *args: object) -> list[object]:
        self.queries.append((query, args))
        return []

    async def close(self) -> None:
        return None


async def test_sql_always_filters_by_user() -> None:
    conn = _Conn()
    store = MemoryFactStorage(conn, dim=_DIM)  # type: ignore[arg-type]
    await store.add(_new(7, "Пользователь ведёт блог"), facts_limit=10)
    await store.delete(7, "00000000-0000-0000-0000-000000000001")
    for query, args in conn.queries:
        assert "user_id" in query
        assert 7 in args

    missing = _Conn(update_status="UPDATE 0")
    other = MemoryFactStorage(missing, dim=_DIM)  # type: ignore[arg-type]
    with pytest.raises(MemoryFactMissing):
        await other.replace(
            "00000000-0000-0000-0000-000000000002",
            _new(7, "Пользователь ведёт канал"),
            facts_limit=10,
        )


async def test_disabled_memory_does_not_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "0")

    async def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("pool")

    monkeypatch.setattr("app.memory.storage.asyncpg.create_pool", forbidden)
    assert await open_fact_store() is None


async def test_unreachable_db_exits_only_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "postgresql://postgres:secret@postgres:5432/memory"

    async def down(*_args: object, **_kwargs: object) -> None:
        raise OSError("connect")

    monkeypatch.setattr("app.memory.storage.asyncpg.create_pool", down)
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("MEMORY_DB_URL", url)
    monkeypatch.setenv("ENVIRONMENT", "development")
    assert await open_fact_store() is None

    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(SystemExit):
        await open_fact_store()
