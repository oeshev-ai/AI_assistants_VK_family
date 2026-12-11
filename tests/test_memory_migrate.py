"""Раннер миграций на double: порядок, транзакция, повтор без эффекта."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.memory.migrate import _version, apply_migrations, migration_statements


class _Tx:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _Conn:
        self._conn.pending_sql = []
        self._conn.pending_version = None
        return self._conn

    async def __aexit__(self, exc_type: object, *_rest: object) -> bool:
        if exc_type is None and self._conn.pending_version is not None:
            self._conn.versions.add(self._conn.pending_version)
            self._conn.applied.extend(self._conn.pending_sql)
        self._conn.pending_sql = []
        self._conn.pending_version = None
        return False


class _Conn:
    def __init__(self, *, fail_on: str = "") -> None:
        self.versions: set[int] = set()
        self.applied: list[str] = []
        self.pending_sql: list[str] = []
        self.pending_version: int | None = None
        self.fail_on = fail_on

    def transaction(self) -> _Tx:
        return _Tx(self)

    async def execute(self, query: str, *args: object) -> str:
        if self.fail_on and self.fail_on in query:
            raise RuntimeError("migration failed")
        if "INSERT INTO schema_migrations" in query:
            self.pending_version = int(args[0])  # type: ignore[arg-type]
            return "INSERT 0 1"
        if "schema_migrations" in query:
            return "CREATE TABLE"
        self.pending_sql.append(query)
        return "OK"

    async def fetch(self, query: str, *_args: object) -> list[dict[str, int]]:
        assert "schema_migrations" in query
        return [{"version": version} for version in sorted(self.versions)]


def _write(directory: Path, name: str, sql: str) -> None:
    directory.joinpath(name).write_text(sql, encoding="utf-8")


def test_version_reads_record_that_is_not_a_mapping() -> None:
    class _Record:
        def __getitem__(self, key: str) -> int:
            if key != "version":
                raise KeyError(key)
            return 1

    assert _version(_Record()) == 1
    assert _version({"version": 2}) == 2
    with pytest.raises(TypeError, match="schema_migrations row"):
        _version(object())


async def test_apply_is_ordered_and_idempotent(tmp_path: Path) -> None:
    _write(tmp_path, "0002_later.sql", "CREATE TABLE later (id int);\n")
    _write(tmp_path, "0001_init.sql", "CREATE TABLE earlier (id int);\n")
    conn = _Conn()
    assert await apply_migrations(conn, tmp_path) == [1, 2]
    assert "earlier" in conn.applied[0]
    assert "later" in conn.applied[1]
    assert await apply_migrations(conn, tmp_path) == []
    assert len(conn.applied) == 2


async def test_failed_migration_does_not_stick(tmp_path: Path) -> None:
    _write(tmp_path, "0001_init.sql", "SELECT boom;\n")
    conn = _Conn(fail_on="boom")
    with pytest.raises(RuntimeError, match="migration failed"):
        await apply_migrations(conn, tmp_path)
    assert conn.versions == set()
    conn.fail_on = ""
    assert await apply_migrations(conn, tmp_path) == [1]
    assert conn.versions == {1}


def test_dollar_quoting_is_rejected() -> None:
    sql = (
        "CREATE FUNCTION touch() RETURNS trigger AS $$\n"
        "BEGIN\n"
        "  NEW.updated_at = now();\n"
        "  RETURN NEW;\n"
        "END;\n"
        "$$ LANGUAGE plpgsql;\n"
    )
    with pytest.raises(ValueError, match="dollar-quoting"):
        migration_statements(sql)


def test_init_migration_fixes_dimension_and_user_index() -> None:
    sql = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "memory"
        / "migrations"
        / "0001_init.sql"
    ).read_text(encoding="utf-8")
    statements = migration_statements(sql)
    assert any("vector(1024)" in item for item in statements)
    assert any("memory_facts_user_active" in item for item in statements)
    assert all(item.rstrip().endswith(";") for item in statements)
