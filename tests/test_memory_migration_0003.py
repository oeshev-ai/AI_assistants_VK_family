"""Миграция 0003 режется построчно и не содержит dollar-quoting."""

from __future__ import annotations

from pathlib import Path

from app.memory.migrate import migration_statements


def test_migration_0003_is_plain_statements() -> None:
    sql = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "memory"
        / "migrations"
        / "0003_vision_decay.sql"
    ).read_text(encoding="utf-8")
    parts = migration_statements(sql)
    assert len(parts) == 5
    assert "DROP CONSTRAINT memory_files_kind_check" in parts[0]
    assert "'vision'" in parts[1]
    assert "'scan'" in parts[1]
    assert "memory_facts_decay" in parts[2]
    assert "memory_facts_superseded" in parts[3]
    assert "memory_files_failed" in parts[4]
    assert "$$" not in sql
