"""Миграция 0004 режется построчно и не содержит dollar-quoting."""

from __future__ import annotations

from pathlib import Path

from app.memory.migrate import migration_statements


def test_migration_0004_is_plain_statements() -> None:
    sql = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "memory"
        / "migrations"
        / "0004_facts_docx.sql"
    ).read_text(encoding="utf-8")
    parts = migration_statements(sql)
    assert len(parts) == 7
    assert "DROP CONSTRAINT memory_files_kind_check" in parts[0]
    assert "'docx'" in parts[1]
    assert "facts_status" in parts[2]
    assert "facts_count" in parts[3]
    assert "DROP CONSTRAINT memory_facts_source_kind_check" in parts[4]
    assert "'file'" in parts[5]
    assert "memory_files_facts" in parts[6]
    assert "$$" not in sql
