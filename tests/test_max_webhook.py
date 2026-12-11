"""Секрет Callback сравнивается целиком, короткий секрет не принимается."""

from __future__ import annotations

from app.vk.webhook import secret_is_valid, secrets_match


def test_secret_charset() -> None:
    assert secret_is_valid("abcde")
    assert secret_is_valid("A1_b-c")
    assert not secret_is_valid("ab")
    assert not secret_is_valid("has space")


def test_secrets_match_constant_time() -> None:
    assert secrets_match("secret", "secret")
    assert not secrets_match("secret", "Secret")
    assert not secrets_match("short", "longer1")
