"""Каждый код VK из таблицы ошибок становится своим классом."""

from __future__ import annotations

import pytest

from app.vk.errors import (
    ERROR_CODE_CLASS,
    VkAuthError,
    VkBadRequest,
    VkCantEditKind,
    VkEditTooOld,
    VkFloodError,
    VkPermissionError,
    error_from_payload,
)


@pytest.mark.parametrize(
    ("code", "cls"),
    [
        (5, VkAuthError),
        (6, VkFloodError),
        (9, VkFloodError),
        (100, VkBadRequest),
        (900, VkPermissionError),
        (901, VkPermissionError),
        (902, VkPermissionError),
        (909, VkEditTooOld),
        (911, VkBadRequest),
        (914, VkBadRequest),
        (920, VkCantEditKind),
        (946, VkBadRequest),
        (979, VkPermissionError),
    ],
)
def test_error_code_maps_to_class(code: int, cls: type[Exception]) -> None:
    exc = error_from_payload({"error_code": code, "error_msg": "boom"})
    assert isinstance(exc, cls)
    assert exc.error_code == code
    assert ERROR_CODE_CLASS[code] is cls


def test_unknown_code_is_bad_request() -> None:
    exc = error_from_payload({"error_code": 1234, "error_msg": "x"})
    assert isinstance(exc, VkBadRequest)
