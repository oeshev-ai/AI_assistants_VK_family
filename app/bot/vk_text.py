"""Длина и вид текста для VK.

Чанки ответа — 4000 символов, как раньше. Правка сообщения — не длиннее
4096, отправка целиком — не длиннее 9000. Разметки у VK нет.
"""

from __future__ import annotations

from app.vk.plain import to_plain

# Нарезка ответа. Потолок send — отдельно, чанки не раздуваем до 9000.
MAX_TEXT_LIMIT = 4000
MAX_TEXT_SAFE = 3900
VK_EDIT_TEXT_LIMIT = 4096
VK_SEND_TEXT_LIMIT = 9000


def max_text_units(text: str) -> int:
    """Длина в символах Unicode."""
    return len(text)


def clip_max_text(text: str, limit: int = MAX_TEXT_SAFE) -> str:
    """Префикс не длиннее ``limit`` символов."""
    if limit <= 0 or not text:
        return ""
    plain = to_plain(text)
    if len(plain) <= limit:
        return plain
    return plain[:limit]


def split_max_text(text: str, limit: int = MAX_TEXT_SAFE) -> list[str]:
    """Режет плоский текст на куски не длиннее ``limit`` символов."""
    if limit <= 0 or not text:
        return []
    plain = to_plain(text)
    return [plain[index : index + limit] for index in range(0, len(plain), limit)]
