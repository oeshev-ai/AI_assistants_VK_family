"""Текст VK: без parse_mode, markdown и HTML снимаются, эмодзи остаются."""

from __future__ import annotations

import html
import re

# Только теги, которые бот сам мог вставить. «x <y> z» остаётся текстом.
_HTML = re.compile(
    r"</?(?:b|strong|i|em|u|s|strike|del|code|pre|a|br|p|span|tg-emoji)\b[^>]*>",
    re.IGNORECASE,
)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKERS = ("**", "__", "~~", "`")


def to_plain(text: str) -> str:
    """Плоский текст для ``messages.send`` / ``messages.edit``."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = _HTML.sub("", cleaned)
    cleaned = _LINK.sub(r"\1", cleaned)
    for marker in _MARKERS:
        cleaned = cleaned.replace(marker, "")
    return cleaned
