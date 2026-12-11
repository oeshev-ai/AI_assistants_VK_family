"""Нарезка текста на фрагменты фиксированного бюджета.

Граница — абзац, затем предложение, затем слово. Слово пополам не режем:
длинное слово уходит в свой фрагмент целиком, даже если он чуть больше цели.
Перекрытие берётся с конца предыдущего фрагмента и начинается с целого слова.
"""

from __future__ import annotations

import re

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")


class TooManyChunks(Exception):
    """Фрагментов больше ``MEMORY_MAX_CHUNKS_PER_FILE``."""


def chunk_pages(
    pages: list[tuple[int | None, str]],
    *,
    target_chars: int,
    overlap_chars: int,
    max_chunks: int,
) -> list[tuple[int, int | None, str]]:
    """Список ``(ord, page, text)``. Пустые страницы пропускаются.

    ``page`` — страница, с которой начался новый текст фрагмента.
    """
    if target_chars < 1:
        raise ValueError("guard_chunk_target")
    if max_chunks < 1:
        raise ValueError("guard_chunk_limit")
    overlap = min(max(0, overlap_chars), target_chars - 1)
    units = _units(pages, target_chars)
    packed = _pack(units, target_chars, overlap)
    if len(packed) > max_chunks:
        raise TooManyChunks
    return [(index, page, text) for index, (page, text) in enumerate(packed)]


def _units(
    pages: list[tuple[int | None, str]], target: int
) -> list[tuple[int | None, str]]:
    units: list[tuple[int | None, str]] = []
    for page, raw in pages:
        text = raw.strip()
        if not text:
            continue
        for paragraph in _PARAGRAPH.split(text):
            piece = paragraph.strip()
            if not piece:
                continue
            if len(piece) <= target:
                units.append((page, piece))
                continue
            units.extend((page, part) for part in _split_long(piece, target))
    return units


def _split_long(text: str, target: int) -> list[str]:
    parts: list[str] = []
    buffer = ""
    for sentence in _SENTENCE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > target:
            if buffer:
                parts.append(buffer)
                buffer = ""
            parts.extend(_split_words(sentence, target))
            continue
        if buffer and len(buffer) + 1 + len(sentence) > target:
            parts.append(buffer)
            buffer = sentence
        elif buffer:
            buffer = f"{buffer} {sentence}"
        else:
            buffer = sentence
    if buffer:
        parts.append(buffer)
    return parts


def _split_words(text: str, target: int) -> list[str]:
    parts: list[str] = []
    buffer = ""
    for word in text.split():
        if not word:
            continue
        if buffer and len(buffer) + 1 + len(word) > target:
            parts.append(buffer)
            buffer = word
        elif buffer:
            buffer = f"{buffer} {word}"
        else:
            buffer = word
    if buffer:
        parts.append(buffer)
    return parts


def _pack(
    units: list[tuple[int | None, str]],
    target: int,
    overlap: int,
) -> list[tuple[int | None, str]]:
    packed: list[tuple[int | None, str]] = []
    current_page: int | None = None
    current = ""
    for page, unit in units:
        if not current:
            current_page = page
            current = unit
            continue
        if len(current) + 2 + len(unit) <= target:
            current = f"{current}\n\n{unit}"
            continue
        packed.append((current_page, current))
        tail = _tail(current, overlap)
        current_page = page
        current = f"{tail}\n\n{unit}".strip() if tail else unit
    if current:
        packed.append((current_page, current))
    return packed


def _tail(text: str, overlap: int) -> str:
    """Хвост ровно с границы слова. Середина слова в начало следующего не попадает."""
    if overlap <= 0:
        return ""
    if len(text) <= overlap:
        return text.strip()
    start = len(text) - overlap
    if start > 0 and not text[start - 1].isspace():
        space = text.rfind(" ", 0, start + 1)
        start = 0 if space < 0 else space + 1
    return text[start:].strip()
