"""Границы чанков: слово, перекрытие, страница, потолок числа фрагментов."""

from __future__ import annotations

import pytest

from app.memory.chunking import TooManyChunks, chunk_pages


def test_chunks_keep_word_bounds_and_overlap() -> None:
    text = "alpha beta gamma delta epsilon zeta"
    chunks = chunk_pages(
        [(None, text)],
        target_chars=20,
        overlap_chars=8,
        max_chunks=10,
    )
    assert len(chunks) >= 2
    for _ord, _page, body in chunks:
        assert not body.startswith(" ")
        assert body.split()[0] in text.split()
    assert "delta" in chunks[1][2]
    assert chunks[1][2].split()[0] in text.split()


def test_page_is_kept_on_the_chunk() -> None:
    chunks = chunk_pages(
        [(1, "Первая страница текста."), (3, "Третья страница другая.")],
        target_chars=30,
        overlap_chars=0,
        max_chunks=10,
    )
    pages = [page for _ord, page, _text in chunks]
    assert 1 in pages
    assert 3 in pages
    assert chunks[0][0] == 0


def test_too_many_chunks_raises() -> None:
    with pytest.raises(TooManyChunks):
        chunk_pages(
            [(None, "один два три четыре пять шесть")],
            target_chars=8,
            overlap_chars=0,
            max_chunks=1,
        )
