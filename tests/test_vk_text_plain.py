"""Исходящий текст без markdown и HTML, эмодзи на месте."""

from __future__ import annotations

from app.bot.vk_text import clip_max_text, split_max_text, to_plain


def test_plain_keeps_emoji_and_drops_markup() -> None:
    text = "**<b>Привет</b>** 🌤 [сайт](https://vk.com)"
    assert to_plain(text) == "Привет 🌤 сайт"
    assert "🌤" in clip_max_text(text, 20)


def test_plain_keeps_comparison_and_decodes_entities() -> None:
    assert to_plain("x <y> z &amp; &lt;b&gt;ok&lt;/b&gt;") == "x <y> z & ok"


def test_split_uses_plain_length() -> None:
    parts = split_max_text("**аб**в", 2)
    assert "".join(parts) == "абв"
    assert all(len(part) <= 2 for part in parts)
