"""Лимиты inline VK и круговой payload callback."""

from __future__ import annotations

import json

import pytest

from app.vk.errors import VkKeyboardError
from app.vk.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    keyboard_attachment,
)


def test_keyboard_round_trip_keeps_callback_data() -> None:
    markup = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Персоны", callback_data="menu:assistants"),
                InlineKeyboardButton(
                    text="Готово", callback_data="ok", style="success"
                ),
            ]
        ]
    )
    attachment = keyboard_attachment(markup)
    assert attachment is not None
    assert attachment["inline"] is True
    action = attachment["buttons"][0][0]["action"]
    assert json.loads(action["payload"]) == {"d": "menu:assistants"}
    assert attachment["buttons"][0][1]["color"] == "positive"


def test_persistent_menu_is_under_the_input() -> None:
    markup = InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Персоны", callback_data="menu:assistants")]
        ],
        persistent=True,
    )
    attachment = keyboard_attachment(markup)
    assert attachment is not None
    assert attachment["inline"] is False
    assert attachment["one_time"] is False
    action = attachment["buttons"][0][0]["action"]
    assert action["type"] == "callback"
    assert json.loads(action["payload"]) == {"d": "menu:assistants"}


def test_label_is_clipped_to_40() -> None:
    markup = InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="я" * 50, callback_data="x")]]
    )
    attachment = keyboard_attachment(markup)
    assert attachment is not None
    label = attachment["buttons"][0][0]["action"]["label"]
    assert len(label) == 40
    assert label.endswith("…")


def test_too_many_buttons_raise() -> None:
    row = [
        InlineKeyboardButton(text=str(index), callback_data=str(index))
        for index in range(6)
    ]
    with pytest.raises(VkKeyboardError):
        InlineKeyboardMarkup(inline_keyboard=[row])


def test_too_many_rows_raise() -> None:
    rows = [
        [InlineKeyboardButton(text=str(index), callback_data=str(index))]
        for index in range(7)
    ]
    with pytest.raises(VkKeyboardError):
        InlineKeyboardMarkup(inline_keyboard=rows)
