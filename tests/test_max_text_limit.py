"""Лимит MAX считается в символах Unicode."""

from __future__ import annotations

import json

import pytest

from app.bot import runtime, text_delivery
from app.bot.models import _fit_screen
from app.bot.vk_text import (
    MAX_TEXT_LIMIT,
    MAX_TEXT_SAFE,
    clip_max_text,
    max_text_units,
    split_max_text,
    to_plain,
)
from app.vk.errors import SendMessage, VkBadRequest, VkRetryAfter

EMOJI = "😀"


def _too_long(text: str) -> VkBadRequest:
    return VkBadRequest(
        method=SendMessage(chat_id=1, text=text),
        message="Bad Request: message is too long",
    )


def test_emoji_is_one_character() -> None:
    assert len(EMOJI) == 1
    assert max_text_units(EMOJI) == 1
    assert MAX_TEXT_SAFE < MAX_TEXT_LIMIT


def test_clip_stays_under_character_limit() -> None:
    text = EMOJI * MAX_TEXT_LIMIT
    assert len(text) == MAX_TEXT_LIMIT
    clipped = clip_max_text(text)
    assert max_text_units(clipped) <= MAX_TEXT_SAFE
    assert text.startswith(clipped)


def test_split_keeps_every_character() -> None:
    text = json.loads('"hello \\ud800 world"') + EMOJI
    assert clip_max_text(text) == text
    parts = split_max_text(text, 7)
    assert "".join(parts) == text
    assert all(max_text_units(part) <= 7 for part in parts)


async def test_send_and_edit_survive_lone_surrogate() -> None:
    text = json.loads('"hello \\ud800 world"')
    edited: list[str] = []
    sent: list[str] = []

    class _Status:
        async def edit_text(self, value: str) -> None:
            edited.append(value)

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)

    shown = await runtime._edit_stream(_Status(), text, "")  # type: ignore[arg-type]
    assert shown == text
    assert edited == [text]
    await runtime._send_text(_Message(), text)  # type: ignore[arg-type]
    assert "".join(sent) == text


def test_clip_counts_characters() -> None:
    assert clip_max_text(f"{EMOJI}a", 1) == EMOJI
    assert clip_max_text(f"{EMOJI}a", 2) == f"{EMOJI}a"
    assert clip_max_text(f"a{EMOJI}", 1) == "a"
    assert clip_max_text(EMOJI * 3, 2) == EMOJI * 2
    assert clip_max_text("abc", 0) == ""
    assert clip_max_text("", 10) == ""


def test_split_covers_text_without_overlap() -> None:
    text = f"a{EMOJI}b" * 100
    parts = split_max_text(text, 10)
    assert "".join(parts) == text
    assert parts
    assert all(max_text_units(part) <= 10 for part in parts)


def test_fit_screen_counts_characters() -> None:
    fitted = _fit_screen(EMOJI * (MAX_TEXT_SAFE + 5))
    assert fitted.endswith("…")
    assert max_text_units(fitted) <= MAX_TEXT_SAFE


async def test_send_text_splits_over_the_character_limit() -> None:
    text = EMOJI * (MAX_TEXT_SAFE + 50)
    assert max_text_units(text) > MAX_TEXT_SAFE
    sent: list[str] = []

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)

    await runtime._send_text(_Message(), text)  # type: ignore[arg-type]
    assert "".join(sent) == text
    assert len(sent) >= 2
    assert all(max_text_units(part) <= MAX_TEXT_SAFE for part in sent)


async def test_edit_stream_and_overflow_share_character_cut() -> None:
    text = EMOJI * (MAX_TEXT_SAFE + 40)
    edited: list[str] = []
    sent: list[str] = []

    class _Status:
        async def edit_text(self, value: str) -> None:
            edited.append(value)

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)

    shown = await runtime._edit_stream(_Status(), text, "")  # type: ignore[arg-type]
    head = clip_max_text(text, MAX_TEXT_SAFE)
    assert edited == [head]
    assert shown == head
    assert max_text_units(shown) <= MAX_TEXT_SAFE
    await runtime._send_overflow(_Message(), text)  # type: ignore[arg-type]
    assert shown + "".join(sent) == text


async def test_overflow_does_not_resend_markup_tail() -> None:
    text = "Готово. Речь про **рекламу**."
    sent: list[str] = []

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)

    await runtime._send_overflow(_Message(), text)  # type: ignore[arg-type]
    assert sent == []


async def test_overflow_tail_is_the_plain_remainder() -> None:
    text = f"**{'абвг' * 1000}**"
    sent: list[str] = []

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)

    await runtime._send_overflow(_Message(), text)  # type: ignore[arg-type]
    plain = to_plain(text)
    assert "".join(sent) == plain[MAX_TEXT_SAFE:]
    assert sent
    assert all("*" not in part for part in sent)


async def test_send_text_retries_when_telegram_says_too_long(monkeypatch) -> None:
    monkeypatch.setattr(text_delivery, "MAX_TEXT_SAFE", 8)
    sent: list[str] = []
    failed = False

    class _Message:
        async def answer(self, value: str) -> None:
            nonlocal failed
            sent.append(value)
            if not failed:
                failed = True
                raise _too_long(value)

    await runtime._send_text(_Message(), "abcdefghij")  # type: ignore[arg-type]
    assert sent[0] == "abcdefgh"
    assert "".join(sent[1:]) == "abcdefghij"


async def test_send_text_swallows_other_bad_request(monkeypatch) -> None:
    monkeypatch.setattr(text_delivery, "MAX_TEXT_SAFE", 4)
    sent: list[str] = []

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)
            raise VkBadRequest(
                method=SendMessage(chat_id=1, text=value),
                message="Bad Request: chat not found",
            )

    await runtime._send_text(_Message(), "abcdef")  # type: ignore[arg-type]
    assert sent == ["abcd"]


def _flood(text: str, retry_after: int = 2) -> VkRetryAfter:
    return VkRetryAfter(
        method=SendMessage(chat_id=1, text=text),
        message="Flood control exceeded",
        retry_after=retry_after,
    )


async def test_send_text_waits_out_flood_and_sends_the_rest(monkeypatch) -> None:
    monkeypatch.setattr(text_delivery, "MAX_TEXT_SAFE", 4)
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(text_delivery.asyncio, "sleep", _sleep)
    attempts: list[str] = []
    delivered: list[str] = []

    class _Message:
        async def answer(self, value: str) -> None:
            attempts.append(value)
            if len(attempts) == 1:
                raise _flood(value)
            delivered.append(value)

    await runtime._send_text(_Message(), "abcdefgh")  # type: ignore[arg-type]
    assert sleeps == [2]
    assert delivered == ["abcd", "efgh"]


async def test_send_text_long_flood_does_not_wait(monkeypatch) -> None:
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(text_delivery.asyncio, "sleep", _sleep)

    class _Message:
        async def answer(self, value: str) -> None:
            raise _flood(value, 45)

    await runtime._send_text(_Message(), "hello")  # type: ignore[arg-type]
    assert sleeps == []


async def test_send_text_second_flood_does_not_raise(monkeypatch) -> None:
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(text_delivery.asyncio, "sleep", _sleep)

    class _Message:
        async def answer(self, value: str) -> None:
            raise _flood(value, 3)

    await runtime._send_text(_Message(), "hello")  # type: ignore[arg-type]
    assert sleeps == [3]


async def test_edit_stream_retries_after_flood(monkeypatch) -> None:
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(text_delivery.asyncio, "sleep", _sleep)
    edits: list[str] = []

    class _Status:
        async def edit_text(self, value: str) -> None:
            edits.append(value)
            if len(edits) == 1:
                raise _flood(value, 1)

    shown = await runtime._edit_stream(_Status(), "hello", "")  # type: ignore[arg-type]
    assert sleeps == [1]
    assert edits == ["hello", "hello"]
    assert shown == "hello"


async def test_edit_or_answer_retries_short_flood_and_skips_a_long_one(
    monkeypatch,
) -> None:
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(text_delivery.asyncio, "sleep", _sleep)

    class _Menu:
        def __init__(self, retry_after: int, *, always: bool = False) -> None:
            self.retry_after = retry_after
            self.always = always
            self.edits: list[str] = []

        async def edit_text(self, value: str, reply_markup: object = None) -> None:
            self.edits.append(value)
            if self.always or len(self.edits) == 1:
                raise _flood(value, self.retry_after)

    class _Query:
        def __init__(self, message: _Menu) -> None:
            self.message = message

    monkeypatch.setattr(text_delivery, "Message", _Menu)
    short = _Menu(4)
    await runtime._edit_or_answer(_Query(short), "меню")  # type: ignore[arg-type]
    assert sleeps == [4]
    assert short.edits == ["меню", "меню"]

    sleeps.clear()
    blocked = _Menu(90, always=True)
    await runtime._edit_or_answer(_Query(blocked), "меню")  # type: ignore[arg-type]
    assert sleeps == []
    assert blocked.edits == ["меню"]


async def test_document_send_waits_only_a_short_flood(monkeypatch) -> None:
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(text_delivery.asyncio, "sleep", _sleep)
    calls = 0

    class _Chat:
        id = 3

    class _Message:
        chat = _Chat()

        async def answer_document(self, **_kwargs: object) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _flood("file", 6)
            return "sent"

    sent = await runtime._answer_photo_bytes(
        _Message(),  # type: ignore[arg-type]
        b"png",
        "image.png",
        as_file=True,
    )
    assert sent == "sent"
    assert sleeps == [6]
    assert calls == 2

    calls = 0
    sleeps.clear()

    class _Blocked(_Message):
        async def answer_document(self, **_kwargs: object) -> str:
            nonlocal calls
            calls += 1
            raise _flood("file", 80)

    with pytest.raises(VkRetryAfter):
        await runtime._answer_photo_bytes(
            _Blocked(),  # type: ignore[arg-type]
            b"png",
            "image.png",
            as_file=True,
        )
    assert sleeps == []
    assert calls == 1


async def test_send_text_blank_becomes_placeholder() -> None:
    sent: list[str] = []

    class _Message:
        async def answer(self, value: str) -> None:
            sent.append(value)

    await runtime._send_text(_Message(), "   ")  # type: ignore[arg-type]
    assert sent == ["Пустой ответ."]
