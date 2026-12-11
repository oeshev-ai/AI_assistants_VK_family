"""Пауза между sendPhoto и один повтор на flood control."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import TypedDict

import pytest

from app.bot import photo_pacer
from app.bot.image_retry import _send_bytes
from app.bot.photo_pacer import send_photo_paced
from app.vk.errors import SendMessage, VkRetryAfter


class _ClockState(TypedDict):
    t: float
    sleeps: list[float]


@pytest.fixture(autouse=True)
def _clear_pacers() -> Iterator[None]:
    photo_pacer._pacers.clear()
    yield
    photo_pacer._pacers.clear()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _ClockState:
    state: _ClockState = {"t": 50.0, "sleeps": []}
    sleeps: list[float] = []

    def monotonic() -> float:
        return state["t"]

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        state["t"] += seconds

    monkeypatch.setattr(photo_pacer.time, "monotonic", monotonic)
    monkeypatch.setattr(photo_pacer.asyncio, "sleep", sleep)
    monkeypatch.setattr("app.bot.outbound_media.asyncio.sleep", sleep)
    monkeypatch.setattr(time, "monotonic", monotonic)
    state["sleeps"] = sleeps
    return state


def _flood(retry_after: int) -> VkRetryAfter:
    return VkRetryAfter(
        method=SendMessage(chat_id=1, text="x"),
        message="flood",
        retry_after=retry_after,
    )


@pytest.mark.asyncio
async def test_same_chat_waits_at_least_one_second(clock: _ClockState) -> None:
    async def send() -> str:
        return "ok"

    await send_photo_paced(4, send)
    await send_photo_paced(8, send)
    assert clock["sleeps"] == []
    await send_photo_paced(4, send)
    assert clock["sleeps"] == [1.0]


@pytest.mark.asyncio
async def test_retry_after_is_slept_once_and_next_photo_still_sends(
    clock: _ClockState,
) -> None:
    sent: list[str] = []

    class _Bot:
        async def send_photo(
            self,
            chat_id: int,
            photo: object,
            caption: str | None = None,
            request_timeout: int | None = None,
        ) -> None:
            sent.append(getattr(photo, "filename", ""))
            if len(sent) <= 2:
                raise _flood(3)

        async def send_document(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("document")

    bot = _Bot()
    failed: list[str] = []
    for name in ("a.png", "b.png"):
        try:
            await _send_bytes(bot, 9, b"png", name)  # type: ignore[arg-type]
        except VkRetryAfter:
            failed.append(name)
    assert failed == ["a.png"]
    assert sent == ["a.png", "a.png", "b.png"]
    assert 3.0 in clock["sleeps"]


@pytest.mark.asyncio
async def test_long_photo_flood_is_not_waited_out(clock: _ClockState) -> None:
    calls = 0

    async def send() -> str:
        nonlocal calls
        calls += 1
        raise _flood(45)

    with pytest.raises(VkRetryAfter):
        await send_photo_paced(4, send)
    assert calls == 1
    assert clock["sleeps"] == []
