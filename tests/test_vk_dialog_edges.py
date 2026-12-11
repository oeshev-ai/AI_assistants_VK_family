"""Края диалога VK: deny/901, cmid в skip, 909, видео рядом с файлом."""

from __future__ import annotations

import pytest

from app.bot.ui_chrome import _edit_inline, _keyboard_skip
from app.vk.dispatcher import Dispatcher
from app.vk.errors import VkEditTooOld, VkPermissionError
from app.vk.types import Bot, Chat, InlineKeyboardMarkup, Message, message_from_api


class _Client:
    def __init__(self) -> None:
        self.calls = 0

    async def send_message(
        self, chat_id: int, body: dict[str, object]
    ) -> dict[str, int]:
        del body
        self.calls += 1
        if self.calls == 1:
            raise VkPermissionError("denied", code="901", error_code=901)
        return {"peer_id": chat_id, "conversation_message_id": 1, "message_id": 1}


@pytest.mark.asyncio
async def test_deny_and_901_stop_further_sends() -> None:
    bot = Bot(client=_Client())  # type: ignore[arg-type]
    await Dispatcher().feed(bot, {"type": "message_deny", "object": {"user_id": 7}})
    assert 7 in bot.stopped
    skipped = await bot.send_message(7, "ещё")
    assert skipped.message_id == ""

    await bot.send_message(3, "первый")
    assert 3 in bot.stopped
    assert bot.client.calls == 1  # type: ignore[attr-defined]
    await bot.send_message(3, "второй")
    assert bot.client.calls == 1  # type: ignore[attr-defined]

    await Dispatcher().feed(bot, {"type": "message_allow", "object": {"user_id": 7}})
    assert 7 not in bot.stopped


def test_keyboard_skip_uses_conversation_message_id() -> None:
    message = Message(
        message_id=12,
        conversation_message_id=40,
        chat=Chat(id=5),
    )
    assert _keyboard_skip(message) == {40}


@pytest.mark.asyncio
async def test_edit_inline_sends_a_new_screen_on_909() -> None:
    sent: list[str] = []

    class _Message(Message):
        async def edit_text(
            self, text: str, reply_markup: object = None, **_kwargs: object
        ) -> Message:
            del text, reply_markup
            raise VkEditTooOld("too old", code="909", error_code=909)

        async def answer(
            self, text: str, reply_markup: object | None = None, **_kwargs: object
        ) -> Message:
            del reply_markup
            sent.append(text)
            return self

    message = _Message(message_id=4, chat=Chat(id=5), conversation_message_id=4)
    await _edit_inline(message, "Экран", InlineKeyboardMarkup(inline_keyboard=[]))
    assert sent == ["Экран"]


@pytest.mark.asyncio
async def test_video_plus_document_still_reaches_the_handler() -> None:
    seen: list[str] = []
    hints: list[str] = []

    class _Recording(Dispatcher):
        async def _dispatch(self, observer: object, event: object) -> None:
            del observer
            document = getattr(event, "document", None)
            seen.append(getattr(document, "file_name", ""))

    class _Bot(Bot):
        async def send_message(
            self,
            chat_id: int,
            text: str,
            reply_markup: object | None = None,
            **_kwargs: object,
        ) -> Message:
            del chat_id, reply_markup
            hints.append(text)
            return Message(message_id=1, chat=Chat(id=5), text=text, bot=self)

    raw = message_from_api(
        {
            "id": 9,
            "peer_id": 5,
            "from_id": 5,
            "conversation_message_id": 3,
            "text": "",
            "attachments": [
                {"type": "video", "video": {"id": 1}},
                {
                    "type": "doc",
                    "doc": {"url": "https://cdn/a.pdf", "title": "a.pdf", "size": 4},
                },
            ],
        },
        _Bot(client=None),  # type: ignore[arg-type]
    )
    update = {
        "type": "message_new",
        "object": {
            "message": {
                "id": 9,
                "peer_id": 5,
                "from_id": 5,
                "conversation_message_id": 3,
                "text": "",
                "attachments": [
                    {"type": "video", "video": {"id": 1}},
                    {
                        "type": "doc",
                        "doc": {
                            "url": "https://cdn/a.pdf",
                            "title": "a.pdf",
                            "size": 4,
                        },
                    },
                ],
            }
        },
    }
    del raw
    bot = _Bot(client=None)  # type: ignore[arg-type]
    await _Recording().feed(bot, update)
    assert hints and "файлом" in hints[0]
    assert seen == ["a.pdf"]
