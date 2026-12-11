"""909 и 920 продолжают стрим новым сообщением. Потолки 4096 и 9000."""

from __future__ import annotations

import pytest

from app.bot import runtime as R
from app.bot.vk_text import VK_EDIT_TEXT_LIMIT, VK_SEND_TEXT_LIMIT
from app.vk.errors import VkCantEditKind, VkEditTooOld
from app.vk.types import Chat, Message


def test_edit_and_send_caps() -> None:
    assert VK_EDIT_TEXT_LIMIT == 4096
    assert VK_SEND_TEXT_LIMIT == 9000


@pytest.mark.asyncio
@pytest.mark.parametrize("exc_type", [VkEditTooOld, VkCantEditKind])
async def test_edit_fallback_replaces_status(exc_type: type[Exception]) -> None:
    class _Status(Message):
        def __init__(self) -> None:
            super().__init__(message_id=3, conversation_message_id=3, chat=Chat(id=1))
            self.edits = 0

        async def edit_text(self, text: str, reply_markup: object = None) -> Message:
            del text, reply_markup
            self.edits += 1
            raise exc_type("old", error_code=909)

        async def answer(self, text: str, reply_markup: object = None) -> Message:
            del text, reply_markup
            return Message(
                message_id=9,
                conversation_message_id=9,
                chat=Chat(id=1),
                text="ok",
            )

    status = _Status()
    shown = await R._edit_stream(status, "привет", "")
    assert shown == "привет"
    assert status.message_id == 9
    assert status.conversation_message_id == 9
    assert status.edits == 1
