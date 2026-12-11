"""Совместимость импорта клиента VK вместо удалённого MAX-клиента."""

from __future__ import annotations

from app.vk.client import VkClient
from app.vk.types import Bot


def test_bot_wraps_client() -> None:
    client = VkClient("token", group_id=3, rps=20)
    bot = Bot(client)
    assert bot.group_id == 3
    assert bot.client is client
