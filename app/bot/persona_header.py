"""Подписи кнопок чата: активная персона и тема."""

from __future__ import annotations

import structlog

from app.bot.models import _reply_menu, _topic_display_name
from app.storage.assistant_storage import AssistantStorage
from app.storage.persona_icons import persona_label
from app.storage.topic_history import TopicHistoryStorage
from app.vk.types import InlineKeyboardMarkup

logger = structlog.get_logger("AssistAI.persona_header")

_storage: AssistantStorage | None = None
_topics: TopicHistoryStorage | None = None


def bind_persona_header(
    storage: AssistantStorage | None,
    topic_storage: TopicHistoryStorage | None = None,
) -> None:
    """Хранилища профиля и тем для подписей кнопок. ``None`` отключает их."""
    global _storage, _topics
    _storage = storage
    _topics = topic_storage if storage is not None else None


async def chat_menu(chat_id: int) -> InlineKeyboardMarkup:
    """Клавиатура чата: Персоны, Темы, Настройки под полем ввода."""
    name = "Стандартный"
    topic = "Общая"
    storage = _storage
    if storage is not None:
        try:
            profile = await storage.get_active_assistant(chat_id)
        except Exception:
            logger.exception("chat_menu_lookup_failed", chat_id=chat_id)
            profile = None
        if profile is not None:
            label = persona_label(profile.name, profile.icon)
            if label:
                name = label
            shown = await _active_topic_label(chat_id, profile.id)
            if shown:
                topic = shown
    return _reply_menu(name, topic)


async def _active_topic_label(chat_id: int, assistant_id: str) -> str | None:
    """Имя активной темы. Нет хранилища или темы — ``None``, без создания темы."""
    storage = _topics
    if storage is None:
        return None
    try:
        topic_id = await storage.get_active_topic(chat_id, assistant_id)
        topics = await storage.list_topics(chat_id, assistant_id)
    except Exception:
        logger.exception("persona_header_topic_lookup_failed", chat_id=chat_id)
        return None
    found = next((item["name"] for item in topics if item["id"] == topic_id), "")
    shown = " ".join(_topic_display_name(found).split())
    return shown or None
