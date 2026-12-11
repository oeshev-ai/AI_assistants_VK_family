"""Кнопки чата после выбора персоны или темы.

Имена остаются на кнопках под полем ввода. Отдельное сообщение в переписку
не пишется.
"""

from __future__ import annotations

import structlog

from app.bot.models import _reply_menu, _topic_display_name
from app.storage.assistant_storage import AssistantStorage, AssistantStorageError
from app.storage.persona_icons import persona_label
from app.storage.topic_history import TopicHistoryStorage, TopicStorageError
from app.vk.fsm import FSMContext
from app.vk.types import InlineKeyboardMarkup, Message

logger = structlog.get_logger("AssistAI.selection_notice")


async def send_active_selection(
    message: Message,
    assistant_storage: AssistantStorage,
    topic_storage: TopicHistoryStorage,
    assistant_id: str,
    state: FSMContext | None = None,
) -> None:
    """Обновляет подписи кнопок. Сообщение с именами в чат не отправляет."""
    try:
        menu = await _selection_menu(
            message.chat.id, assistant_storage, topic_storage, assistant_id
        )
    except (AssistantStorageError, TopicStorageError):
        logger.warning(
            "active_selection_menu_failed",
            chat_id=message.chat.id,
            assistant_id=assistant_id,
        )
        return
    if menu is None or state is None:
        return
    from app.bot.ui_chrome import _try_edit_chat_keyboard

    await _try_edit_chat_keyboard(message, menu, state)


async def _selection_menu(
    chat_id: int,
    assistant_storage: AssistantStorage,
    topic_storage: TopicHistoryStorage,
    assistant_id: str,
) -> InlineKeyboardMarkup | None:
    profiles = await assistant_storage.list_assistants(chat_id)
    profile = next((item for item in profiles if item.id == assistant_id), None)
    if profile is None:
        logger.warning(
            "active_selection_persona_missing",
            chat_id=chat_id,
            assistant_id=assistant_id,
        )
        return None
    topic_id = await topic_storage.get_active_topic(chat_id, assistant_id)
    topics = await topic_storage.list_topics(chat_id, assistant_id)
    found = next((item["name"] for item in topics if item["id"] == topic_id), "")
    topic_name = _topic_display_name(found) if found else "Общая"
    label = persona_label(profile.name, profile.icon)
    return _reply_menu(label, topic_name)
