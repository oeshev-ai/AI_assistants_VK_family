"""Открытие экранов настроек, тем, персон и выбор модели."""

from __future__ import annotations

from pydantic import ValidationError

import app.bot.screens as screens
from app.bot import models as M
from app.bot.constants import (
    _SCREEN_ASSISTANTS,
    _SCREEN_PICKER,
    _SCREEN_SETTINGS,
    _SCREEN_TOPICS,
    DEFAULT_ASSISTANT_ID,
    DEFAULT_ASSISTANT_NAME,
    Any,
    AssistAIClient,
    AssistantProfile,
    AssistantStorage,
    AssistantStorageError,
    CallbackQuery,
    FSMContext,
    InlineKeyboardMarkup,
    Message,
    TopicHistoryStorage,
    TopicStorageError,
    VkBadRequest,
    image_model_family,
    is_speechkit_tts_model,
    logger,
    persona_label,
    resolve_speechkit_role,
)
from app.bot.history_prep import (
    _active_profile,
    _reply_history_error,
    _reply_profile_error,
)
from app.bot.models import (  # noqa: F401
    _chosen_model_line,
    _clip_label,
    _clip_tts_text,
    _compatible_tts_voice,
    _confirm_row,
    _default_image_size,
    _display_image_size,
    _fit_screen,
    _hints_block,
    _image_model_of,
    _menu_button,
    _model_keyboard,
    _optional_model,
    _page_bounds,
    _pager_row,
    _reply_menu,
    _resolve_profile_tts_voice,
    _should_send_voice_reply,
    _size_choices,
    _stored_image_size,
    _text_model_of,
    _topic_display_name,
    _tts_model_of,
    _tts_voices_for,
    _vision_model_of,
)
from app.bot.ui_chrome import _edit_inline, _query_message, _upsert_screen
from app.vk.types import is_message_id


async def _menu_for(
    chat_id: int,
    assistant_storage: AssistantStorage,
    topic_storage: TopicHistoryStorage,
    *,
    ensure_topic: bool = False,
) -> InlineKeyboardMarkup:
    """Собирает меню персон, тем и настроек по активной персоне."""
    assistant_name = DEFAULT_ASSISTANT_NAME
    assistant_id = DEFAULT_ASSISTANT_ID
    try:
        profile = await _active_profile(chat_id, assistant_storage)
        assistant_name = persona_label(profile.name, profile.icon)
        assistant_id = profile.id
    except AssistantStorageError:
        logger.exception("Меню без профиля, chat_id=%s", chat_id)
    topic_name = "Общая"
    try:
        if ensure_topic:
            topic_id = await topic_storage.ensure_active(chat_id, assistant_id, "Общая")
        else:
            topic_id = await topic_storage.get_active_topic(chat_id, assistant_id)
        topics = await topic_storage.list_topics(chat_id, assistant_id)
        found = next(
            (item["name"] for item in topics if item["id"] == topic_id),
            "",
        )
        if found:
            topic_name = M._topic_display_name(found)
    except TopicStorageError:
        logger.exception("Меню без темы, chat_id=%s", chat_id)
    return M._reply_menu(assistant_name, topic_name)


async def _apply_model_choice(
    query: CallbackQuery,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    *,
    catalog: tuple[str, ...],
    prefix: str,
    kind: str,
) -> None:
    message = query.message
    if not isinstance(message, Message):
        await query.answer()
        return
    raw = (query.data or "").removeprefix(prefix)
    assistant_id, index_raw = M._callback_persona(raw)
    try:
        selected: str | None = catalog[int(index_raw)]
    except (ValueError, IndexError):
        await query.answer("Неизвестная модель", show_alert=True)
        return
    chat_id = message.chat.id
    profile = await _profile_for_ui(query, message, assistant_storage, assistant_id)
    if profile is None:
        return
    try:
        fields: dict[str, Any]
        if kind == "image":
            old_model = M._image_model_of(profile, assistant, chat_id=chat_id)
            new_model = selected or assistant.config.default_image_model
            fields = {"image_model": selected}
            if image_model_family(old_model) != image_model_family(new_model):
                fields["image_size"] = M._default_image_size(new_model)
            updated = profile.validated_update(fields)
        elif kind == "tts":
            effective = selected or assistant.config.default_tts_model
            new_voice = M._compatible_tts_voice(profile, assistant, new_model=selected)
            fields = {
                "tts_model": selected,
                "tts_voice": new_voice,
            }
            if is_speechkit_tts_model(effective):
                fields["tts_format"] = "opus"
                voice_for_role = new_voice or (
                    assistant.config.default_tts_voice
                    if is_speechkit_tts_model(assistant.config.default_tts_model)
                    else "marina"
                )
                fields["tts_role"] = (
                    resolve_speechkit_role(voice_for_role, profile.tts_role) or None
                )
            else:
                fields["tts_role"] = None
            updated = profile.validated_update(fields)
        else:
            updated = profile.validated_update({"text_model": selected})
        await assistant_storage.save_assistant(chat_id, updated)
    except ValidationError:
        await query.answer("Некорректное значение", show_alert=True)
        return
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    await query.answer("Модель обновлена")
    if kind in {"image", "tts"}:
        text, markup = screens._model_picker_parts(updated, assistant, kind)
        await _edit_inline(message, text, markup)
        return
    await _return_to_settings(message, state, updated, assistant)


async def _return_to_settings(
    message: Message,
    state: FSMContext,
    profile: AssistantProfile,
    assistant: AssistAIClient,
) -> None:
    """Возвращает экран настройки персоны в том же сообщении."""
    text, markup = screens._settings_persona_view(profile, assistant)
    data = await state.get_data()
    picker_id = data.get(_SCREEN_PICKER)
    settings_id = data.get(_SCREEN_SETTINGS)
    if _SCREEN_PICKER in data:
        data.pop(_SCREEN_PICKER, None)
        await state.set_data(data)
    # Старый отдельный пикер: убрать его и поправить сохранённый экран настроек.
    bot = getattr(message, "bot", None)
    if (
        is_message_id(picker_id)
        and picker_id == message.message_id
        and is_message_id(settings_id)
        and settings_id != message.message_id
        and bot is not None
    ):
        try:
            await message.delete()
        except VkBadRequest as exc:
            logger.warning("Не удалось удалить выбор модели: %s", exc)
        try:
            await bot.edit_message_text(
                text,
                chat_id=message.chat.id,
                message_id=settings_id,
                reply_markup=markup,
            )
            return
        except VkBadRequest as exc:
            lowered = str(exc).lower()
            if "message is not modified" in lowered:
                return
            logger.warning("Не удалось вернуть настройки: %s", exc)
    await _edit_inline(message, text, markup)
    await state.update_data({_SCREEN_SETTINGS: message.message_id})


async def _edit_settings_message(
    message: Message,
    state: FSMContext,
    text: str,
    markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Правит сохранённый экран настроек. Без id или бота — новое сообщение."""
    data = await state.get_data()
    screen_id = data.get(_SCREEN_SETTINGS)
    bot = getattr(message, "bot", None)
    if is_message_id(screen_id) and bot is not None:
        try:
            await bot.edit_message_text(
                text,
                chat_id=message.chat.id,
                message_id=screen_id,
                reply_markup=markup,
            )
            return
        except VkBadRequest as exc:
            lowered = str(exc).lower()
            if "message is not modified" in lowered:
                return
            logger.warning("Не удалось обновить экран настроек: %s", exc)
    sent = await message.answer(text, reply_markup=markup)
    if is_message_id(getattr(sent, "message_id", None)):
        await state.update_data({_SCREEN_SETTINGS: sent.message_id})


async def _assistant_screen(
    chat_id: int, storage: AssistantStorage
) -> tuple[str, InlineKeyboardMarkup]:
    """Собирает экран персон из хранилища."""
    profiles = await storage.list_assistants(chat_id)
    active = await storage.get_active_assistant(chat_id)
    active_id = active.id if active is not None else ""
    return screens._assistants_markup(profiles, active_id)


async def _open_assistants(
    message: Message, storage: AssistantStorage, state: FSMContext
) -> None:
    """Открывает или обновляет экран персон."""
    try:
        text, markup = await _assistant_screen(message.chat.id, storage)
    except AssistantStorageError:
        await _reply_profile_error(message)
        return
    await _upsert_screen(message, state, _SCREEN_ASSISTANTS, text, markup)


async def _topics_screen(
    chat_id: int,
    assistant_id: str,
    storage: TopicHistoryStorage,
) -> tuple[str, InlineKeyboardMarkup]:
    """Собирает экран тем активной персоны."""
    topics = await storage.list_topics(chat_id, assistant_id)
    active = await storage.get_active_topic(chat_id, assistant_id)
    return screens._topics_markup(topics, active, assistant_id=assistant_id)


async def _open_topics(
    message: Message,
    storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Открывает или обновляет экран тем активной персоны."""
    try:
        profile = await _active_profile(message.chat.id, assistant_storage)
        text, markup = await _topics_screen(message.chat.id, profile.id, storage)
    except AssistantStorageError:
        await _reply_profile_error(message)
        return
    except TopicStorageError:
        await _reply_history_error(message)
        return
    await _upsert_screen(message, state, _SCREEN_TOPICS, text, markup)


async def _open_settings(
    message: Message,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Открывает или обновляет хаб настроек из главного меню."""
    try:
        profile = await _active_profile(message.chat.id, assistant_storage)
    except AssistantStorageError:
        await _reply_profile_error(message)
        return
    text, markup = screens._settings_hub_view(profile)
    await _upsert_screen(message, state, _SCREEN_SETTINGS, text, markup)


async def _open_persona_settings(
    message: Message,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Открывает экран параметров активной персоны."""
    try:
        profile = await _active_profile(message.chat.id, assistant_storage)
    except AssistantStorageError:
        await _reply_profile_error(message)
        return
    text, markup = screens._settings_persona_view(profile, assistant)
    await _upsert_screen(message, state, _SCREEN_SETTINGS, text, markup)


async def _refresh_draft_models(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Обновляет текст и кнопки выбора моделей у создаваемой персоны."""
    message = _query_message(query)
    if message is None:
        await query.answer()
        return
    data = await state.get_data()
    await query.answer()
    await _edit_inline(
        message,
        screens._draft_models_text(data, assistant),
        screens._draft_models_keyboard(data),
    )


async def _persona_id_for_query(
    query: CallbackQuery, message: Message, assistant_storage: AssistantStorage
) -> str | None:
    """Id активной персоны. Ошибку профиля показывает во всплывающем окне."""
    try:
        profile = await _active_profile(message.chat.id, assistant_storage)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return None
    return profile.id


async def _profile_for_ui(
    query: CallbackQuery,
    message: Message,
    storage: AssistantStorage,
    assistant_id: str | None,
) -> AssistantProfile | None:
    """Профиль с кнопки экрана. Без id — активная персона (старые сообщения)."""
    if not assistant_id:
        try:
            return await _active_profile(message.chat.id, storage)
        except AssistantStorageError as exc:
            await query.answer(exc.message, show_alert=True)
            return None
    try:
        profiles = await storage.list_assistants(message.chat.id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return None
    profile = next((item for item in profiles if item.id == assistant_id), None)
    if profile is None:
        await query.answer("Персона не найдена", show_alert=True)
        return None
    return profile


async def _finish_topic_delete(
    chat_id: int,
    assistant_id: str,
    topic_id: str,
    topic_storage: TopicHistoryStorage,
) -> tuple[str, InlineKeyboardMarkup]:
    """Удаляет тему и возвращает обновлённый список."""
    await topic_storage.delete_topic(chat_id, assistant_id, topic_id)
    if not await topic_storage.get_active_topic(chat_id, assistant_id):
        await topic_storage.ensure_active(chat_id, assistant_id, "Общая")
    return await _topics_screen(chat_id, assistant_id, topic_storage)


async def _open_model_menu(
    query: CallbackQuery,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    *,
    kind: str,
) -> None:
    """Открывает выбор модели в том же сообщении настроек."""
    message = _query_message(query)
    if message is None:
        await query.answer()
        return
    try:
        profile = await _active_profile(message.chat.id, assistant_storage)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    text, markup = screens._model_picker_parts(profile, assistant, kind)
    await query.answer()
    await _edit_inline(message, text, markup)
    await state.update_data({_SCREEN_SETTINGS: message.message_id})
