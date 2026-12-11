"""Aiogram handlers."""

from __future__ import annotations

import app.bot.screens as screens
from app.bot import models as M
from app.bot import runtime as R
from app.bot.constants import (
    _SCREEN_ASSISTANTS,
    _SCREEN_SETTINGS,
    AVAILABLE_IMAGE_MODELS,
    AVAILABLE_TEXT_MODELS,
    DEFAULT_ASSISTANT_ID,
    DEFAULT_ICON,
    PERSONA_ICONS,
    Any,
    AssistAIClient,
    AssistantProfile,
    AssistantStorage,
    AssistantStorageError,
    CallbackQuery,
    FSMContext,
    Message,
    TopicHistoryStorage,
    TopicStorageError,
    ValidationError,
    logger,
    normalize_icon,
    persona_label,
)
from app.bot.selection_notice import send_active_selection
from app.bot.states import (
    EditAssistantSG,
    NewAssistantSG,
)
from app.infra.security import MAX_MESSAGE_LENGTH

_EDIT_BACK = "asst:edit_back"
_NEW_BACK = "asst:new_back"
_NEW_TO_NAME = "asst:new_to_name"
_NEW_NAME_HINT = "Введите имя персоны (1–50 символов)."
_NEW_PROMPT_HINT = "Пришлите системный промпт (мин. 10 символов)."


async def _discard_separate_prompt(message: Message, state: FSMContext) -> None:
    """Убирает отдельное сообщение ввода, если экран настроек — другое сообщение."""
    data = await state.get_data()
    if message.message_id == data.get(_SCREEN_SETTINGS):
        return
    await R._delete_bot_message(message)


async def on_menu_assistants(
    message: Message, assistant_storage: AssistantStorage, state: FSMContext
) -> None:
    """Кнопка «Персоны» открывает список персон."""
    await R._drop_flow(state)
    await R._open_assistants(message, assistant_storage, state)


async def on_menu_assistants_button(
    query: CallbackQuery,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Callback «Персоны» на сообщении бота."""
    message = query.message
    if not isinstance(message, Message):
        await query.answer()
        return
    await query.answer()
    await on_menu_assistants(message, assistant_storage, state)


async def on_asst_use(
    query: CallbackQuery,
    assistant_storage: AssistantStorage,
    topic_storage: TopicHistoryStorage,
    state: FSMContext,
) -> None:
    """Делает выбранную персону активной и убирает экран."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    profile_id = (query.data or "").removeprefix("asst:use:")
    chat_id = message.chat.id
    try:
        await assistant_storage.set_active_assistant(chat_id, profile_id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    await query.answer()
    await R._close_screen(message, state, _SCREEN_ASSISTANTS)
    await send_active_selection(
        message, assistant_storage, topic_storage, profile_id, state
    )
    logger.info("Активная персона chat_id=%s id=%s", chat_id, profile_id)


async def on_assistants_page(
    query: CallbackQuery, assistant_storage: AssistantStorage
) -> None:
    """Открывает другую страницу списка персон."""
    message = query.message
    if not isinstance(message, Message):
        await query.answer()
        return
    try:
        page = int((query.data or "").removeprefix("asst_page:"))
    except ValueError:
        await query.answer("Неверная страница", show_alert=True)
        return
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
        active = await assistant_storage.get_active_assistant(message.chat.id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    active_id = active.id if active is not None else ""
    await query.answer()
    await R._edit_or_answer(
        query,
        screens._assistants_text(profiles, active_id, page),
        screens._assistants_keyboard(profiles, active_id, page),
    )


async def on_assistants_done(query: CallbackQuery, state: FSMContext) -> None:
    """Убирает список персон."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    await query.answer()
    await R._close_screen(message, state, _SCREEN_ASSISTANTS)


async def on_asst_rename_ask(
    query: CallbackQuery, state: FSMContext, assistant_storage: AssistantStorage
) -> None:
    """Просит новое имя активной или выбранной персоны."""
    message = query.message
    if not isinstance(message, Message):
        await query.answer()
        return
    profile_id = (query.data or "").removeprefix("asst_rename:")
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    profile = next((item for item in profiles if item.id == profile_id), None)
    if profile is None:
        await query.answer("Персона не найдена", show_alert=True)
        return
    await state.set_state(EditAssistantSG.name)
    await state.update_data(id=profile.id, name=profile.name)
    await query.answer()
    await R._edit_or_answer(
        query,
        f"Текущее имя: «{persona_label(profile.name, profile.icon)}»\n\n"
        "Введите новое имя (1–50 символов).",
        M._cancel_keyboard(_EDIT_BACK),
    )


async def sg_edit_name(
    message: Message,
    state: FSMContext,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
) -> None:
    """Сохраняет новое имя выбранной персоны."""
    name = (message.text or "").strip()
    if not name or len(name) > 50:
        await R._edit_settings_message(
            message,
            state,
            "Имя: 1–50 символов.",
            M._cancel_keyboard(_EDIT_BACK),
        )
        return
    data = await state.get_data()
    profile_id = data.get("id")
    if not isinstance(profile_id, str) or not profile_id:
        await R._reset_flow(state)
        await message.answer("Персона не найдена.")
        return
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
        old = next((item for item in profiles if item.id == profile_id), None)
        if old is None:
            await R._reset_flow(state)
            await message.answer("Персона не найдена.")
            return
        updated = old.model_copy(update={"name": name})
        await assistant_storage.save_assistant(message.chat.id, updated)
    except AssistantStorageError:
        await R._reply_profile_error(message)
        return
    except ValidationError:
        await R._edit_settings_message(
            message,
            state,
            "Имя: 1–50 символов.",
            M._cancel_keyboard(_EDIT_BACK),
        )
        return
    await R._reset_flow(state)
    logger.info("Обновлено имя персоны chat_id=%s id=%s", message.chat.id, updated.id)
    await message.answer(
        f"✅ Имя персоны изменено на «{persona_label(updated.name, updated.icon)}»."
    )
    await R._open_persona_settings(message, assistant, assistant_storage, state)


async def on_asst_edit_ask(
    query: CallbackQuery, state: FSMContext, assistant_storage: AssistantStorage
) -> None:
    """Показывает текущий промпт и ждёт новый текст."""
    message = query.message
    if not isinstance(message, Message):
        await query.answer()
        return
    profile_id = (query.data or "").removeprefix("asst_edit:")
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    profile = next((item for item in profiles if item.id == profile_id), None)
    if profile is None:
        await query.answer("Персона не найдена", show_alert=True)
        return
    await state.set_state(EditAssistantSG.prompt)
    await state.update_data(id=profile.id, name=profile.name)
    await query.answer()
    await R._edit_or_answer(
        query,
        f"Промпт персоны «{persona_label(profile.name, profile.icon)}»:\n\n"
        f"{profile.system_prompt}\n\n"
        f"Пришлите новый промпт (10–{MAX_MESSAGE_LENGTH} символов).",
        M._cancel_keyboard(_EDIT_BACK),
    )


async def sg_edit_prompt(
    message: Message,
    state: FSMContext,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
) -> None:
    """Сохраняет новый системный промпт выбранной персоны."""
    prompt = (message.text or "").strip()
    if len(prompt) < 10:
        await R._edit_settings_message(
            message,
            state,
            "Промпт минимум 10 символов.",
            M._cancel_keyboard(_EDIT_BACK),
        )
        return
    if len(prompt) > MAX_MESSAGE_LENGTH:
        await R._edit_settings_message(
            message,
            state,
            f"Промпт слишком длинный. Максимум {MAX_MESSAGE_LENGTH} символов.",
            M._cancel_keyboard(_EDIT_BACK),
        )
        return
    data = await state.get_data()
    profile_id = data.get("id")
    if not isinstance(profile_id, str) or not profile_id:
        await R._reset_flow(state)
        await message.answer("Персона не найдена.")
        return
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
        old = next((item for item in profiles if item.id == profile_id), None)
        if old is None:
            await R._reset_flow(state)
            await message.answer("Персона не найдена.")
            return
        updated = old.model_copy(update={"system_prompt": prompt})
        await assistant_storage.save_assistant(message.chat.id, updated)
    except AssistantStorageError:
        await R._reply_profile_error(message)
        return
    except ValidationError:
        await R._edit_settings_message(
            message,
            state,
            "Промпт минимум 10 символов.",
            M._cancel_keyboard(_EDIT_BACK),
        )
        return
    await R._reset_flow(state)
    logger.info("Обновлён промпт персоны chat_id=%s id=%s", message.chat.id, updated.id)
    await message.answer(
        f"✅ Промпт персоны «{persona_label(updated.name, updated.icon)}» обновлён."
    )
    await R._open_persona_settings(message, assistant, assistant_storage, state)


async def on_asst_del_ask(
    query: CallbackQuery, assistant_storage: AssistantStorage
) -> None:
    """Спрашивает подтверждение перед удалением персоны."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    profile_id = (query.data or "").removeprefix("asst:del_ask:")
    if profile_id == DEFAULT_ASSISTANT_ID:
        await query.answer("Базовую персону удалить нельзя.", show_alert=True)
        return
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    profile = next((item for item in profiles if item.id == profile_id), None)
    if profile is None:
        await query.answer("Персона не найдена.", show_alert=True)
        return
    await query.answer()
    await R._edit_inline(
        message,
        f"Удалить персону «{persona_label(profile.name, profile.icon)}»?",
        M._confirm_row(
            "✅ Да, удалить", f"asst:del_yes:{profile.id}", "settings:persona"
        ),
    )


async def on_asst_del_yes(
    query: CallbackQuery,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
    topic_storage: TopicHistoryStorage,
    state: FSMContext,
) -> None:
    """Удаляет персону и её темы, затем показывает настройки оставшейся."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    profile_id = (query.data or "").removeprefix("asst:del_yes:")
    chat_id = message.chat.id
    try:
        profiles = await assistant_storage.list_assistants(chat_id)
        deleted = next((item for item in profiles if item.id == profile_id), None)
        name = (
            persona_label(deleted.name, deleted.icon)
            if deleted is not None
            else profile_id
        )
        # Сначала профиль: если темы упадут после удаления, останутся сироты,
        # а не «темы стёрты, персона жива».
        await assistant_storage.delete_assistant(chat_id, profile_id)
        if profile_id != DEFAULT_ASSISTANT_ID:
            try:
                await topic_storage.delete_assistant_topics(chat_id, profile_id)
            except TopicStorageError:
                logger.warning(
                    "assistant_topics_cleanup_failed chat_id=%s id=%s",
                    chat_id,
                    profile_id,
                )
        profile = await R._active_profile(chat_id, assistant_storage)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    except TopicStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    logger.info("Удалена персона chat_id=%s id=%s", chat_id, profile_id)
    await query.answer("Удалено")
    text, markup = screens._settings_hub_view(profile)
    await R._edit_inline(message, text, markup)
    await state.update_data({_SCREEN_SETTINGS: message.message_id})
    await message.answer(f"Персона «{name}» удалена.")


async def on_asst_new_start(query: CallbackQuery, state: FSMContext) -> None:
    """Первый шаг создания персоны: запрос имени."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    await R._drop_flow(state)
    await state.set_state(NewAssistantSG.name)
    await state.update_data(
        {_SCREEN_SETTINGS: message.message_id},
        flow_icon=DEFAULT_ICON,
    )
    await query.answer()
    await R._edit_inline(message, _NEW_NAME_HINT, M._cancel_keyboard(_NEW_BACK))


async def on_asst_edit_back(
    query: CallbackQuery,
    state: FSMContext,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
) -> None:
    """Отмена ввода имени или промпта: назад на экран настройки персоны."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    await query.answer()
    await R._drop_flow(state)
    await R._open_persona_settings(message, assistant, assistant_storage, state)
    await _discard_separate_prompt(message, state)


async def on_asst_new_back(
    query: CallbackQuery,
    state: FSMContext,
    assistant_storage: AssistantStorage,
) -> None:
    """Отмена ввода имени новой персоны: назад на хаб настроек."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    await query.answer()
    await R._drop_flow(state)
    await R._open_settings(message, assistant_storage, state)
    await _discard_separate_prompt(message, state)


async def on_asst_new_to_name(query: CallbackQuery, state: FSMContext) -> None:
    """Отмена ввода промпта: назад к шагу имени."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    if await state.get_state() != NewAssistantSG.prompt.state:
        await query.answer()
        return
    await state.set_state(NewAssistantSG.name)
    await query.answer()
    await R._edit_or_answer(
        query,
        _NEW_NAME_HINT,
        M._cancel_keyboard(_NEW_BACK),
    )


async def sg_new_assistant_name(message: Message, state: FSMContext) -> None:
    """Принимает имя персоны и переходит к промпту."""
    name = (message.text or "").strip()
    if not name or len(name) > 50:
        await R._edit_settings_message(
            message, state, _NEW_NAME_HINT, M._cancel_keyboard(_NEW_BACK)
        )
        return
    data = await state.get_data()
    icon = data.get("flow_icon") or DEFAULT_ICON
    await state.update_data(flow_name=name, flow_icon=normalize_icon(str(icon)))
    await state.set_state(NewAssistantSG.prompt)
    await R._edit_settings_message(
        message, state, _NEW_PROMPT_HINT, M._cancel_keyboard(_NEW_TO_NAME)
    )


async def sg_new_assistant_prompt(
    message: Message, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Принимает промпт, убирает прошлый экран мастера и показывает модели."""
    prompt = (message.text or "").strip()
    if len(prompt) < 10:
        await R._edit_settings_message(
            message, state, _NEW_PROMPT_HINT, M._cancel_keyboard(_NEW_TO_NAME)
        )
        return
    await state.update_data(flow_prompt=prompt)
    await state.set_state(NewAssistantSG.models)
    data = await state.get_data()
    await R._edit_settings_message(
        message,
        state,
        screens._draft_models_text(data, assistant),
        screens._draft_models_keyboard(data),
    )


async def sg_new_assistant_models(
    message: Message, state: FSMContext, assistant: AssistAIClient
) -> None:
    """На шаге моделей текст не уходит в языковую модель: экран остаётся на месте."""
    data = await state.get_data()
    await R._edit_settings_message(
        message,
        state,
        screens._draft_models_text(data, assistant),
        screens._draft_models_keyboard(data),
    )


async def on_asst_new_text(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Запоминает текстовую модель до нажатия «Готово»."""
    if await state.get_state() != NewAssistantSG.models.state:
        await query.answer("Сначала начните создание персоны.", show_alert=True)
        return
    raw = (query.data or "").removeprefix("asst:new_text:")
    try:
        selected: str | None = AVAILABLE_TEXT_MODELS[int(raw)]
    except (ValueError, IndexError):
        await query.answer("Неизвестная модель", show_alert=True)
        return
    await state.update_data(flow_text_model=selected)
    await R._refresh_draft_models(query, state, assistant)


async def on_asst_new_image(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Запоминает модель картинок до нажатия «Готово»."""
    if await state.get_state() != NewAssistantSG.models.state:
        await query.answer("Сначала начните создание персоны.", show_alert=True)
        return
    raw = (query.data or "").removeprefix("asst:new_image:")
    try:
        selected: str | None = AVAILABLE_IMAGE_MODELS[int(raw)]
    except (ValueError, IndexError):
        await query.answer("Неизвестная модель", show_alert=True)
        return
    await state.update_data(flow_image_model=selected)
    await R._refresh_draft_models(query, state, assistant)


async def on_asst_new_commit(
    query: CallbackQuery,
    assistant_storage: AssistantStorage,
    topic_storage: TopicHistoryStorage,
    state: FSMContext,
) -> None:
    """Сохраняет персону и делает её активной. Повтор «Готово» пишет тот же id."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    if await state.get_state() != NewAssistantSG.models.state:
        await query.answer("Сначала начните создание персоны.", show_alert=True)
        return
    data = await state.get_data()
    name = data.get("flow_name")
    prompt = data.get("flow_prompt")
    if not isinstance(name, str) or not isinstance(prompt, str):
        await query.answer("Имя 1–50, промпт ≥ 10", show_alert=True)
        await state.set_state(NewAssistantSG.name)
        await R._edit_settings_message(
            message, state, _NEW_NAME_HINT, M._cancel_keyboard(_NEW_BACK)
        )
        return
    try:
        fields: dict[str, Any] = {
            "name": name,
            "system_prompt": prompt,
            "icon": normalize_icon(
                data.get("flow_icon")
                if isinstance(data.get("flow_icon"), str)
                else None
            ),
            "text_model": M._optional_model(data.get("flow_text_model")),
            "image_model": M._optional_model(data.get("flow_image_model")),
        }
        draft_id = data.get("flow_id")
        if isinstance(draft_id, str) and 1 <= len(draft_id.strip()) <= 32:
            fields["id"] = draft_id.strip()
        profile = AssistantProfile.model_validate(fields)
    except ValidationError:
        await query.answer("Имя 1–50, промпт ≥ 10", show_alert=True)
        await state.set_state(NewAssistantSG.name)
        await R._edit_settings_message(
            message, state, _NEW_NAME_HINT, M._cancel_keyboard(_NEW_BACK)
        )
        return
    # До записи: иначе сбой активации оставит персону без id в FSM,
    # и следующее «Готово» создаст вторую.
    await state.update_data(flow_id=profile.id)
    chat_id = message.chat.id
    try:
        await assistant_storage.save_assistant(chat_id, profile)
        await assistant_storage.set_active_assistant(chat_id, profile.id)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    await R._reset_flow(state)
    logger.info("Сохранена персона chat_id=%s id=%s", chat_id, profile.id)
    await query.answer("Сохранено")
    text, markup = screens._settings_hub_view(profile)
    await R._edit_inline(message, text, markup)
    await state.update_data({_SCREEN_SETTINGS: message.message_id})
    await send_active_selection(
        message, assistant_storage, topic_storage, profile.id, state
    )


async def on_asst_icon_menu(
    query: CallbackQuery,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Открывает выбор иконки и запоминает id персоны, как правка имени."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    try:
        profile = await R._active_profile(message.chat.id, assistant_storage)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    label = persona_label(profile.name, profile.icon)
    await query.answer()
    await R._edit_inline(
        message,
        f"Иконка персоны: {label}",
        screens._icons_keyboard("set_icon", profile.icon),
    )
    await state.update_data({_SCREEN_SETTINGS: message.message_id, "id": profile.id})


async def on_set_persona_icon(
    query: CallbackQuery,
    assistant: AssistAIClient,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Сохраняет иконку персоны, для которой открыли пикер."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    raw = (query.data or "").removeprefix("set_icon:")
    try:
        icon = PERSONA_ICONS[int(raw)]
    except (ValueError, IndexError):
        await query.answer("Неизвестная иконка", show_alert=True)
        return
    data = await state.get_data()
    profile_id = data.get("id")
    if not isinstance(profile_id, str) or not profile_id:
        await query.answer("Персона не найдена", show_alert=True)
        return
    try:
        profiles = await assistant_storage.list_assistants(message.chat.id)
        profile = next((item for item in profiles if item.id == profile_id), None)
        if profile is None:
            await query.answer("Персона не найдена", show_alert=True)
            return
        updated = profile.model_copy(update={"icon": icon})
        await assistant_storage.save_assistant(message.chat.id, updated)
    except AssistantStorageError as exc:
        await query.answer(exc.message, show_alert=True)
        return
    await query.answer("Иконка обновлена")
    await R._return_to_settings(message, state, updated, assistant)


async def on_asst_new_icon_menu(query: CallbackQuery, state: FSMContext) -> None:
    """Пикер иконки на шаге моделей: правит то же сообщение, без новых списков."""
    if await state.get_state() != NewAssistantSG.models.state:
        await query.answer("Сначала начните создание персоны.", show_alert=True)
        return
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    data = await state.get_data()
    current = normalize_icon(
        data.get("flow_icon") if isinstance(data.get("flow_icon"), str) else None
    )
    await state.update_data({_SCREEN_SETTINGS: message.message_id})
    await query.answer()
    await R._edit_inline(
        message,
        f"Иконка персоны: {current}\nВыберите эмодзи.",
        screens._icons_keyboard("asst:new_icon", current, done="asst:new_icon_back"),
    )


async def on_asst_new_icon_back(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Закрывает сетку иконок черновика и возвращает экран моделей."""
    if await state.get_state() != NewAssistantSG.models.state:
        await query.answer("Сначала начните создание персоны.", show_alert=True)
        return
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    data = await state.get_data()
    await query.answer()
    await R._edit_inline(
        message,
        screens._draft_models_text(data, assistant),
        screens._draft_models_keyboard(data),
    )


async def on_asst_new_icon(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Запоминает иконку черновика и возвращает один экран моделей на месте."""
    if await state.get_state() != NewAssistantSG.models.state:
        await query.answer("Сначала начните создание персоны.", show_alert=True)
        return
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    raw = (query.data or "").removeprefix("asst:new_icon:")
    try:
        icon = PERSONA_ICONS[int(raw)]
    except (ValueError, IndexError):
        await query.answer("Неизвестная иконка", show_alert=True)
        return
    await state.update_data(flow_icon=icon)
    data = await state.get_data()
    await query.answer(f"Иконка: {icon}")
    await R._edit_inline(
        message,
        screens._draft_models_text(data, assistant),
        screens._draft_models_keyboard(data),
    )
    await state.update_data({_SCREEN_SETTINGS: message.message_id})


async def on_asst_new_models_page(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Вторая страница моделей мастера: остальные текстовые и картинки."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    raw = (query.data or "").rsplit(":", 1)[-1]
    try:
        page = int(raw)
    except ValueError:
        page = 0
    await state.update_data(flow_model_page=page)
    data = await state.get_data()
    await query.answer()
    await R._edit_inline(
        message,
        screens._draft_models_text(data, assistant),
        screens._draft_models_keyboard(data),
    )


async def on_icon_page(
    query: CallbackQuery, state: FSMContext, assistant: AssistAIClient
) -> None:
    """Листает сетку иконок. Префикс и кнопка «Готово» зашиты в callback."""
    del assistant
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    parts = (query.data or "").split("|")
    if len(parts) < 4:
        await query.answer()
        return
    try:
        page = int(parts[1])
    except ValueError:
        page = 0
    prefix = parts[2]
    done = parts[3]
    current = ""
    data = await state.get_data()
    stored = data.get("flow_icon")
    if isinstance(stored, str):
        current = stored
    await query.answer()
    await R._edit_inline(
        message,
        "Выберите эмодзи.",
        screens._icons_keyboard(prefix, current, done=done, page=page),
    )
