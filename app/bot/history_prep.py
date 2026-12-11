"""Подготовка истории и входного бюджета хода."""

from __future__ import annotations

from app.bot import models as M
from app.bot.constants import (
    MSG_HISTORY,
    MSG_PROFILE,
    Any,
    AssistAIClient,
    AssistAIError,
    AssistantProfile,
    AssistantStorage,
    AssistantStorageError,
    Message,
    TopicHistoryStorage,
    compose_system_prompt,
    json,
    logger,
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
from app.infra.settings import get_settings
from app.llm.context import estimate_tokens
from app.storage.message_trim import shrink_to_token_limit, trim_messages


async def _active_profile(chat_id: int, storage: AssistantStorage) -> AssistantProfile:
    """Возвращает активную персону. Пустой чат получает «Стандартный»."""
    profile = await storage.get_active_assistant(chat_id)
    if profile is None:
        raise AssistantStorageError("Активная персона не найдена.")
    return profile


async def _prepare_messages(
    chat_id: int,
    assistant_id: str,
    user_text: str,
    topic_id: str,
    storage: TopicHistoryStorage,
    profile: AssistantProfile,
    *,
    assistant: AssistAIClient | None = None,
) -> list[dict[str, Any]]:
    """Добавляет реплику пользователя и собирает запрос для активной персоны.

    В модель уходит системный промпт профиля и история темы без старых
    ``system``. ``stream_chat`` дописывает tool-сообщения в переданный список,
    поэтому это копия: черновики не попадают в Redis.
    """
    limit = M._history_limit(profile)
    await storage.append_message(
        chat_id,
        assistant_id,
        topic_id,
        {"role": "user", "content": user_text},
        limit,
    )
    stored = await storage.get_history(chat_id, assistant_id, topic_id)
    dialog = _dialog_for_model(stored)
    if len(dialog) != len(stored):
        # Промпт персоны подставляется только в запрос. Старый system в теме
        # занимает слот trim и расходится с активной персоной — убираем.
        await storage.clear_topic(chat_id, assistant_id, topic_id)
        for item in dialog:
            await storage.append_message(
                chat_id, assistant_id, topic_id, item, storage.max_length
            )
        stored = await storage.get_history(chat_id, assistant_id, topic_id)
        dialog = _dialog_for_model(stored)
    dialog = _history_for_request(dialog, profile)
    system = await _system_for_turn(profile.system_prompt, assistant, user_text)
    return await _fit_turn_input(
        [
            {
                "role": "system",
                "content": system,
            },
            *dialog,
        ],
        model=profile.text_model,
    )


async def _prepare_messages_with_image(
    chat_id: int,
    assistant_id: str,
    multimodal_content: list[dict[str, Any]],
    history_placeholder: str,
    topic_id: str,
    storage: TopicHistoryStorage,
    profile: AssistantProfile,
    *,
    assistant: AssistAIClient | None = None,
) -> list[dict[str, Any]]:
    """Пишет текстовый заменитель в тему, а в модель отдаёт multimodal user."""
    limit = M._history_limit(profile)
    await storage.append_message(
        chat_id,
        assistant_id,
        topic_id,
        {"role": "user", "content": history_placeholder},
        limit,
    )
    stored = await storage.get_history(chat_id, assistant_id, topic_id)
    dialog = _dialog_for_model(stored)
    if len(dialog) != len(stored):
        await storage.clear_topic(chat_id, assistant_id, topic_id)
        for item in dialog:
            await storage.append_message(
                chat_id, assistant_id, topic_id, item, storage.max_length
            )
        stored = await storage.get_history(chat_id, assistant_id, topic_id)
        dialog = _dialog_for_model(stored)
    dialog = _history_for_request(dialog, profile)
    prior = dialog[:-1] if dialog else []
    system = await _system_for_turn(
        profile.system_prompt, assistant, history_placeholder
    )
    return await _fit_turn_input(
        [
            {
                "role": "system",
                "content": system,
            },
            *prior,
            {"role": "user", "content": multimodal_content},
        ],
        model=profile.text_model,
    )


async def _system_for_turn(
    persona_prompt: str,
    assistant: AssistAIClient | None,
    query: str,
) -> str:
    """Промпт персоны и, если память включена, блок фактов. В Redis его нет."""
    system = compose_system_prompt(persona_prompt)
    if assistant is None:
        return system
    from app.memory.retrieve import load_memory_block

    block = await load_memory_block(assistant, query)
    if not block:
        return system
    return f"{system}\n\n{block}"


def _strip_generation_ids(content: str) -> str:
    """Убирает generation_id из истории перед тем, как она снова уйдёт в модель."""
    try:
        payload = json.loads(content)
    except ValueError:
        return content
    if not isinstance(payload, dict):
        return content
    changed = False
    if "generation_ids" in payload:
        payload.pop("generation_ids", None)
        changed = True
    raw_images = payload.get("images")
    if isinstance(raw_images, list):
        for item in raw_images:
            if isinstance(item, dict) and "generation_id" in item:
                item.pop("generation_id", None)
                changed = True
    if not changed:
        return content
    return json.dumps(payload, ensure_ascii=False)


def _dialog_for_model(stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Копия истории без system и без generation_id."""
    dialog: list[dict[str, Any]] = []
    for item in stored:
        if item.get("role") == "system":
            continue
        copy = dict(item)
        # Служебный флаг обрыва не должен уйти провайдеру: незнакомое поле даёт 400.
        copy.pop("interrupted", None)
        content = copy.get("content")
        if (
            copy.get("role") == "tool"
            and isinstance(content, str)
            and "generation_id" in content
        ):
            copy["content"] = _strip_generation_ids(content)
        dialog.append(copy)
    return dialog


def _attach_generation_ids(
    messages: list[dict[str, Any]], images: list[dict[str, Any]]
) -> None:
    """Кладёт generation_id в сохранённый tool-JSON, не в ответ модели этого хода."""
    pending = [
        image.get("generation_id") if isinstance(image, dict) else None
        for image in images
    ]
    if not any(isinstance(item, str) and item for item in pending):
        return
    last_tool: dict[str, Any] | None = None
    for message in messages:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        last_tool = message
        try:
            payload = json.loads(message["content"])
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        raw_images = payload.get("images")
        if not isinstance(raw_images, list):
            continue
        changed = False
        for item in raw_images:
            if not pending:
                break
            generation_id = pending.pop(0)
            if (
                isinstance(item, dict)
                and isinstance(generation_id, str)
                and generation_id
            ):
                item["generation_id"] = generation_id
                changed = True
        if changed:
            message["content"] = json.dumps(payload, ensure_ascii=False)
    leftover = [item for item in pending if isinstance(item, str) and item]
    if leftover and last_tool is not None and isinstance(last_tool.get("content"), str):
        try:
            payload = json.loads(last_tool["content"])
        except ValueError:
            return
        if isinstance(payload, dict) and "generation_id" not in last_tool["content"]:
            payload["generation_ids"] = leftover
            last_tool["content"] = json.dumps(payload, ensure_ascii=False)


def _compact_tool_content(content: str) -> str:
    """Убирает URL и base64 из результата медиа-инструмента."""
    try:
        payload = json.loads(content)
    except ValueError:
        return content
    if not isinstance(payload, dict):
        return content
    compacted = dict(payload)
    changed = False
    for key in ("url", "b64_json", "audio", "video", "data"):
        value = compacted.get(key)
        if isinstance(value, str) and (value.startswith("http") or len(value) > 80):
            compacted.pop(key, None)
            changed = True
    raw_images = compacted.get("images")
    if isinstance(raw_images, list):
        compacted["images"] = [
            {"type": item.get("type")}
            if isinstance(item, dict) and "type" in item
            else {"type": "unknown"}
            for item in raw_images
        ]
        changed = True
        if "status" not in compacted:
            compacted["status"] = "success"
        if "note" not in compacted:
            compacted["note"] = "Медиа уже отправлено, повторно не вызывать."
        return json.dumps(compacted, ensure_ascii=False)
    if not changed:
        return content
    if "note" not in compacted:
        compacted["note"] = "Медиа уже отправлено, повторно не вызывать."
    return json.dumps(compacted, ensure_ascii=False)


def _tool_call_ids(message: dict[str, Any]) -> list[str]:
    """Идентификаторы ``tool_calls``. Пустой список — вызовов нет или они битые."""
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    ids: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            ids.append(call_id)
    return ids


def _drop_open_tool_round(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Оставляет закрытые раунды. Хвост ``tool_calls`` без всех ``role: tool`` срезается.

    Иначе следующий ход получает 400: у вызова нет парного ответа инструмента.
    """
    kept: list[dict[str, Any]] = []
    index = 0
    total = len(messages)
    while index < total:
        item = messages[index]
        pending = _tool_call_ids(item) if item.get("role") == "assistant" else []
        if item.get("role") != "assistant" or not item.get("tool_calls"):
            if item.get("role") == "tool":
                index += 1
                continue
            kept.append(item)
            index += 1
            continue
        if not pending:
            break
        needed = set(pending)
        cursor = index + 1
        matched: list[dict[str, Any]] = []
        while cursor < total and messages[cursor].get("role") == "tool":
            call_id = messages[cursor].get("tool_call_id")
            if isinstance(call_id, str) and call_id in needed:
                needed.discard(call_id)
                matched.append(messages[cursor])
            cursor += 1
        if needed:
            break
        kept.append(item)
        kept.extend(matched)
        index = cursor
    return kept


def _sanitize_history_message(message: dict[str, Any]) -> dict[str, Any] | None:
    """Готовит сообщение раунда модели к записи в тему.

    System и user не сохраняем здесь: user уже записан в ``_prepare_messages``.
    Reasoning убираем, чтобы не тащить его в следующие запросы других моделей.
    """
    role = message.get("role")
    if role not in {"assistant", "tool"}:
        return None
    stored = {
        key: value
        for key, value in message.items()
        if key not in {"reasoning", "reasoning_content"}
    }
    if role == "tool" and isinstance(stored.get("content"), str):
        stored["content"] = _compact_tool_content(stored["content"])
    return stored


def _image_prompts_from_messages(messages: list[dict[str, Any]]) -> list[str]:
    """Достаёт prompt из коротких JSON-ответов generate_image."""
    prompts: list[str] = []
    for item in messages:
        if item.get("role") != "tool":
            continue
        content = item.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        prompt = payload.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            prompts.append(prompt.strip())
    return prompts


def _image_completion_text(messages: list[dict[str, Any]], image_count: int) -> str:
    """Текст-заглушка, если модель сгенерировала картинку без финальной реплики."""
    prompts = _image_prompts_from_messages(messages)
    if len(prompts) == 1:
        subject = f"по запросу: «{prompts[0]}»"
    elif prompts:
        joined = "; ".join(prompts[:3])
        subject = f"по запросам: «{joined}»"
    else:
        subject = f"({image_count} шт.)"
    return (
        f"Сгенерировано изображение {subject}. "
        "Картинка уже отправлена пользователю в чат. "
        "Повторно вызывать generate_image для этого запроса не нужно."
    )


async def _remember_model_turn(
    chat_id: int,
    assistant_id: str,
    topic_id: str,
    storage: TopicHistoryStorage,
    new_messages: list[dict[str, Any]],
    *,
    answer: str,
    images: list[dict[str, Any]],
    interrupted: bool = False,
    history_limit: int | None = None,
) -> None:
    """Пишет в тему tool-раунд и финальный ответ без сырых картинок.

    Без этого при возврате к теме модель снова вызывает generate_image:
    в истории был только user, а успех инструмента терялся вместе с копией
    ``stream_chat``.
    """
    limit = storage.max_length if history_limit is None else history_limit
    to_store: list[dict[str, Any]] = []
    for item in new_messages:
        cleaned = _sanitize_history_message(item)
        if cleaned is not None:
            to_store.append(cleaned)
    to_store = _drop_open_tool_round(to_store)

    _attach_generation_ids(to_store, images)
    final_text = answer.strip()
    if not final_text and images:
        final_text = _image_completion_text(new_messages, len(images))

    final_index: int | None = None
    for index in range(len(to_store) - 1, -1, -1):
        item = to_store[index]
        if item.get("role") == "assistant" and not item.get("tool_calls"):
            final_index = index
            break

    if final_index is not None:
        if final_text:
            to_store[final_index]["content"] = final_text
            if interrupted:
                to_store[final_index]["interrupted"] = True
        else:
            # Пустой финал без картинок в историю не пишем.
            to_store.pop(final_index)
    elif final_text:
        final_message: dict[str, Any] = {
            "role": "assistant",
            "content": final_text,
        }
        if interrupted:
            final_message["interrupted"] = True
        to_store.append(final_message)

    if not to_store:
        return

    await storage.append_messages(chat_id, assistant_id, topic_id, to_store, limit)


async def _active_topic(
    chat_id: int, assistant_id: str, storage: TopicHistoryStorage
) -> str:
    """Возвращает активную тему персоны. На первом сообщении создаёт «Общая»."""
    return await storage.ensure_active(chat_id, assistant_id, "Общая")


async def _reply_history_error(message: Message) -> None:
    logger.exception("Ошибка хранилища истории, chat_id=%s", message.chat.id)
    await message.answer(MSG_HISTORY)


async def _reply_profile_error(message: Message) -> None:
    logger.exception("Ошибка хранилища профилей, chat_id=%s", message.chat.id)
    await message.answer(MSG_PROFILE)


_INTERRUPTED_MARK = "…ответ прерван"
_INPUT_TOO_LARGE = "Запрос слишком большой. Сократите текст или начните новую тему"


def _history_for_request(
    dialog: list[dict[str, Any]], profile: AssistantProfile
) -> list[dict[str, Any]]:
    """Кламп на чтении: пониженный лимит не уезжает в модель ни одним ходом."""
    settings = get_settings()
    limit = M._history_limit(profile)
    before = len(dialog)
    trimmed = trim_messages(dialog, limit, max_chars=settings.history_max_chars)
    if len(trimmed) < before:
        logger.info(
            "history_trimmed",
            kept=len(trimmed),
            dropped=before - len(trimmed),
        )
    return trimmed


async def _fit_turn_input(
    messages: list[dict[str, Any]],
    *,
    model: str | None,
) -> list[dict[str, Any]]:
    """Обрезает вход хода. Слишком большой ход не отправляется."""
    settings = get_settings()
    before = len(messages)
    fitted = trim_messages(
        messages,
        max(before, 1),
        max_chars=settings.history_max_chars,
        protect_tail=1,
    )
    fitted = shrink_to_token_limit(
        fitted,
        token_limit=settings.turn_input_token_limit,
        chars_per_token=settings.chars_per_token,
        protect_tail=1,
    )
    tokens = estimate_tokens(fitted, chars_per_token=settings.chars_per_token)
    if len(fitted) < before:
        logger.info(
            "input_trimmed",
            model=model,
            kept=len(fitted),
            dropped=before - len(fitted),
            tokens=tokens,
        )
    if tokens > settings.turn_input_token_limit:
        logger.info("input_refused", reason="too_large", model=model, tokens=tokens)
        raise AssistAIError(_INPUT_TOO_LARGE, error_code="INPUT_TOO_LARGE")
    return fitted
