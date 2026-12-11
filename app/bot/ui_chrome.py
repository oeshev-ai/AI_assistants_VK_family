"""Chrome/меню/busy/flow и middleware очистки чата."""

from __future__ import annotations

from app.bot.constants import (
    _CHROME,
    _CHROME_BUCKET,
    _FLOW_KEYS,
    _KEEP_OUTGOING,
    _LAST_MENU_MESSAGE,
    _LAST_MENU_SNAPSHOT,
    _MENU_ANCHOR,
    _MENU_BODY,
    _MENU_STALE,
    _SCREEN_KEYS,
    _SCREEN_PICKER,
    Any,
    Awaitable,
    BaseMiddleware,
    Callable,
    CallbackQuery,
    FSMContext,
    InlineKeyboardMarkup,
    Message,
    Token,
    VkBadRequest,
    VkObject,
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
from app.bot.states import MemoryFileSG
from app.vk.errors import (
    VkCantEditKind,
    VkEditTooOld,
    VkNetworkError,
    VkPermissionError,
)
from app.vk.types import MessageId, is_message_id, latest_outgoing_cmid, positive_int


def _query_message(query: CallbackQuery) -> Message | None:
    """Сообщение кнопки. Служебные callback без сообщения пропускаются."""
    message = query.message
    if isinstance(message, Message):
        return message
    return None


def _release_outgoing(token: Token[bool] | None) -> Token[bool] | None:
    """Снимает запрет учёта исходящих сообщений, если он ещё включён."""
    if token is not None:
        _KEEP_OUTGOING.reset(token)
    return None


async def _append_chrome(state: FSMContext, ids: list[MessageId]) -> None:
    """Запоминает служебные сообщения бота, чтобы позже убрать их из чата."""
    if not ids:
        return
    data = await state.get_data()
    current = data.get(_CHROME)
    merged: list[MessageId] = []
    if isinstance(current, list):
        merged.extend(item for item in current if is_message_id(item))
    for item in ids:
        if item not in merged:
            merged.append(item)
    if len(merged) > 50:
        merged = merged[-50:]
    await state.update_data({_CHROME: merged})


async def _reset_flow(state: FSMContext) -> None:
    """Сбрасывает шаг мастера и сохраняет id сообщения, которое держит меню."""
    data = await state.get_data()
    anchor = data.get(_MENU_ANCHOR)
    stale = data.get(_MENU_STALE)
    chrome = data.get(_CHROME)
    await state.clear()
    kept: dict[str, Any] = {}
    if is_message_id(anchor):
        kept[_MENU_ANCHOR] = anchor
    body = data.get(_MENU_BODY)
    if isinstance(body, dict):
        kept[_MENU_BODY] = body
    if isinstance(stale, list) and stale:
        kept[_MENU_STALE] = [item for item in stale if is_message_id(item)]
    if isinstance(chrome, list):
        kept[_CHROME] = chrome
    if kept:
        await state.update_data(kept)


async def _delete_bot_message(message: Message) -> None:
    """Удаляет сообщение бота. Сбой удаления остаётся в логе — это уборка."""
    from app.vk.errors import VkNetworkError

    try:
        await message.delete()
    except VkBadRequest as exc:
        if "message to delete not found" in str(exc):
            logger.debug("Сообщение уже удалено: %s", exc)
            return
        logger.warning("Не удалось удалить сообщение: %s", exc)
    except VkNetworkError as exc:
        logger.warning("Не удалось удалить сообщение (сеть): %s", exc)
    except Exception as exc:
        logger.warning("Не удалось удалить сообщение: %s", exc)


def _menu_ids_to_delete(data: dict[str, Any]) -> list[MessageId]:
    """Текущий якорь меню и неотёсанные старые сообщения с кнопками."""
    found: list[MessageId] = []
    seen: set[MessageId] = set()
    for item in (data.get(_MENU_ANCHOR), *(data.get(_MENU_STALE) or ())):
        if not is_message_id(item) or item in seen:
            continue
        seen.add(item)
        found.append(item)
    return found


async def _delete_menu_messages(
    message: Message, message_ids: list[MessageId]
) -> list[MessageId]:
    """Удаляет сообщения меню. Возвращает id, которые убрать не удалось."""
    bot = message.bot
    if bot is None or not message_ids:
        return list(message_ids)
    leftover: list[MessageId] = []
    for item in message_ids:
        try:
            await bot.delete_message(chat_id=message.chat.id, message_id=item)
        except VkBadRequest as exc:
            logger.debug(
                "menu_message_already_gone",
                chat_id=message.chat.id,
                message_id=item,
                error=str(exc),
            )
        except Exception as exc:
            leftover.append(item)
            logger.warning(
                "menu_message_delete_failed",
                chat_id=message.chat.id,
                message_id=item,
                error=str(exc),
            )
    return leftover[-20:]


async def _drop_menu_anchor(message: Message, state: FSMContext) -> None:
    """Убирает текущее меню из чата, чтобы оно не торчало среди реплик."""
    data = await state.get_data()
    leftover = await _delete_menu_messages(message, _menu_ids_to_delete(data))
    payload: dict[str, Any] = {
        _MENU_ANCHOR: None,
        _MENU_STALE: leftover,
        _MENU_BODY: None,
    }
    await state.update_data(payload)


async def _try_edit_chat_keyboard(
    message: Message, menu: InlineKeyboardMarkup, state: FSMContext
) -> bool:
    """Обновляет кнопки у сообщения, которое держит клавиатуру чата.

    ``False`` — править нечего или VK отклонил правку. Новое сообщение
    этот вызов не отправляет.
    """
    data = await state.get_data()
    stored = data.get(_MENU_ANCHOR)
    bot = getattr(message, "bot", None)
    if bot is None:
        return False
    cached = _menu_snapshot(data.get(_MENU_BODY))
    if cached is not None and is_message_id(stored):
        try:
            await bot.edit_message_reply_markup(
                chat_id=message.chat.id,
                message_id=stored,
                reply_markup=menu,
                snapshot=cached,
            )
        except VkBadRequest as exc:
            logger.warning(
                "menu_keyboard_edit_failed",
                chat_id=message.chat.id,
                message_id=stored,
                error=str(exc),
            )
        else:
            logger.info(
                "menu_keyboard_updated",
                chat_id=message.chat.id,
                message_id=stored,
            )
            return True
    visible = await _latest_outgoing_id(bot, message.chat.id, _keyboard_skip(message))
    anchor = visible if visible is not None else stored
    if not is_message_id(anchor):
        return False
    try:
        used = await bot.edit_message_reply_markup(
            chat_id=message.chat.id,
            message_id=anchor,
            reply_markup=menu,
        )
    except VkBadRequest as exc:
        logger.warning(
            "menu_keyboard_edit_failed",
            chat_id=message.chat.id,
            message_id=anchor,
            error=str(exc),
        )
        return False
    payload: dict[str, Any] = {}
    if anchor != stored:
        payload[_MENU_ANCHOR] = anchor
    if isinstance(used, dict):
        payload[_MENU_BODY] = used
    if payload:
        await state.update_data(payload)
    logger.info(
        "menu_keyboard_updated",
        chat_id=message.chat.id,
        message_id=anchor,
    )
    return True


def _menu_snapshot(raw: object) -> dict[str, str] | None:
    if not isinstance(raw, dict):
        return None
    text = raw.get("text")
    media = raw.get("attachment")
    text_s = text if isinstance(text, str) else ""
    media_s = media if isinstance(media, str) else ""
    if not text_s and not media_s:
        return None
    return {"text": text_s, "attachment": media_s}


def _keyboard_skip(message: Message) -> set[int]:
    """Экран, с которого нажали кнопку, и реплики, которые сейчас удалятся.

    Берётся ``conversation_message_id``: глобальный ``message_id`` входящего
    может совпасть с cmid чужого исходящего.
    """
    skip: set[int] = set()
    own = positive_int(getattr(message, "conversation_message_id", None))
    if own:
        skip.add(own)
    bucket = _CHROME_BUCKET.get()
    if bucket:
        skip.update(positive_int(item) for item in bucket)
        skip.discard(0)
    return skip


async def _latest_outgoing_id(bot: object, chat_id: int, skip: set[int]) -> int | None:
    """Последнее сообщение сообщества: на нём VK держит клавиатуру чата."""
    client = getattr(bot, "client", None)
    call = getattr(client, "call", None)
    if not callable(call):
        return None
    try:
        raw = await call(
            "messages.getHistory",
            peer_id=int(chat_id),
            count=40,
            group_id=getattr(client, "group_id", None) or None,
        )
    except (VkBadRequest, VkNetworkError, VkPermissionError):
        return None
    return latest_outgoing_cmid(raw, skip)


async def _apply_reply_menu(
    message: Message, menu: InlineKeyboardMarkup, state: FSMContext
) -> None:
    """Ставит клавиатуру чата: Персоны, Темы, Настройки под полем ввода.

    Повтор обновляет кнопки у уже отправленного сообщения. Новое сообщение
    нужно, только если прежнее уже нельзя править.
    """
    if await _try_edit_chat_keyboard(message, menu, state):
        return
    token = _KEEP_OUTGOING.set(True)
    try:
        sent = await message.answer("Главное меню", reply_markup=menu)
    finally:
        _KEEP_OUTGOING.reset(token)
    await state.update_data({_MENU_ANCHOR: sent.message_id, _MENU_STALE: []})


async def _sweep_chrome(message: Message, state: FSMContext) -> None:
    """Удаляет настройки и прочие служебные реплики.

    Сообщение /menu не входит в служебные и здесь не удаляется.
    """
    stored = await state.get_data()
    raw_ids = stored.get(_CHROME)
    if not isinstance(raw_ids, list) or not raw_ids:
        return
    anchor = stored.get(_MENU_ANCHOR)
    bot = message.bot
    if bot is not None:
        from app.vk.errors import VkNetworkError

        for item in raw_ids:
            if not is_message_id(item) or item == anchor:
                continue
            try:
                await bot.delete_message(chat_id=message.chat.id, message_id=item)
            except VkBadRequest:
                logger.debug(
                    "Служебное сообщение уже удалено chat_id=%s message_id=%s",
                    message.chat.id,
                    item,
                )
            except (VkNetworkError, Exception) as exc:
                logger.warning(
                    "chrome_delete_failed",
                    chat_id=message.chat.id,
                    message_id=item,
                    error=str(exc),
                )
    refreshed = await state.get_data()
    for key in _SCREEN_KEYS:
        refreshed.pop(key, None)
    refreshed[_CHROME] = []
    await state.set_data(refreshed)


async def _cleanup_wizard_ui(
    message: Message,
    state: FSMContext,
    *,
    also_delete: list[MessageId] | None = None,
) -> None:
    """Сразу убирает UI мастера. Нужно после шагов, которые заканчиваются callback.

    Обычная очистка срабатывает только на Message; «Готово» при создании
    персоны — callback, поэтому экран моделей иначе остаётся в чате.
    """
    stored = await state.get_data()
    merged: list[MessageId] = []
    raw_ids = stored.get(_CHROME)
    if isinstance(raw_ids, list):
        merged.extend(item for item in raw_ids if is_message_id(item))
    for item in also_delete or []:
        if item not in merged:
            merged.append(item)
    await state.update_data({_CHROME: merged})
    await _sweep_chrome(message, state)


class _CleanChat(BaseMiddleware):
    """Убирает служебные реплики бота.

    Клавиатура «Персоны / Темы / Настройки» остаётся под полем ввода.
    """

    async def __call__(
        self,
        handler: Callable[[VkObject, dict[str, Any]], Awaitable[Any]],
        event: VkObject,
        data: dict[str, Any],
    ) -> Any:
        state = data.get("state")
        bucket: list[MessageId] = []
        token = _CHROME_BUCKET.set(bucket)
        menu_token = _LAST_MENU_MESSAGE.set(None)
        snap_token = _LAST_MENU_SNAPSHOT.set(None)
        try:
            if isinstance(event, Message) and isinstance(state, FSMContext):
                current = await state.get_state()
                # «Добавить файл» как раз ждёт фото или документ.
                waiting_file = current == MemoryFileSG.upload.state
                if (
                    current is not None
                    and not waiting_file
                    and (event.photo or event.document)
                ):
                    keep = _KEEP_OUTGOING.set(True)
                    try:
                        await event.answer(
                            "Сначала завершите текущий шаг или нажмите /cancel."
                        )
                    finally:
                        _release_outgoing(keep)
                    return None
                await _sweep_chrome(event, state)
            return await handler(event, data)
        finally:
            menu_id = _LAST_MENU_MESSAGE.get()
            menu_body = _LAST_MENU_SNAPSHOT.get()
            _LAST_MENU_MESSAGE.reset(menu_token)
            _LAST_MENU_SNAPSHOT.reset(snap_token)
            if isinstance(state, FSMContext) and is_message_id(menu_id):
                payload: dict[str, Any] = {_MENU_ANCHOR: menu_id}
                remembered = _menu_snapshot(menu_body)
                if remembered is not None:
                    payload[_MENU_BODY] = remembered
                await state.update_data(payload)
            if isinstance(state, FSMContext):
                await _append_chrome(state, bucket)
            _CHROME_BUCKET.reset(token)


async def _forget_message_screens(
    state: FSMContext, message_id: MessageId, *extra_keys: str
) -> None:
    """Сбрасывает screen_* (и доп. ключи), если они указывают на это сообщение."""
    data = await state.get_data()
    changed = False
    for key in (*_SCREEN_KEYS, *extra_keys):
        if data.get(key) == message_id:
            data.pop(key, None)
            changed = True
    if changed:
        await state.set_data(data)


async def _dismiss_open_picker(message: Message, state: FSMContext) -> None:
    """Удаляет отдельный экран выбора, если он ещё висит в чате."""
    data = await state.get_data()
    picker_id = data.get(_SCREEN_PICKER)
    bot = message.bot
    if not is_message_id(picker_id) or bot is None or picker_id == message.message_id:
        return
    try:
        await bot.delete_message(chat_id=message.chat.id, message_id=picker_id)
    except VkBadRequest as exc:
        logger.warning("Не удалось закрыть выбор модели: %s", exc)
    data.pop(_SCREEN_PICKER, None)
    await state.set_data(data)


async def _close_screen(message: Message, state: FSMContext, key: str) -> None:
    """Удаляет экран с кнопками и забывает его id, чтобы не править пустое место."""
    from app.vk.errors import VkNetworkError

    try:
        await message.delete()
    except (VkBadRequest, VkNetworkError) as exc:
        logger.warning("Не удалось удалить экран: %s", exc)
    await _forget_message_screens(state, message.message_id, key)


async def _edit_inline(
    message: Message, text: str, markup: InlineKeyboardMarkup | None
) -> None:
    """Правит текст и кнопки. Тот же текст VK не считает ошибкой.

    909 и 920: экран старше суток или нередактируемого типа заменяется новым.
    """
    try:
        await message.edit_text(text, reply_markup=markup)
    except VkBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return
        logger.warning("Не удалось обновить сообщение: %s", exc)
        if isinstance(exc, (VkEditTooOld, VkCantEditKind)):
            await message.answer(text, reply_markup=markup)


_BUSY_STEP = (
    "Сначала завершите текущий шаг или нажмите «Отмена», затем пришлите файл ещё раз."
)


async def _reject_if_busy(message: Message, state: FSMContext) -> bool:
    """True, если открыт wizard: медиа/голос не берём и говорим об этом."""
    if await state.get_state() is None:
        return False
    await message.answer(_BUSY_STEP)
    return True


async def _drop_flow(state: FSMContext) -> None:
    """Выходит из пошагового ввода и сохраняет id уже открытых экранов."""
    data = await state.get_data()
    kept = {key: value for key, value in data.items() if key not in _FLOW_KEYS}
    await state.set_state(None)
    await state.set_data(kept)


async def _upsert_screen(
    message: Message,
    state: FSMContext,
    key: str,
    text: str,
    markup: InlineKeyboardMarkup,
) -> None:
    """Правит уже открытый экран. Новое сообщение — если править нечего.

    Сообщение с клавиатурой чата не трогаем: иначе нижние кнопки сменятся
    inline-клавиатурой экрана.
    """
    data = await state.get_data()
    bot = message.bot
    screen_id = data.get(key)
    pressed = getattr(message, "message_id", None)
    # Кнопка на уже открытом экране заменяет этот пузырь, даже если ключ другой.
    owns_screen = is_message_id(pressed) and any(
        data.get(item) == pressed for item in _SCREEN_KEYS
    )
    target: MessageId | None = None
    if owns_screen:
        target = pressed
    elif is_message_id(screen_id):
        target = screen_id

    if target is not None and bot is not None:
        try:
            await bot.edit_message_text(
                text,
                chat_id=message.chat.id,
                message_id=target,
                reply_markup=markup,
            )
        except VkBadRequest as exc:
            lowered = str(exc).lower()
            if "message is not modified" in lowered:
                if owns_screen and data.get(key) != target:
                    await state.update_data({key: target})
                return
            logger.warning("Не удалось обновить экран: %s", exc)
        else:
            if owns_screen and data.get(key) != target:
                await state.update_data({key: target})
            return

    sent = await message.answer(text, reply_markup=markup)
    sent_id = getattr(sent, "conversation_message_id", None) or sent.message_id
    await state.update_data({key: sent_id})
