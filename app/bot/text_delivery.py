"""Доставка текста, flood-wait, typing, stream edit."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from app.bot.constants import (
    MSG_INTERNAL,
    MSG_TIMEOUT,
    MSG_UNAVAILABLE,
    STREAM_TYPING_INTERVAL,
    Any,
    AssistAIError,
    Awaitable,
    Bot,
    Callable,
    CallbackQuery,
    InlineKeyboardMarkup,
    Message,
    VkBadRequest,
    asyncio,
    httpx,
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
from app.bot.vk_text import (
    MAX_TEXT_SAFE,
    clip_max_text,
    max_text_units,
    split_max_text,
    to_plain,
)
from app.vk.errors import VkCantEditKind, VkEditTooOld, VkRetryAfter


def _public_error(exc: BaseException) -> str:
    """Текст для пользователя. Подробности исключения наружу не выходят."""
    cause = exc.__cause__
    if isinstance(exc, httpx.TimeoutException) or isinstance(
        cause, httpx.TimeoutException
    ):
        return MSG_TIMEOUT
    if isinstance(exc, AssistAIError):
        if exc.error_code == "INPUT_TOO_LARGE":
            return exc.message
        return MSG_UNAVAILABLE
    return MSG_INTERNAL


def _log_handler_error(exc: BaseException) -> None:
    if isinstance(exc, AssistAIError):
        logger.error("AssistAI ошибка: %s", exc.message)
        return
    if isinstance(exc, httpx.TimeoutException):
        logger.error("Превышено время ожидания внешнего сервиса")
        return
    logger.exception("Непредвиденная ошибка")


def _message_too_long(exc: VkBadRequest) -> bool:
    text = str(exc).lower()
    return "message is too long" in text or "message_too_long" in text


async def _send_text(message: Message, text: str) -> None:
    """Отправляет текст частями.

    Кусок не длиннее MAX_TEXT_SAFE символов (потолок VK — 4096).
    VkBadRequest не пробрасывается: ответ уже оплачен, а отказ
    sendMessage иначе откатывает ход.
    """
    payload = text.strip() or "Пустой ответ."
    await _deliver_text(message, payload)


async def _deliver_text(message: Message, payload: str) -> bool:
    """False — кусок не ушёл, хвост слать не нужно."""
    for chunk in split_max_text(payload, MAX_TEXT_SAFE):
        if not await _answer_chunk(message, chunk):
            return False
    return True


_FLOOD_WAIT_LIMIT = 30


async def _retry_after_flood(send: Callable[[], Awaitable[Any]]) -> Any:
    """429: пауза не дольше 30 с и один повтор. Дольше — False, без ожидания.

    Пауза стоит внутри лока чата. Десятки секунд ``retry_after`` блокировали
    бы ход и резерв бюджета.
    """
    try:
        return await send()
    except VkRetryAfter as exc:
        pause = exc.retry_hint if exc.retry_hint is not None else float(exc.retry_after)
        if pause > _FLOOD_WAIT_LIMIT:
            logger.warning(
                "Flood control VK, пауза %s с длиннее %s с",
                pause,
                _FLOOD_WAIT_LIMIT,
            )
            return False
        logger.warning("Flood control VK, пауза %s с", pause)
        await asyncio.sleep(min(pause, _FLOOD_WAIT_LIMIT))
        return await send()


def _flood_refused() -> VkRetryAfter:
    """Отказ без паузы. Тип тот же, что ловят отправка фото и очередь доставки."""
    from app.vk.errors import SendMessage

    return VkRetryAfter(
        method=SendMessage(chat_id=0, text=""),
        message="Flood control exceeded",
        retry_after=_FLOOD_WAIT_LIMIT + 1,
    )


async def _flood_send(send: Callable[[], Awaitable[Any]]) -> Any:
    """Повтор flood control. Слишком длинная пауза и второй 429 — ``VkRetryAfter``."""
    sent = await _retry_after_flood(send)
    if sent is False:
        raise _flood_refused()
    return sent


async def _answer_chunk(message: Message, chunk: str) -> bool:
    try:
        if await _retry_after_flood(lambda: message.answer(chunk)) is False:
            return False
        return True
    except VkRetryAfter as exc:
        logger.warning("Повтор после flood control не прошёл: %s", exc)
        return False
    except VkBadRequest as exc:
        if not _message_too_long(exc):
            logger.warning("Не удалось отправить сообщение: %s", exc)
            return False
        logger.warning("Сообщение длиннее лимита VK, режу повторно: %s", exc)
        return await _answer_halved(message, chunk)


async def _answer_halved(message: Message, chunk: str) -> bool:
    """Один запасной рез пополам. Повторный отказ наружу не уходит."""
    shorter = clip_max_text(chunk, max(1, max_text_units(chunk) // 2))
    if not shorter or shorter == chunk:
        return False
    try:
        if await _retry_after_flood(lambda: message.answer(shorter)) is False:
            return False
    except VkRetryAfter as exc:
        logger.warning("Повтор после flood control не прошёл: %s", exc)
        return False
    except VkBadRequest as exc:
        logger.warning("Повторная отправка отклонена: %s", exc)
        return False
    rest = chunk[len(shorter) :]
    if rest:
        return await _deliver_text(message, rest)
    return True


async def _edit_or_answer(
    query: CallbackQuery, text: str, keyboard: InlineKeyboardMarkup | None = None
) -> None:
    """Редактирует сообщение кнопки. Повтор того же текста не считается ошибкой."""
    message = query.message
    if not isinstance(message, Message):
        return
    try:
        if (
            await _retry_after_flood(
                lambda: message.edit_text(text, reply_markup=keyboard)
            )
            is False
        ):
            return
    except VkRetryAfter as exc:
        logger.warning("Повтор после flood control не прошёл: %s", exc)
        return
    except VkBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return
        logger.warning("Не удалось отредактировать сообщение: %s", exc)


async def _keep_typing(bot: Bot, chat_id: int, stop: asyncio.Event) -> None:
    """Держит «печатает…», пока идёт ход. Сбой индикатора ответ не отменяет."""
    while not stop.is_set():
        try:
            await bot.send_chat_action(chat_id=chat_id, action="typing")
        except Exception:
            logger.warning("chat_action_typing_failed", chat_id=chat_id)
        try:
            await asyncio.wait_for(stop.wait(), timeout=STREAM_TYPING_INTERVAL)
        except TimeoutError:
            continue
        else:
            return


@asynccontextmanager
async def _typing_while(bot: Bot | None, chat_id: int) -> AsyncIterator[None]:
    """Повторяет typing, в том числе пока stream_chat ждёт инструмент."""
    if bot is None:
        yield
        return
    stop = asyncio.Event()
    task = asyncio.create_task(_keep_typing(bot, chat_id, stop))
    try:
        yield
    finally:
        stop.set()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _note_tool_progress(names: list[str], delta_text: str) -> str:
    """Статус на время инструмента: «🎨 generate_image…»."""
    cleaned = delta_text.strip()
    name = cleaned.split(maxsplit=1)[0] if cleaned else ""
    if name and name not in names:
        names.append(name)
    if not names:
        return "🎨 Инструмент…"
    return f"🎨 {', '.join(names)}…"


async def _edit_stream(status: Message, text: str, previous: str) -> str:
    """Обновляет черновик ответа. 909/920 — новое сообщение, стрим продолжается в нём."""
    from app.bot.vk_text import VK_EDIT_TEXT_LIMIT

    visible = clip_max_text(text, min(MAX_TEXT_SAFE, VK_EDIT_TEXT_LIMIT))
    if not visible or visible == previous:
        return previous
    try:
        if await _retry_after_flood(lambda: status.edit_text(visible)) is False:
            return previous
    except (VkEditTooOld, VkCantEditKind) as exc:
        logger.info("vk_edit_fallback", error_code=getattr(exc, "error_code", None))
        sent = await status.answer(visible)
        if isinstance(sent, Message):
            status.message_id = sent.message_id
            status.conversation_message_id = sent.conversation_message_id
        return visible
    except VkRetryAfter as exc:
        logger.warning("Повтор после flood control не прошёл: %s", exc)
        return previous
    except VkBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return previous
        logger.warning("Не удалось обновить сообщение: %s", exc)
        return previous
    return visible


async def _edit_upload_status(status: Message, text: str) -> None:
    """Меняет строку прогресса загрузки. Сбой правки не отменяет расшифровку."""
    try:
        if await _retry_after_flood(lambda: status.edit_text(text)) is False:
            return
    except VkRetryAfter as exc:
        logger.warning("Повтор после flood control не прошёл: %s", exc)
    except VkBadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            logger.warning("Не удалось обновить статус загрузки: %s", exc)


async def _send_overflow(message: Message, text: str) -> None:
    """Доставляет хвост ответа, который не поместился в редактируемое сообщение.

    Срез идёт по плоскому тексту: ``**`` и ссылки короче исходной строки,
    и ``text[len(head):]`` иначе отправлял окончание ответа отдельным сообщением.
    """
    plain = to_plain(text)
    if len(plain) <= MAX_TEXT_SAFE:
        return
    rest = plain[MAX_TEXT_SAFE:]
    if rest.strip():
        await _deliver_text(message, rest)
