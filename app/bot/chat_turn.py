"""Блокировка хода чата, обработка сообщения, восстановление стрима."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.bot import models as M
from app.bot.constants import (
    _KEEP_OUTGOING,
    MSG_INTERNAL,
    Any,
    AssistAIClient,
    AssistAIError,
    AssistantStorage,
    AssistantStorageError,
    FSMContext,
    ImageModelScope,
    InputKind,
    MediaTurnScope,
    Message,
    Token,
    TopicHistoryStorage,
    TopicStorageError,
    UploadRequestContext,
    UserMedia,
    asyncio,
    bind_request_context,
    clear_request_context,
    httpx,
    logger,
    reset_upload_request_context,
    reset_user_media,
    sentry_sdk,
    set_upload_request_context,
    set_user_media,
    stream_edit_interval,
)
from app.bot.history_prep import (
    _INTERRUPTED_MARK,
    _active_profile,
    _active_topic,
    _image_completion_text,
    _prepare_messages,
    _remember_model_turn,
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
from app.bot.outbound_media import (
    _send_extracted_images,
    _send_outbound_media,
    _send_voice_reply,
)
from app.bot.text_delivery import (
    _edit_stream,
    _log_handler_error,
    _note_tool_progress,
    _public_error,
    _send_overflow,
    _send_text,
    _typing_while,
)
from app.bot.ui_chrome import _append_chrome, _delete_bot_message, _release_outgoing
from app.bot.vk_text import (
    MAX_TEXT_SAFE,
    clip_max_text,
)
from app.infra.request_user import bind_request_user
from app.llm.video_settings import VideoSettingsScope, video_settings_from


def _interrupted_answer(parts: list[str]) -> str:
    """Уже полученный текст с пометкой обрыва. Пусто, если ответа ещё не было."""
    text = "".join(parts).strip()
    if not text:
        return ""
    if text.endswith(_INTERRUPTED_MARK):
        return text
    return f"{text}\n{_INTERRUPTED_MARK}"


class _ChatTurnGate:
    """Лок чата и число ходов, которые его держат или ждут."""

    __slots__ = ("lock", "users")

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.users = 0


_chat_turn_locks: dict[int, _ChatTurnGate] = {}
_chat_turn_locks_guard = asyncio.Lock()


@asynccontextmanager
async def _chat_turn(chat_id: int) -> AsyncIterator[None]:
    """Сериализует ходы одного чата. Пустой чат из словаря убирается.

    ``users`` растёт до захвата лока и падает после выхода, оба раза под
    общим замком. Иначе между отпусканием лока и удалением записи соседний
    ход успевает взять тот же лок, а новый ход создаёт второй и идёт параллельно.
    """
    async with _chat_turn_locks_guard:
        gate = _chat_turn_locks.get(chat_id)
        if gate is None:
            gate = _ChatTurnGate()
            _chat_turn_locks[chat_id] = gate
        gate.users += 1
        lock = gate.lock
    try:
        async with lock:
            yield
    finally:
        async with _chat_turn_locks_guard:
            gate.users -= 1
            if gate.users == 0 and _chat_turn_locks.get(chat_id) is gate:
                del _chat_turn_locks[chat_id]


async def _process_user_message(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    user_text: str,
    input_kind: InputKind = "text",
    status: Message | None = None,
    user_media: list[UserMedia] | None = None,
) -> None:
    """Общий pipeline текста и распознанного голоса в активной теме."""
    chat_id = message.chat.id
    async with _chat_turn(chat_id):
        await _process_user_message_locked(
            message,
            assistant,
            topic_storage,
            assistant_storage,
            state,
            user_text=user_text,
            input_kind=input_kind,
            status=status,
            user_media=user_media,
        )


async def _process_user_message_locked(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    user_text: str,
    input_kind: InputKind = "text",
    status: Message | None = None,
    user_media: list[UserMedia] | None = None,
) -> None:
    """History-mutating body of ``_process_user_message`` (caller holds chat lock)."""
    chat_id = message.chat.id
    user_id = message.from_user.id if message.from_user else chat_id
    keep: Token[bool] | None = None
    bind_request_context(user_id=user_id, chat_id=chat_id)
    bind_request_user(user_id)
    # Intentionally omit MAX user/chat IDs from Sentry (send_default_pii=False).
    media_token = set_user_media(user_media or [])
    from app.media.media_tools import remember_recent_media

    remember_recent_media(chat_id, user_id, user_media or [])
    upload_ctx_token = set_upload_request_context(
        UploadRequestContext(chat_id=chat_id, user_id=user_id)
    )
    try:
        try:
            profile = await _active_profile(chat_id, assistant_storage)
            topic_id = await _active_topic(chat_id, profile.id, topic_storage)
            bind_request_context(
                user_id=user_id,
                chat_id=chat_id,
                assistant_id=profile.id,
                topic_id=topic_id,
            )
            history_copy = await _prepare_messages(
                chat_id,
                profile.id,
                user_text,
                topic_id,
                topic_storage,
                profile,
                assistant=assistant,
            )
        except AssistantStorageError:
            await _reply_profile_error(message)
            return
        except TopicStorageError:
            await _reply_history_error(message)
            return
        except AssistAIError as exc:
            if exc.error_code != "INPUT_TOO_LARGE":
                raise
            await message.answer(exc.message)
            await _rollback_user(chat_id, profile.id, topic_storage, topic_id, message)
            return
        history_limit = M._history_limit(profile)
        text_model = M._text_model_of(profile, assistant, chat_id=chat_id)
        logger.info(
            "processing_message",
            kind=input_kind,
            model=text_model,
            message_count=len(history_copy),
        )
        keep = _KEEP_OUTGOING.set(True)
        if status is None:
            status = await message.answer("Готовлю ответ…")
        parts: list[str] = []
        notices: list[str] = []
        tool_names: list[str] = []
        shown = ""
        last_edit = 0.0
        scope = ImageModelScope(
            profile.image_model,
            profile.image_size,
            background=M._image_background_of(profile, assistant),
            as_file=profile.image_as_file,
        )
        video_scope = VideoSettingsScope(video_settings_from(profile))
        media_scope = MediaTurnScope()
        turn_start = len(history_copy)
        try:
            with scope, video_scope, media_scope:
                async with _typing_while(message.bot, chat_id):
                    async for delta in assistant.stream_chat(
                        messages=history_copy, model=text_model
                    ):
                        if delta.kind == "tool":
                            shown = await _edit_stream(
                                status,
                                _note_tool_progress(tool_names, delta.text),
                                shown,
                            )
                            last_edit = asyncio.get_running_loop().time()
                            continue
                        if delta.kind == "notice":
                            if delta.text:
                                notices.append(delta.text)
                                shown = await _edit_stream(
                                    status,
                                    "".join(parts) + "".join(notices),
                                    shown,
                                )
                                last_edit = asyncio.get_running_loop().time()
                            continue
                        if delta.kind != "content" or not delta.text:
                            continue
                        parts.append(delta.text)
                        now = asyncio.get_running_loop().time()
                        if now - last_edit < stream_edit_interval():
                            continue
                        shown = await _edit_stream(
                            status, "".join(parts) + "".join(notices), shown
                        )
                        last_edit = now
            answer = "".join(parts).strip()
            display = answer + "".join(notices)
            images = scope.images
            outbound = media_scope.bucket.items
            if not answer and not images and not outbound:
                await _rollback_user(
                    chat_id, profile.id, topic_storage, topic_id, message
                )
                await _edit_stream(status, "Пустой ответ.", shown)
                keep = _release_outgoing(keep)
                await _append_chrome(state, [status.message_id])
                return
            if answer:
                visible = await _edit_stream(status, display, shown)
                head = clip_max_text(display, MAX_TEXT_SAFE)
                if visible == head:
                    await _send_overflow(message, display)
                else:
                    await _send_text(message, display)
            else:
                await _delete_bot_message(status)
            keep = _release_outgoing(keep)
            try:
                await _remember_model_turn(
                    chat_id,
                    profile.id,
                    topic_id,
                    topic_storage,
                    history_copy[turn_start:],
                    answer=answer,
                    images=images,
                    history_limit=history_limit,
                )
            except TopicStorageError:
                fallback = answer.strip()
                if not fallback and images:
                    fallback = _image_completion_text(
                        history_copy[turn_start:], len(images)
                    )
                if fallback:
                    try:
                        await topic_storage.append_message(
                            chat_id,
                            profile.id,
                            topic_id,
                            {"role": "assistant", "content": fallback},
                            history_limit,
                        )
                    except TopicStorageError:
                        await _reply_history_error(message)
                else:
                    await _reply_history_error(message)
            await _send_extracted_images(message, images, profile)
            await _send_outbound_media(message, outbound, profile)
            logger.info(
                "message_answered",
                chars=len(answer),
                images=len(images),
                outbound=len(outbound),
            )
            from app.memory.extract_jobs import schedule_turn_extract

            # [turn_start:] — только tool-раунд этого хода. Реплика пользователя
            # уже лежит в history_copy; без неё экстрактор видит один ответ.
            schedule_turn_extract(
                assistant,
                user_id,
                history_copy,
                answer,
            )
            if answer and M._should_send_voice_reply(profile, input_kind):
                await _send_voice_reply(message, assistant, profile, answer)
        except (AssistAIError, httpx.TimeoutException) as exc:
            await _send_extracted_images(message, scope.images, profile)
            await _send_outbound_media(message, media_scope.bucket.items, profile)
            _log_handler_error(exc)
            sentry_sdk.capture_exception(exc)
            kept = await _keep_partial_stream(
                message,
                status,
                parts,
                chat_id=chat_id,
                assistant_id=profile.id,
                topic_id=topic_id,
                topic_storage=topic_storage,
                new_messages=history_copy[turn_start:],
                images=scope.images,
                history_limit=history_limit,
            )
            if not kept:
                keep = _release_outgoing(keep)
                await _rollback_user(
                    chat_id, profile.id, topic_storage, topic_id, message
                )
                await _report_stream_error(
                    message, status, parts, _public_error(exc), state
                )
            keep = _release_outgoing(keep)
        except Exception as exc:
            await _send_extracted_images(message, scope.images, profile)
            await _send_outbound_media(message, media_scope.bucket.items, profile)
            _log_handler_error(exc)
            sentry_sdk.capture_exception(exc)
            kept = await _keep_partial_stream(
                message,
                status,
                parts,
                chat_id=chat_id,
                assistant_id=profile.id,
                topic_id=topic_id,
                topic_storage=topic_storage,
                new_messages=history_copy[turn_start:],
                images=scope.images,
                history_limit=history_limit,
            )
            if not kept:
                keep = _release_outgoing(keep)
                await _rollback_user(
                    chat_id, profile.id, topic_storage, topic_id, message
                )
                await _report_stream_error(message, status, parts, MSG_INTERNAL, state)
            keep = _release_outgoing(keep)
    finally:
        reset_user_media(media_token)
        reset_upload_request_context(upload_ctx_token)
        clear_request_context()
        _release_outgoing(keep)


async def _show_interrupted_answer(
    message: Message, status: Message, answer: str
) -> None:
    """Оставляет частичный ответ в том же сообщении и дописывает хвост, если он не влез."""
    visible = await _edit_stream(status, answer, "")
    head = clip_max_text(answer, MAX_TEXT_SAFE)
    if visible == head:
        await _send_overflow(message, answer)
        return
    await _send_text(message, answer)


async def _keep_partial_stream(
    message: Message,
    status: Message,
    parts: list[str],
    *,
    chat_id: int,
    assistant_id: str,
    topic_id: str,
    topic_storage: TopicHistoryStorage,
    new_messages: list[dict[str, Any]],
    images: list[dict[str, Any]],
    history_limit: int | None = None,
) -> bool:
    """Пишет усечённый ответ в чат и в тему. False — текста не было, нужен откат."""
    display = _interrupted_answer(parts)
    if not display:
        return False
    clean = "".join(parts).strip()
    await _show_interrupted_answer(message, status, display)
    try:
        await _remember_model_turn(
            chat_id,
            assistant_id,
            topic_id,
            topic_storage,
            new_messages,
            answer=clean,
            images=images,
            interrupted=True,
            history_limit=history_limit,
        )
    except TopicStorageError:
        try:
            await topic_storage.append_message(
                chat_id,
                assistant_id,
                topic_id,
                {
                    "role": "assistant",
                    "content": clean,
                    "interrupted": True,
                },
                topic_storage.max_length if history_limit is None else history_limit,
            )
        except TopicStorageError:
            await _reply_history_error(message)
    return True


async def _rollback_user(
    chat_id: int,
    assistant_id: str,
    storage: TopicHistoryStorage,
    topic_id: str,
    message: Message,
) -> None:
    try:
        await storage.rollback_last_user(chat_id, assistant_id, topic_id)
    except TopicStorageError:
        await _reply_history_error(message)


async def _report_stream_error(
    message: Message,
    status: Message,
    parts: list[str],
    text: str,
    state: FSMContext,
) -> None:
    """Сообщение об ошибке, когда текста ответа ещё нет.

    Если куски уже пришли, их не стираем: в том же пузыре остаётся текст
    и пометка обрыва. Историю в этом случае пишет ``_keep_partial_stream``.
    """
    answer = _interrupted_answer(parts)
    if answer:
        await _show_interrupted_answer(message, status, answer)
        return
    edited = await _edit_stream(status, text, "")
    if edited:
        await _append_chrome(state, [status.message_id])
        return
    await _delete_bot_message(status)
    await message.answer(text)
