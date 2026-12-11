"""Ход с изображением (vision)."""

from __future__ import annotations

from app.bot import models as M
from app.bot.chat_turn import (
    _chat_turn,
    _keep_partial_stream,
    _report_stream_error,
    _rollback_user,
)
from app.bot.constants import (
    _KEEP_OUTGOING,
    MSG_UNAVAILABLE,
    Any,
    AssistAIClient,
    AssistAIError,
    AssistantStorage,
    AssistantStorageError,
    FSMContext,
    ImageModelScope,
    MediaTurnScope,
    Message,
    Token,
    TopicHistoryStorage,
    TopicStorageError,
    UserMedia,
    asyncio,
    httpx,
    logger,
    reset_user_media,
    set_user_media,
    stream_edit_interval,
)
from app.bot.history_prep import (
    _active_profile,
    _active_topic,
    _image_completion_text,
    _prepare_messages_with_image,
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


async def _process_vision_message(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    *,
    multimodal_content: list[dict[str, Any]],
    history_placeholder: str,
    status_text: str = "Анализирую изображение…",
    user_media: list[UserMedia] | None = None,
) -> None:
    """Стримит ответ модели по multimodal-запросу; в тему пишет только текст."""
    chat_id = message.chat.id
    async with _chat_turn(chat_id):
        await _process_vision_message_locked(
            message,
            assistant,
            topic_storage,
            assistant_storage,
            state,
            multimodal_content=multimodal_content,
            history_placeholder=history_placeholder,
            status_text=status_text,
            user_media=user_media,
        )


async def _process_vision_message_locked(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    *,
    multimodal_content: list[dict[str, Any]],
    history_placeholder: str,
    status_text: str = "Анализирую изображение…",
    user_media: list[UserMedia] | None = None,
) -> None:
    """History-mutating body of ``_process_vision_message`` (caller holds chat lock)."""
    chat_id = message.chat.id
    user_id = message.from_user.id if message.from_user else chat_id
    keep: Token[bool] | None = None
    media_token: Token[list[UserMedia] | None] | None = None
    bind_request_user(user_id)
    try:
        media_token = set_user_media(user_media or [])
        try:
            profile = await _active_profile(chat_id, assistant_storage)
            topic_id = await _active_topic(chat_id, profile.id, topic_storage)
            history_copy = await _prepare_messages_with_image(
                chat_id,
                profile.id,
                multimodal_content,
                history_placeholder,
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
        vision_model = M._vision_model_of(profile, assistant, chat_id=chat_id)
        logger.info(
            "Vision, chat_id=%s topic_id=%s, модель=%s, сообщений в запросе=%s",
            chat_id,
            topic_id,
            vision_model,
            len(history_copy),
        )
        keep = _KEEP_OUTGOING.set(True)
        status = await message.answer(status_text)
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
                        messages=history_copy, model=vision_model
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
                "Vision-ответ, chat_id=%s topic_id=%s, символов=%s, картинок=%s",
                chat_id,
                topic_id,
                len(answer),
                len(images),
            )
            if answer and M._should_send_voice_reply(profile, "text"):
                await _send_voice_reply(message, assistant, profile, answer)
        except (AssistAIError, httpx.TimeoutException) as exc:
            await _send_extracted_images(message, scope.images, profile)
            await _send_outbound_media(message, media_scope.bucket.items, profile)
            _log_handler_error(exc)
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
                    message, status, parts, MSG_UNAVAILABLE, state
                )
            keep = _release_outgoing(keep)
    finally:
        if media_token is not None:
            reset_user_media(media_token)
        _release_outgoing(keep)
