"""Голос, облачная загрузка, S3/STT, вложенные аудио/видео."""

from __future__ import annotations

from pathlib import Path

from app.bot import models as M
from app.bot.chat_turn import _chat_turn, _process_user_message
from app.bot.constants import (
    MAX_VOICE_SIZE_MB,
    MSG_UPLOAD_PROCESS_FAILED,
    AssistAIClient,
    AssistAIError,
    AssistantStorage,
    Bot,
    BufferedInputFile,
    FSMContext,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Literal,
    MediaProcessingError,
    Message,
    S3Storage,
    S3StorageError,
    TopicHistoryStorage,
    UploadMediaKind,
    UploadSession,
    UploadSessionStore,
    UserMedia,
    VkBadRequest,
    asyncio,
    io,
    is_upload_feature_ready,
    job_queue,
    logger,
    public_upload_url,
    sentry_sdk,
)
from app.bot.history_prep import _active_profile, _active_topic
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
from app.bot.text_delivery import _edit_upload_status, _flood_send, _typing_while
from app.bot.transcript_delivery import (
    _TRANSCRIPT_CHAT_CHUNKS,
    _drop_transcript_object,
    _park_transcript_copy,
    _send_paid_transcript_text,
    _transcript_history_body,
)
from app.bot.ui_chrome import _append_chrome
from app.bot.vk_text import (
    MAX_TEXT_SAFE,
    split_max_text,
)
from app.infra.request_user import bind_request_user
from app.infra.settings import get_settings
from app.llm.vision import MAX_IMAGE_SIZE_MB, VisionError
from app.media.media_utils import prepare_audio_file_for_stt
from app.vk.errors import VkRetryAfter
from app.vk.types import File, MessageId


async def download_attachment(
    bot: object,
    source: str | bytes | File,
    *,
    max_bytes: int | None = None,
) -> bytes:
    """Скачивает вложение. В LLM уходят только байты.

    ``bytes`` возвращаются как есть. Строка — URL. ``File`` несёт peer_id,
    cmid и doc_ref, чтобы забрать файл, если VK отдал страницу просмотра.
    """
    if isinstance(source, bytes):
        return source
    limit = MAX_IMAGE_SIZE_MB * 1024 * 1024 if max_bytes is None else max_bytes
    buffer = io.BytesIO()
    download = getattr(bot, "download", None)
    if download is None:
        raise VisionError("Не удалось загрузить файл")
    try:
        await download(source, destination=buffer, max_bytes=limit)
    except Exception as exc:
        code = getattr(exc, "code", "")
        if code == "attachment.too_large":
            limit_mb = max(1, (limit + 1024 * 1024 - 1) // (1024 * 1024))
            raise VisionError(
                f"Файл слишком большой. Максимум — {limit_mb} МБ."
            ) from exc
        if code in {"attachment.html", "attachment.broken", "attachment.truncated"}:
            raise VisionError(
                getattr(exc, "message", "") or "Не удалось загрузить файл"
            ) from exc
        logger.exception("Не удалось скачать файл")
        raise VisionError("Не удалось загрузить файл") from exc
    data = buffer.getvalue()
    if not data:
        raise VisionError("Файл пустой.")
    return data


async def _download_voice(message: Message) -> tuple[bytes, str]:
    """Скачивает голосовое сообщение в память.

    Returns:
        ``(audio_bytes, filename)``.

    Raises:
        ValueError: нет voice или пустые байты.
        AssistAIError: сбой скачивания.
    """
    voice = message.voice
    if voice is None:
        raise ValueError("В сообщении нет голосового вложения.")
    bot = message.bot
    if bot is None:
        raise AssistAIError("Бот недоступен для скачивания голосового.")
    buffer = io.BytesIO()
    limit = MAX_VOICE_SIZE_MB * 1024 * 1024
    try:
        await bot.download(voice, destination=buffer, max_bytes=limit)
    except Exception as exc:
        if getattr(exc, "code", "") == "attachment.too_large":
            raise AssistAIError(
                f"Голосовое слишком большое. Максимум — {MAX_VOICE_SIZE_MB} МБ."
            ) from exc
        logger.exception("Не удалось скачать голосовое")
        raise AssistAIError("Не удалось скачать голосовое сообщение.") from exc
    audio_bytes = buffer.getvalue()
    if not audio_bytes:
        raise ValueError("Голосовое сообщение пустое.")
    return audio_bytes, "voice.ogg"


async def _delete_chat_messages(
    bot: Bot, chat_id: int, message_ids: list[MessageId] | None
) -> None:
    """Best-effort удаление служебных сообщений (ссылка на загрузку и т.п.)."""
    if not message_ids:
        return
    for message_id in message_ids:
        try:
            await bot.delete_message(chat_id=chat_id, message_id=message_id)
        except VkBadRequest:
            continue
        except Exception:
            logger.debug(
                "upload_prompt_delete_failed", chat_id=chat_id, message_id=message_id
            )


async def _offer_cloud_upload_for_oversized(
    message: Message,
    assistant: AssistAIClient,
    state: FSMContext,
    *,
    media_kind: UploadMediaKind,
) -> None:
    """Файл больше лимита прямой обработки — ссылка и кнопка «Отмена»."""
    limit_mb = get_settings().upload_max_mb
    notice = await message.answer(
        f"Файл больше {limit_mb} МБ, напрямую я его не забираю.\n"
        "Загрузите его по одноразовой ссылке — после этого расшифрую."
    )
    chrome_ids = [notice.message_id]

    if not is_upload_feature_ready():
        tip = await message.answer(
            "Облачная загрузка сейчас не настроена.\n"
            f"Сожмите файл до {limit_mb} МБ или напишите администратору."
        )
        chrome_ids.append(tip.message_id)
        await _append_chrome(state, chrome_ids)
        return

    store = getattr(assistant, "upload_session_store", None)
    if not isinstance(store, UploadSessionStore):
        tip = await message.answer(
            "Сервис загрузки временно недоступен. Попробуйте позже."
        )
        chrome_ids.append(tip.message_id)
        await _append_chrome(state, chrome_ids)
        return

    user_id = message.from_user.id if message.from_user else message.chat.id
    session = await store.create(
        chat_id=message.chat.id,
        user_id=user_id,
        purpose="transcribe",
        media_kind=media_kind,
    )
    url = public_upload_url(session.upload_id, session.token)
    if not url:
        tip = await message.answer(
            "Не удалось сформировать ссылку. Напишите администратору."
        )
        chrome_ids.append(tip.message_id)
        await store.delete(session.upload_id)
        await _append_chrome(state, chrome_ids)
        return

    link_msg = await message.answer(
        "Загрузите файл по ссылке (действует около часа):\n"
        f"{url}\n\n"
        "Откройте ссылку → выберите файл → дождитесь «Готово». "
        "Расшифровка придёт в этот чат.",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Отмена",
                        callback_data=f"upload:cancel:{session.upload_id}",
                    )
                ]
            ]
        ),
        disable_web_page_preview=True,
    )
    chrome_ids.append(link_msg.message_id)
    session.prompt_message_ids = list(chrome_ids)
    await store.update(session)
    await _append_chrome(state, chrome_ids)


def _infer_upload_media_kind(*, mime_type: str, filename: str, preferred: str) -> str:
    if preferred in {"audio", "video"}:
        return preferred
    mime = (mime_type or "").lower()
    name = (filename or "").lower()
    if mime.startswith("video/") or name.endswith((".mp4", ".mov", ".mkv")):
        return "video"
    if name.endswith(".webm") and not mime.startswith("audio/"):
        return "video"
    return "audio"


_upload_process_sem: asyncio.Semaphore | None = None


def _upload_process_semaphore() -> asyncio.Semaphore:
    """Limit concurrent large-upload STT jobs to bound RAM pressure."""
    global _upload_process_sem
    if _upload_process_sem is None:
        from app.infra.settings import get_settings

        _upload_process_sem = asyncio.Semaphore(get_settings().upload_max_concurrent)
    return _upload_process_sem


async def _process_s3_upload_session(
    *,
    bot: Bot,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    store: UploadSessionStore,
    storage: S3Storage,
    session: UploadSession,
) -> None:
    """Скачивает объект из бакета и делает STT → transcript.txt в чат."""
    chat_id = session.chat_id
    user_id = session.user_id
    object_key = session.object_key
    filename = session.filename or "media.bin"
    mime_type = session.mime_type or "application/octet-stream"
    if not object_key:
        await bot.send_message(
            chat_id, "Загрузка без object key — нечего обрабатывать."
        )
        session.status = "failed"
        session.error = "missing_object_key"
        await store.update(session)
        return

    from app.infra.rate_limiter import rate_limiter

    sem = _upload_process_semaphore()
    await sem.acquire()
    status_msg: Message | None = None
    local_path: Path | None = None
    try:
        bind_request_user(user_id)
        if not await rate_limiter.check_media_limit(user_id):
            retry_after = await rate_limiter.get_retry_after(user_id, "media")
            await bot.send_message(
                chat_id,
                f"⏳ Слишком много медиа-запросов. Подождите "
                f"{int(retry_after) or 60} секунд и загрузите файл снова.",
            )
            session.status = "failed"
            session.error = "rate_limited"
            await store.update(session)
            return

        progress = f"Файл «{filename}» получен. "
        status_msg = await bot.send_message(chat_id, f"{progress}Скачиваю…")
        async with _typing_while(bot, chat_id):
            import tempfile

            suffix = Path(filename).suffix or ".bin"
            handle = tempfile.NamedTemporaryFile(
                prefix="assist_upload_", suffix=suffix, delete=False
            )
            handle.close()
            local_path = Path(handle.name)
            max_bytes = storage.config.max_upload_mb * 1024 * 1024
            await storage.download_file(object_key, local_path, max_bytes=max_bytes)
            await _edit_upload_status(status_msg, f"{progress}Готовлю аудио…")
            # Same-origin загрузка уже прогнала ffmpeg и записала verified_mime.
            if session.verified_mime != mime_type:
                from app.media.file_magic import mime_compatible

                if not await mime_compatible(
                    filename=filename, claimed_mime=mime_type, source=local_path
                ):
                    await bot.send_message(
                        chat_id, "Файл отклонён: содержимое не соответствует типу."
                    )
                    session.status = "failed"
                    session.error = "mime_mismatch"
                    await store.update(session)
                    return
            kind = _infer_upload_media_kind(
                mime_type=mime_type,
                filename=filename,
                preferred=session.media_kind,
            )
            chunks = await prepare_audio_file_for_stt(
                local_path,
                filename=filename,
                is_video=kind == "video",
            )
            from app.media.media_utils import (
                close_stt_chunks,
                iter_stt_chunk_bytes,
            )

            try:
                local_path.unlink(missing_ok=True)
                local_path = None
                parts: list[str] = []
                total = len(chunks)
                index = 0
                async for audio_bytes, chunk_name in iter_stt_chunk_bytes(chunks):
                    index += 1
                    stage = (
                        f"Часть {index} из {total}" if total > 1 else "Расшифровываю"
                    )
                    await _edit_upload_status(status_msg, f"{progress}{stage}…")
                    recognized = await job_queue.transcribe_audio(
                        assistant,
                        audio_bytes,
                        filename=chunk_name,
                        language=None,
                        billing_user_id=user_id,
                    )
                    if recognized.text:
                        parts.append(recognized.text)
            finally:
                close_stt_chunks(chunks)
        transcript = "\n\n".join(parts).strip()
        await _delete_chat_messages(bot, chat_id, session.prompt_message_ids)
        session.prompt_message_ids = None
        await store.update(session)

        if not transcript:
            await bot.send_message(chat_id, "Речь не распознана.")
            session.status = "done"
            await store.update(session)
            return

        from app.vk.errors import VkNetworkError

        transcript_bytes = transcript.encode("utf-8")
        history_body = (
            f"Расшифровка «{filename}» отправлена файлом "
            f"transcript.txt ({len(transcript)} символов)."
        )
        try:
            await _flood_send(
                lambda: bot.send_document(
                    chat_id,
                    document=BufferedInputFile(
                        transcript_bytes, filename="transcript.txt"
                    ),
                    caption=f"Расшифровка «{filename}» ({len(transcript)} симв.)",
                )
            )
        except (VkBadRequest, VkNetworkError, VkRetryAfter):
            from app.bot.file_retry import TEXT_KEEP_TEXT, keep_paid_bytes

            # Бакет доставки необязателен. False не должен ронять сессию:
            # распознавание уже оплачено, текст иначе не остаётся нигде.
            if await keep_paid_bytes(
                chat_id,
                user_id,
                transcript_bytes,
                "transcript.txt",
                kind="document",
                mime="text/plain",
            ):
                try:
                    await bot.send_message(chat_id, TEXT_KEEP_TEXT)
                except Exception:
                    logger.warning("upload_transcript_notice_failed", chat_id=chat_id)
            else:
                logger.warning(
                    "upload_transcript_unkept",
                    chat_id=chat_id,
                    chars=len(transcript),
                )
                # Очередь доставки уже отказала. Хвост, который не влезает
                # в пять сообщений, отдаётся ссылкой. Короткий текст в бакет не кладётся.
                download_url: str | None = None
                parked_key: str | None = None
                pieces = split_max_text(transcript, MAX_TEXT_SAFE)
                if len(pieces) > _TRANSCRIPT_CHAT_CHUNKS:
                    parked = await _park_transcript_copy(
                        storage, chat_id, user_id, transcript_bytes
                    )
                    if parked is not None:
                        download_url, parked_key = parked
                shown, link_sent = await _send_paid_transcript_text(
                    bot, chat_id, transcript, download_url=download_url
                )
                if parked_key is not None and not link_sent:
                    await _drop_transcript_object(storage, parked_key, chat_id)
                history_body = _transcript_history_body(
                    filename, transcript, link_sent=link_sent, shown=shown
                )

        if kind != "audio":
            from app.bot.screens.memory import save_offer_markup
            from app.memory.save_offer import offer_file_message

            async def _offer(text: str, reply_markup: object | None = None) -> None:
                await bot.send_message(chat_id, text, reply_markup=reply_markup)

            await offer_file_message(
                _offer,
                user_id=user_id,
                chat_id=chat_id,
                filename="transcript.txt",
                mime="text/plain",
                kind="transcript",
                data=transcript_bytes,
                markup_for=save_offer_markup,
            )

        # Короткая запись в историю активной темы — одним куском, под локом чата.
        # Фрагмент ограничен: следующий запрос забирает историю целиком.
        try:
            async with _chat_turn(chat_id):
                profile = await _active_profile(chat_id, assistant_storage)
                topic_id = await _active_topic(chat_id, profile.id, topic_storage)
                await topic_storage.append_messages(
                    chat_id,
                    profile.id,
                    topic_id,
                    [
                        {
                            "role": "user",
                            "content": f"[Большой файл загружен в облако: {filename}]",
                        },
                        {
                            "role": "assistant",
                            "content": history_body,
                        },
                    ],
                    M._history_limit(profile),
                )
        except Exception:
            logger.exception("upload_history_append_failed", chat_id=chat_id)

        session.status = "done"
        await store.update(session)
        logger.info(
            "s3_upload_transcribed",
            upload_id=session.upload_id,
            chat_id=chat_id,
            chars=len(transcript),
            chunks=len(chunks),
        )
    except (S3StorageError, MediaProcessingError, AssistAIError) as exc:
        detail = getattr(exc, "message", None) or str(exc)
        logger.exception(
            "s3_upload_process_failed",
            upload_id=session.upload_id,
            error=detail[:500],
        )
        await bot.send_message(chat_id, MSG_UPLOAD_PROCESS_FAILED)
        session.status = "failed"
        session.error = detail[:500]
        await store.update(session)
    except Exception as exc:
        logger.exception("s3_upload_process_failed", upload_id=session.upload_id)
        sentry_sdk.capture_exception(exc)
        await bot.send_message(chat_id, MSG_UPLOAD_PROCESS_FAILED)
        session.status = "failed"
        session.error = "internal"
        await store.update(session)
    finally:
        if status_msg is not None:
            try:
                await status_msg.delete()
            except Exception:
                logger.debug("upload_status_delete_failed", chat_id=chat_id)
        if local_path is not None:
            local_path.unlink(missing_ok=True)
        sem.release()
        # Исходное аудио. transcript.txt под transcripts/ сессия не удаляет:
        # его забирает lifecycle бакета, пока жива ссылка на скачивание.
        try:
            await storage.delete_object(object_key)
        except Exception:
            logger.warning("s3_cleanup_failed", key=object_key)


async def _process_attached_media(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    *,
    data: bytes,
    filename: str,
    mime_type: str,
    kind: str,
) -> None:
    """Передаёт аудио/видео персоне: tools сами решают (STT и т.д.)."""
    caption = (message.caption or "").strip()
    if kind == "audio":
        placeholder = f"[Аудиофайл: {filename}]"
        default_ask = (
            "Пользователь прислал аудиофайл. Если нужна расшифровка — "
            "вызови transcribe_media."
        )
        media = [
            UserMedia(kind="audio", filename=filename, mime_type=mime_type, data=data)
        ]
    else:
        placeholder = f"[Видеофайл: {filename}]"
        default_ask = (
            "Пользователь прислал видео. Если нужна расшифровка речи — "
            "вызови transcribe_media (аудио извлекается автоматически)."
        )
        media = [
            UserMedia(kind="video", filename=filename, mime_type=mime_type, data=data)
        ]
    user_text = caption if caption else f"{placeholder}\n{default_ask}"
    status = await message.answer("Обрабатываю файл…")
    await _process_user_message(
        message,
        assistant,
        topic_storage,
        assistant_storage,
        state,
        user_text=user_text,
        input_kind="text",
        status=status,
        user_media=media,
    )


_DocumentMediaKind = Literal["audio", "video"]


def _document_media_kind(mime: str, file_name: str) -> _DocumentMediaKind | None:
    """Определяет аудио/видео, присланные как document (файл без сжатия)."""
    mime_l = mime.strip().casefold()
    name_l = file_name.strip().casefold()
    video_ext = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp")
    audio_ext = (".mp3", ".wav", ".m4a", ".ogg", ".oga", ".flac", ".aac", ".opus")
    if mime_l.startswith("video/") or name_l.endswith(video_ext):
        return "video"
    if mime_l.startswith("audio/") or name_l.endswith(audio_ext):
        return "audio"
    return None
