"""Aiogram handlers."""

from __future__ import annotations

import asyncio

from app.bot import runtime as R
from app.bot.album import assemble_album
from app.bot.constants import (
    _CHROME,
    MAX_IMAGE_SIZE_MB,
    AssistAIClient,
    AssistantStorage,
    CallbackQuery,
    FSMContext,
    Message,
    TopicHistoryStorage,
    UploadSessionStore,
    UserMedia,
    VisionError,
    VkBadRequest,
    build_image_content,
    build_multimodal_content,
    ensure_within_size_limit,
    extract_image_from_message,
    io,
    logger,
    process_pdf,
    rate_limiter,
)
from app.bot.handlers.photo import (
    PhotoTurn,
    deliver_album,
    incoming_photos_from_message,
)
from app.bot.upload_flow import download_attachment
from app.infra.settings import get_settings
from app.storage.pending_media import PendingMediaStorage
from app.vk.types import File, is_message_id


async def on_upload_cancel(
    query: CallbackQuery,
    assistant: AssistAIClient,
    state: FSMContext,
) -> None:
    """Отмена облачной загрузки: удаляет сообщения со ссылкой и сессию."""
    await query.answer()
    data = query.data or ""
    upload_id = data.removeprefix("upload:cancel:")
    if not upload_id or query.message is None:
        return
    chat_id = query.message.chat.id
    store = getattr(assistant, "upload_session_store", None)
    bot = query.bot
    if not isinstance(store, UploadSessionStore) or bot is None:
        return
    user_id = query.from_user.id if query.from_user else chat_id
    session = await store.get(upload_id)
    if session is None or session.chat_id != chat_id or session.user_id != user_id:
        if isinstance(query.message, Message):
            try:
                await query.message.edit_reply_markup(reply_markup=None)
            except VkBadRequest as exc:
                logger.debug(
                    "upload_cancel_markup_gone",
                    chat_id=chat_id,
                    error=str(exc),
                )
        await bot.send_message(chat_id, "Ссылка уже недействительна или устарела.")
        return
    if session.status not in {"pending"}:
        await bot.send_message(
            chat_id, "Загрузка уже началась или завершена — отменить нельзя."
        )
        return

    await R._delete_chat_messages(bot, chat_id, session.prompt_message_ids)
    await store.delete(upload_id)
    # Убрать id из chrome FSM, если ещё там.
    stored = await state.get_data()
    chrome = stored.get(_CHROME)
    if isinstance(chrome, list) and session.prompt_message_ids:
        leftover = [
            item
            for item in chrome
            if is_message_id(item) and item not in set(session.prompt_message_ids)
        ]
        await state.update_data({_CHROME: leftover})
    await bot.send_message(chat_id, "Загрузка отменена.")


async def handle_audio(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Аудиофайл → персона (не авто-STT; расшифровка через tool)."""
    audio = message.audio
    if audio is None:
        return
    if await R._reject_if_busy(message, state):
        return
    user_id = message.from_user.id if message.from_user else message.chat.id
    if not await rate_limiter.check_text_limit(user_id):
        retry_after = await rate_limiter.get_retry_after(user_id, "text")
        await message.answer(
            f"⏳ Слишком много запросов. Подождите {int(retry_after) or 60} секунд."
        )
        return
    if audio.file_size and audio.file_size > _pull_limit_bytes():
        await R._offer_cloud_upload_for_oversized(
            message, assistant, state, media_kind="audio"
        )
        return
    bot = message.bot
    if bot is None:
        await message.answer("Не удалось загрузить файл")
        return
    try:
        buffer = io.BytesIO()
        await bot.download(audio, destination=buffer, max_bytes=_pull_limit_bytes())
        data = buffer.getvalue()
    except Exception as exc:
        if getattr(exc, "code", "") == "attachment.too_large":
            await R._offer_cloud_upload_for_oversized(
                message, assistant, state, media_kind="audio"
            )
            return
        logger.exception("audio_download_failed")
        await message.answer("Не удалось скачать аудио.")
        return
    if not data:
        await message.answer("Пустой аудиофайл.")
        return
    filename = audio.file_name or "audio.mp3"
    mime = audio.mime_type or "audio/mpeg"
    await R._process_attached_media(
        message,
        assistant,
        topic_storage,
        assistant_storage,
        state,
        data=data,
        filename=filename,
        mime_type=mime,
        kind="audio",
    )


async def handle_video_file(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
) -> None:
    """Видео / video_note → персона; STT через tool после извлечения аудио."""
    video = message.video or message.video_note
    if video is None:
        return
    if await R._reject_if_busy(message, state):
        return
    user_id = message.from_user.id if message.from_user else message.chat.id
    if not await rate_limiter.check_text_limit(user_id):
        retry_after = await rate_limiter.get_retry_after(user_id, "text")
        await message.answer(
            f"⏳ Слишком много запросов. Подождите {int(retry_after) or 60} секунд."
        )
        return
    size = getattr(video, "file_size", None)
    if size and size > _pull_limit_bytes():
        await R._offer_cloud_upload_for_oversized(
            message, assistant, state, media_kind="video"
        )
        return
    bot = message.bot
    if bot is None:
        await message.answer("Не удалось загрузить файл")
        return
    try:
        buffer = io.BytesIO()
        await bot.download(video, destination=buffer, max_bytes=_pull_limit_bytes())
        data = buffer.getvalue()
    except Exception as exc:
        if getattr(exc, "code", "") == "attachment.too_large":
            await R._offer_cloud_upload_for_oversized(
                message, assistant, state, media_kind="video"
            )
            return
        logger.exception("video_download_failed")
        await message.answer("Не удалось скачать видео.")
        return
    if not data:
        await message.answer("Пустой видеофайл.")
        return
    filename = getattr(video, "file_name", None) or "video.mp4"
    mime = getattr(video, "mime_type", None) or "video/mp4"
    await R._process_attached_media(
        message,
        assistant,
        topic_storage,
        assistant_storage,
        state,
        data=data,
        filename=filename,
        mime_type=mime,
        kind="video",
    )


def _pull_limit_bytes() -> int:
    """Сколько байт бот забирает сам, дальше — одноразовая ссылка."""
    from app.infra.settings import get_settings

    return get_settings().upload_max_mb * 1024 * 1024


def chat_document_limit(mime: str) -> int:
    """Потолок документа в чате.

    Картинка остаётся на лимите vision. PDF, DOCX и текст — на лимите
    файла памяти: 20 МБ здесь было потолком скачивания картинки, не лимитом MAX.
    """
    if (mime or "").strip().casefold().startswith("image/"):
        return MAX_IMAGE_SIZE_MB * 1024 * 1024
    return get_settings().memory_file_max_mb * 1024 * 1024


async def handle_photo(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    pending_media: PendingMediaStorage,
    s3_storage: object | None = None,
    memory_files: object | None = None,
) -> None:
    """Одно сообщение VK может нести несколько картинок — это один альбом.

    Text rate limit is consumed once in ``route_album``, not per photo.
    """
    photos = incoming_photos_from_message(message)
    if not photos:
        return
    from app.bot.states import MemoryFileSG

    if state is not None and await state.get_state() == MemoryFileSG.upload.state:
        from app.bot.handlers.memory_files import accept_memory_photos

        await accept_memory_photos(
            message,
            state,
            assistant,
            s3_storage,
            memory_files,  # type: ignore[arg-type]
        )
        return
    if await R._reject_if_busy(message, state):
        return
    if any(item.size > MAX_IMAGE_SIZE_MB * 1024 * 1024 for item in photos):
        await message.answer(
            f"Файл слишком большой. Максимум — {MAX_IMAGE_SIZE_MB} МБ."
        )
        return
    user_id = message.from_user.id if message.from_user else message.chat.id
    logger.info(
        "photo_received",
        chat_id=message.chat.id,
        user_id=user_id,
        message_id=message.message_id,
        count=len(photos),
    )
    turn = PhotoTurn(
        message=message,
        assistant=assistant,
        topic_storage=topic_storage,
        assistant_storage=assistant_storage,
        state=state,
        pending=pending_media,
    )
    built = assemble_album(photos, caption_override=(message.caption or "").strip())
    await deliver_album(built, turn)


def _incoming_documents(message: Message) -> list[File]:
    """Все файлы сообщения. Один документ остаётся в ``message.document``."""
    raw = getattr(message, "documents", None)
    if isinstance(raw, list) and raw:
        return [item for item in raw if isinstance(item, File)]
    if message.document is not None:
        return [message.document]
    return []


async def handle_document(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    s3_storage: object | None = None,
    memory_files: object | None = None,
) -> None:
    """Документ: картинка/PDF через Vision; аудио/видео — в media pipeline персоны.

    Несколько файлов в одном сообщении идут по очереди. Занятый мастер
    отвечает один раз.
    """
    docs = _incoming_documents(message)
    if len(docs) <= 1:
        await _handle_one_document(
            message,
            assistant,
            topic_storage,
            assistant_storage,
            state,
            s3_storage,
            memory_files,
        )
        return
    from app.bot.states import MemoryFileSG

    in_memory_upload = (
        state is not None and await state.get_state() == MemoryFileSG.upload.state
    )
    if not in_memory_upload and await R._reject_if_busy(message, state):
        return
    saved_document = message.document
    saved_documents = list(message.documents)
    try:
        for doc in docs:
            message.document = doc
            message.documents = [doc]
            await _handle_one_document(
                message,
                assistant,
                topic_storage,
                assistant_storage,
                state,
                s3_storage,
                memory_files,
            )
    finally:
        message.document = saved_document
        message.documents = saved_documents


async def _handle_one_document(
    message: Message,
    assistant: AssistAIClient,
    topic_storage: TopicHistoryStorage,
    assistant_storage: AssistantStorage,
    state: FSMContext,
    s3_storage: object | None = None,
    memory_files: object | None = None,
) -> None:
    """Один файл из сообщения."""
    from app.bot.states import MemoryFileSG

    if state is not None and await state.get_state() == MemoryFileSG.upload.state:
        from app.bot.handlers.memory_files import accept_memory_upload

        await accept_memory_upload(
            message,
            state,
            assistant,
            s3_storage,
            memory_files,  # type: ignore[arg-type]
        )
        return
    if await R._reject_if_busy(message, state):
        return
    user_id = message.from_user.id if message.from_user else message.chat.id
    if not await rate_limiter.check_text_limit(user_id):
        retry_after = await rate_limiter.get_retry_after(user_id, "text")
        await message.answer(
            f"⏳ Слишком много запросов. Подождите {int(retry_after) or 60} секунд."
        )
        logger.warning("rate_limit_exceeded", user_id=user_id, operation="text")
        return

    document = message.document
    bot = message.bot
    if bot is None:
        await message.answer("Не удалось загрузить файл")
        return

    # Видео/аудио, отправленные «как файл», приходят document, а не video/audio.
    if document is not None:
        mime = (document.mime_type or "").strip()
        file_name = document.file_name or "document"
        media_kind = R._document_media_kind(mime, file_name)
        if media_kind is not None:
            if (
                document.file_size is not None
                and document.file_size > _pull_limit_bytes()
            ):
                await R._offer_cloud_upload_for_oversized(
                    message,
                    assistant,
                    state,
                    media_kind="audio" if media_kind == "audio" else "video",
                )
                return
            try:
                data = await download_attachment(
                    bot, document, max_bytes=_pull_limit_bytes()
                )
            except VisionError as exc:
                if "слишком большой" in exc.message.casefold():
                    await R._offer_cloud_upload_for_oversized(
                        message,
                        assistant,
                        state,
                        media_kind="audio" if media_kind == "audio" else "video",
                    )
                    return
                await message.answer(exc.message)
                return
            if not data:
                await message.answer("Пустой файл.")
                return
            logger.info(
                "document_media",
                kind=media_kind,
                name=file_name,
                mime=mime or "unknown",
                size=len(data),
                declared=document.file_size,
            )
            await R._process_attached_media(
                message,
                assistant,
                topic_storage,
                assistant_storage,
                state,
                data=data,
                filename=file_name,
                mime_type=mime
                or ("video/mp4" if media_kind == "video" else "audio/mpeg"),
                kind=media_kind,
            )
            return

    if document is not None and get_settings().memory_enabled:
        from app.memory.parse import is_docx_document

        docx_name = document.file_name or "document.docx"
        docx_mime = (document.mime_type or "").strip()
        if is_docx_document(docx_mime, docx_name):
            from app.bot.screens.memory import save_offer_markup
            from app.memory.save_offer import offer_file_message

            cap = chat_document_limit(docx_mime)
            if document.file_size is not None and document.file_size > cap:
                await message.answer(
                    f"Файл больше {get_settings().memory_file_max_mb} МБ."
                )
                return
            try:
                docx_data = await download_attachment(
                    bot, document.file_id, max_bytes=cap
                )
            except VisionError as exc:
                await message.answer(exc.message)
                return
            saved = await offer_file_message(
                message.answer,
                user_id=user_id,
                chat_id=message.chat.id,
                filename=docx_name,
                mime=docx_mime
                or "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                kind="docx",
                data=docx_data,
                markup_for=save_offer_markup,
            )
            if not saved:
                await message.answer("Сохранить этот файл в память не получилось.")
            return

    extracted = extract_image_from_message(message)
    if isinstance(extracted, str):
        await message.answer(extracted)
        return
    file_id, mime, file_name = extracted
    doc_cap = chat_document_limit(mime)
    if (
        document is not None
        and document.file_size is not None
        and document.file_size > doc_cap
    ):
        limit_mb = max(1, doc_cap // (1024 * 1024))
        await message.answer(f"Файл слишком большой. Максимум — {limit_mb} МБ.")
        return
    if document is not None and get_settings().memory_enabled:
        from app.bot.screens.memory import save_offer_markup
        from app.memory.parse import is_text_document
        from app.memory.save_offer import offer_file_message

        text_name = document.file_name or "notes.txt"
        text_mime = (document.mime_type or "").strip()
        if is_text_document(text_mime, text_name):
            text_cap = chat_document_limit(text_mime)
            if document.file_size is not None and document.file_size > text_cap:
                await message.answer(
                    f"Файл больше {get_settings().memory_file_max_mb} МБ."
                )
                return
            try:
                text_data = await download_attachment(
                    bot, document.file_id, max_bytes=text_cap
                )
            except VisionError as exc:
                await message.answer(exc.message)
                return
            saved = await offer_file_message(
                message.answer,
                user_id=user_id,
                chat_id=message.chat.id,
                filename=text_name,
                mime=text_mime or "text/plain",
                kind="text",
                data=text_data,
                markup_for=save_offer_markup,
            )
            if not saved:
                await message.answer("Сохранить этот файл в память не получилось.")
            return

    user_media: list[UserMedia] | None = None
    pdf_bytes: bytes | None = None
    try:
        data = await download_attachment(bot, file_id, max_bytes=doc_cap)
        if mime.startswith("image/"):
            ensure_within_size_limit(data, label="Файл")
        caption = message.caption or ""
        if mime == "application/pdf":
            from app.bot.photo_routing import _photo_intent

            if _photo_intent(caption) == "edit":
                await message.answer(
                    "Правка поддерживается только для изображений. "
                    "PDF можно разобрать, но не изменить как фото."
                )
                return
            pages = await asyncio.to_thread(process_pdf, data)
            pdf_bytes = data
            logger.info(
                "PDF, chat_id=%s name=%s size=%s pages=%s",
                message.chat.id,
                file_name,
                len(data),
                len(pages),
            )
            image_parts = [build_image_content(page, "image/png") for page in pages]
            multimodal = build_multimodal_content(caption, image_parts)
            placeholder = f"[Документ: {file_name}, {len(pages)} стр.]"
            status_text = "Анализирую документ…"
        else:
            logger.info(
                "Документ-картинка, chat_id=%s name=%s mime=%s size=%s",
                message.chat.id,
                file_name,
                mime,
                len(data),
            )
            image_parts = [build_image_content(data, mime)]
            multimodal = build_multimodal_content(caption, image_parts)
            placeholder = (
                f"[Изображение: {caption.strip() or file_name or 'без подписи'}]"
            )
            status_text = "Анализирую изображение…"
            user_media = [
                UserMedia(
                    kind="image",
                    filename=file_name or "image.bin",
                    mime_type=mime,
                    data=data,
                )
            ]
    except VisionError as exc:
        await message.answer(exc.message)
        return
    await R._process_vision_message(
        message,
        assistant,
        topic_storage,
        assistant_storage,
        state,
        multimodal_content=multimodal,
        history_placeholder=placeholder,
        status_text=status_text,
        user_media=user_media,
    )
    if pdf_bytes is not None:
        from app.bot.screens.memory import save_offer_markup
        from app.memory.save_offer import offer_pdf_memory

        await offer_pdf_memory(
            message.answer,
            user_id=user_id,
            chat_id=message.chat.id,
            filename=file_name or "document.pdf",
            data=pdf_bytes,
            markup_for=save_offer_markup,
        )
