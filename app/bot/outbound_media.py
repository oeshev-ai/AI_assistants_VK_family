"""Исходящие фото/видео/голос и outbound media."""

from __future__ import annotations

from app.bot import models as M
from app.bot.constants import (
    Any,
    AssistAIClient,
    AssistAIError,
    AssistantProfile,
    BufferedInputFile,
    Message,
    OutboundMedia,
    VkBadRequest,
    asyncio,
    base64,
    binascii,
    httpx,
    is_speechkit_tts_model,
    job_queue,
    json,
    logger,
    resolve_speechkit_role,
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
from app.bot.text_delivery import _flood_send, _log_handler_error
from app.infra.request_user import bind_request_user
from app.vk.errors import VkRetryAfter


def _is_http_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


# s3.polza.ai с VPN часто ReadTimeout; s3-alt отдаёт тот же объект за секунды.
_IMAGE_URL_TIMEOUT = httpx.Timeout(45.0, connect=15.0)


async def _download_image_url(url: str) -> bytes:
    """Скачивает картинку на стороне бота до отправки в Telegram.

    Без follow-redirects и с pin публичных IP — тот же контур, что у видео CDN.
    """
    from app.llm.media_api import download_public_image

    return await download_public_image(url, timeout=_IMAGE_URL_TIMEOUT)


def _extract_generated_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Достаёт картинки из результатов инструмента ``generate_image``.

    Имя функции лежит в ``assistant.tool_calls``, а байты или URL — в
    последующем сообщении ``role: tool`` с тем же ``tool_call_id``.
    Битый JSON пропускается: текстовый ответ модели всё равно уйдёт пользователю.
    """
    names_by_id: dict[str, str] = {}
    for item in messages:
        if item.get("role") != "assistant":
            continue
        tool_calls = item.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            function = call.get("function")
            if not isinstance(call_id, str) or not isinstance(function, dict):
                continue
            name = function.get("name")
            if isinstance(name, str):
                names_by_id[call_id] = name

    images: list[dict[str, Any]] = []
    for item in messages:
        if item.get("role") != "tool":
            continue
        call_id = item.get("tool_call_id")
        if not isinstance(call_id, str) or names_by_id.get(call_id) != "generate_image":
            continue
        content = item.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except ValueError:
            logger.warning("Не удалось разобрать результат generate_image")
            continue
        if not isinstance(payload, dict):
            continue
        raw_images = payload.get("images")
        if not isinstance(raw_images, list):
            continue
        for image in raw_images:
            if not isinstance(image, dict):
                continue
            kind = image.get("type")
            value = image.get("value")
            if kind in {"url", "base64"} and isinstance(value, str) and value:
                images.append({"type": kind, "value": value})
    return images


async def _send_extracted_images(
    message: Message,
    images: list[dict[str, Any]],
    profile: AssistantProfile | None = None,
) -> None:
    """Отправляет картинки из инструмента. Сбой одной не отменяет остальные."""
    for index, image in enumerate(images):
        value = image.get("value")
        if not isinstance(value, str):
            continue
        model = image.get("model")
        as_file = profile is not None and M._image_as_file(
            profile, model if isinstance(model, str) else None
        )
        try:
            await _send_generated_image(message, value, index, as_file=as_file)
        except AssistAIError as exc:
            logger.warning("generated_image_not_delivered", chat_id=message.chat.id)
            await message.answer(exc.message)
        except Exception:
            logger.exception("Не удалось отправить изображение из generate_image")


async def _answer_photo_bytes(
    message: Message, raw: bytes, filename: str, *, as_file: bool = False
) -> Message | None:
    """Фото, а при ``IMAGE_PROCESS_FAILED`` — повтор и затем документ.

    ``as_file`` сразу отдаёт исходный файл: так сохраняется альфа-канал.
    Telegram отдаёт ``IMAGE_PROCESS_FAILED`` и на валидный файл, который
    через минуту принимает без изменений. Обрыв соединения
    (``ServerDisconnectedError``) тоже не должен терять уже скачанный файл:
    sendPhoto повторяется, затем тот же файл уходит документом.
    ``sendDocument`` картинку не обрабатывает, поэтому оплаченный результат
    всё равно доходит. Возвращает отправленное сообщение: из него берут
    ``file_id`` для следующей правки.
    """
    from app.bot.image_retry import telegram_photo_needs_document
    from app.bot.photo_pacer import send_photo_paced
    from app.vk.errors import VkNetworkError

    if as_file:
        return await _flood_send(
            lambda: message.answer_document(
                document=BufferedInputFile(raw, filename=filename),
                request_timeout=120,
            )
        )

    async def _send_photo() -> Message:
        return await message.answer_photo(
            photo=BufferedInputFile(raw, filename=filename),
            request_timeout=120,
        )

    async def _photo_or_retry_network() -> Message:
        last_network: VkNetworkError | None = None
        for attempt, pause in ((1, 1.0), (2, 4.0), (3, 8.0), (4, 0.0)):
            try:
                return await send_photo_paced(message.chat.id, _send_photo)
            except VkNetworkError as exc:
                last_network = exc
                logger.warning("telegram_photo_network", attempt=attempt, size=len(raw))
                if pause <= 0:
                    raise
                await asyncio.sleep(pause)
        if last_network is None:
            raise RuntimeError("Повтор отправки фото закончился без ошибки сети")
        raise last_network

    last_error: VkBadRequest | None = None
    network_error: VkNetworkError | None = None
    for attempt in (1, 2):
        try:
            return await _photo_or_retry_network()
        except VkBadRequest as exc:
            last_error = exc
            if "IMAGE_PROCESS_FAILED" in str(exc) and attempt == 1:
                logger.warning(
                    "telegram_image_process_failed", attempt=attempt, size=len(raw)
                )
                continue
            break
        except VkNetworkError as exc:
            network_error = exc
            break
    if network_error is not None:
        try:
            return await _flood_send(
                lambda: message.answer_document(
                    document=BufferedInputFile(raw, filename=filename),
                    request_timeout=120,
                )
            )
        except VkNetworkError:
            raise network_error
    if last_error is None or not telegram_photo_needs_document(last_error):
        if last_error is not None:
            raise last_error
        return None
    return await _flood_send(
        lambda: message.answer_document(
            document=BufferedInputFile(raw, filename=filename),
            request_timeout=120,
        )
    )


async def _answer_video_bytes(message: Message, raw: bytes, filename: str) -> Message:
    """Ролик, а при обрыве Telegram — повтор и затем документ.

    Оплаченный файл уже скачан. ``ServerDisconnectedError`` не должен
    заканчиваться одной попыткой: sendVideo повторяется, затем те же байты
    уходят документом.
    """
    from app.vk.errors import VkNetworkError

    async def _send_video() -> Message:
        return await message.answer_video(
            video=BufferedInputFile(raw, filename=filename),
            request_timeout=180,
        )

    last_network: VkNetworkError | None = None
    bad_request: VkBadRequest | None = None
    for attempt, pause in ((1, 1.0), (2, 4.0), (3, 8.0), (4, 0.0)):
        try:
            return await _send_video()
        except VkBadRequest as exc:
            bad_request = exc
            logger.warning("telegram_video_rejected", attempt=attempt, size=len(raw))
            break
        except VkNetworkError as exc:
            last_network = exc
            logger.warning("telegram_video_network", attempt=attempt, size=len(raw))
            if pause <= 0:
                break
            await asyncio.sleep(pause)
    try:
        return await _flood_send(
            lambda: message.answer_document(
                document=BufferedInputFile(raw, filename=filename),
                request_timeout=180,
            )
        )
    except VkNetworkError:
        if last_network is not None:
            raise last_network
        raise
    except VkBadRequest:
        if bad_request is not None:
            raise bad_request
        raise


async def _send_outbound_media(
    message: Message,
    items: list[OutboundMedia],
    profile: AssistantProfile | None = None,
) -> None:
    """Отправляет файлы из media-tools (видео, аудио, транскрипт, правки)."""
    for item in items:
        try:
            if item.kind == "image":
                from app.bot.image_retry import (
                    IMAGE_KEEP_TEXT,
                    IMAGE_RETRY_TEXT,
                    note_failed_image,
                )
                from app.vk.errors import VkNetworkError

                as_file = profile is not None and M._image_as_file(profile, item.model)
                user_id = message.from_user.id if message.from_user else message.chat.id
                if item.url:
                    try:
                        raw = await _download_image_url(item.url)
                    except AssistAIError:
                        if await note_failed_image(
                            message.chat.id,
                            user_id,
                            item.url,
                            item.filename,
                            as_file=as_file,
                        ):
                            await message.answer(IMAGE_RETRY_TEXT)
                            continue
                        raise
                    try:
                        await _answer_photo_bytes(
                            message, raw, item.filename, as_file=as_file
                        )
                    except (
                        VkBadRequest,
                        VkNetworkError,
                        VkRetryAfter,
                    ):
                        if await note_failed_image(
                            message.chat.id,
                            user_id,
                            item.url,
                            item.filename,
                            as_file=as_file,
                        ):
                            await message.answer(IMAGE_KEEP_TEXT)
                            continue
                        raise
                elif item.data:
                    try:
                        await _answer_photo_bytes(
                            message, item.data, item.filename, as_file=as_file
                        )
                    except (
                        VkBadRequest,
                        VkNetworkError,
                        VkRetryAfter,
                    ):
                        from app.bot.file_retry import keep_paid_bytes

                        if await keep_paid_bytes(
                            message.chat.id,
                            user_id,
                            item.data,
                            item.filename,
                            kind="document",
                            mime=item.mime_type or "image/png",
                        ):
                            await message.answer(IMAGE_KEEP_TEXT)
                            continue
                        raise
            elif item.kind == "audio":
                from app.bot.file_retry import AUDIO_KEEP_TEXT, keep_paid_bytes
                from app.vk.errors import VkNetworkError

                if not item.data:
                    continue
                user_id = message.from_user.id if message.from_user else message.chat.id
                audio = BufferedInputFile(item.data, filename=item.filename)
                try:
                    if item.filename.endswith((".ogg", ".opus")):
                        await message.answer_voice(voice=audio)
                    else:
                        await message.answer_audio(audio=audio)
                except (VkBadRequest, VkNetworkError, VkRetryAfter):
                    if await keep_paid_bytes(
                        message.chat.id,
                        user_id,
                        item.data,
                        item.filename,
                        kind="audio",
                        mime=item.mime_type,
                    ):
                        await message.answer(AUDIO_KEEP_TEXT)
                        continue
                    raise
            elif item.kind == "video":
                from app.bot.video_retry import VIDEO_KEEP_TEXT, note_failed_video
                from app.vk.errors import VkNetworkError

                if not item.data:
                    continue
                user_id = message.from_user.id if message.from_user else message.chat.id
                try:
                    await _answer_video_bytes(message, item.data, item.filename)
                except (VkBadRequest, VkNetworkError, VkRetryAfter):
                    saved = False
                    if isinstance(item.url, str) and item.url:
                        saved = await note_failed_video(
                            message.chat.id, user_id, item.url, item.filename
                        )
                    if not saved and item.data:
                        from app.bot.file_retry import keep_paid_bytes

                        saved = await keep_paid_bytes(
                            message.chat.id,
                            user_id,
                            item.data,
                            item.filename,
                            kind="document",
                            mime=item.mime_type or "video/mp4",
                        )
                    if saved:
                        await message.answer(VIDEO_KEEP_TEXT)
                        continue
                    raise
            elif item.kind == "document":
                from app.bot.file_retry import TEXT_KEEP_TEXT, keep_paid_bytes
                from app.vk.errors import VkNetworkError

                if not item.data:
                    continue
                document_bytes = item.data
                user_id = message.from_user.id if message.from_user else message.chat.id
                try:
                    await _flood_send(
                        lambda: message.answer_document(
                            document=BufferedInputFile(
                                document_bytes, filename=item.filename
                            )
                        )
                    )
                except (VkBadRequest, VkNetworkError, VkRetryAfter):
                    if await keep_paid_bytes(
                        message.chat.id,
                        user_id,
                        document_bytes,
                        item.filename,
                        kind="document",
                        mime=item.mime_type,
                    ):
                        await message.answer(TEXT_KEEP_TEXT)
                        continue
                    raise
        except Exception:
            logger.exception(
                "outbound_media_send_failed", kind=item.kind, filename=item.filename
            )


async def _send_generated_image(
    message: Message, image: str, index: int, *, as_file: bool = False
) -> Message | None:
    """URL сначала качается ботом, затем уходит файлом; base64 — сразу файлом.

    Сырой URL Telegram часто не достаёт (``failed to get HTTP URL content``).
    ``URLInputFile`` качает CDN внутри ``sendPhoto`` и при медленном
    ``s3.polza.ai`` ловит ``Request timeout`` (~30 с). Скачиваем отдельно
    (до 120 с), в Telegram отдаём уже байты.
    """
    from app.bot.image_retry import (
        IMAGE_KEEP_TEXT,
        IMAGE_RETRY_TEXT,
        note_failed_image,
    )
    from app.vk.errors import VkNetworkError

    filename = "image.png" if index == 0 else f"image_{index + 1}.png"
    user_id = message.from_user.id if message.from_user else message.chat.id
    if _is_http_url(image):
        try:
            raw = await _download_image_url(image)
        except AssistAIError:
            if await note_failed_image(
                message.chat.id, user_id, image, filename, as_file=as_file
            ):
                raise AssistAIError(IMAGE_RETRY_TEXT) from None
            raise
    else:
        try:
            raw = base64.b64decode(image, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise AssistAIError(
                "Провайдер вернул нечитаемый base64 изображения."
            ) from exc
    if not raw:
        raise AssistAIError("Провайдер вернул пустое изображение.")
    try:
        return await _answer_photo_bytes(message, raw, filename, as_file=as_file)
    except VkRetryAfter:
        from app.bot.file_retry import keep_paid_bytes

        saved = await keep_paid_bytes(
            message.chat.id,
            user_id,
            raw,
            filename,
            kind="document",
            mime="image/png",
        )
        if saved:
            logger.info("image_flood_kept", chat_id=message.chat.id, bytes=len(raw))
            return None
        logger.warning(
            "image_flood_bytes_unkept", chat_id=message.chat.id, bytes=len(raw)
        )
        raise
    except (VkBadRequest, VkNetworkError):
        if _is_http_url(image) and await note_failed_image(
            message.chat.id, user_id, image, filename, as_file=as_file
        ):
            raise AssistAIError(IMAGE_KEEP_TEXT) from None
        from app.bot.file_retry import keep_paid_bytes

        if await keep_paid_bytes(
            message.chat.id,
            user_id,
            raw,
            filename,
            kind="document",
            mime="image/png",
        ):
            raise AssistAIError(IMAGE_KEEP_TEXT) from None
        raise


async def _send_voice_reply(
    message: Message,
    assistant: AssistAIClient,
    profile: AssistantProfile,
    text: str,
) -> None:
    """Озвучивает ответ персоны. Сбой TTS не откатывает текст и историю."""
    tts_text = M._clip_tts_text(text)
    if not tts_text:
        return
    model = M._tts_model_of(profile, assistant)
    voice = M._resolve_profile_tts_voice(profile, assistant)
    fmt = profile.tts_format or assistant.config.default_tts_format
    role: str | None = None
    if is_speechkit_tts_model(model):
        fmt = "opus"
        requested_role = profile.tts_role or assistant.config.speechkit_role
        role = resolve_speechkit_role(voice, requested_role) or None
    user_id = message.from_user.id if message.from_user else message.chat.id
    bind_request_user(user_id)
    try:
        speech = await job_queue.synthesize_speech(
            assistant,
            tts_text,
            model=model,
            voice=voice,
            response_format=fmt,
            role=role,
            billing_user_id=user_id,
        )
    except (AssistAIError, httpx.TimeoutException, ValueError) as exc:
        _log_handler_error(exc)
        await message.answer("⚠️ Не удалось озвучить ответ.")
        return
    except Exception:
        logger.exception("Непредвиденная ошибка TTS")
        await message.answer("⚠️ Не удалось озвучить ответ.")
        return
    from app.bot.file_retry import AUDIO_KEEP_TEXT, keep_paid_bytes
    from app.vk.errors import VkNetworkError

    async def _keep_speech() -> bool:
        return await keep_paid_bytes(
            message.chat.id,
            user_id,
            speech.audio,
            speech.filename,
            kind="audio",
            mime=speech.mime_type,
        )

    audio = BufferedInputFile(speech.audio, filename=speech.filename)
    # MP3 (ElevenLabs) — как audio; OGG — как voice-bubble.
    if speech.mime_type == "audio/mpeg" or speech.filename.casefold().endswith(".mp3"):
        try:
            await message.answer_audio(audio=audio)
        except (VkBadRequest, VkNetworkError, VkRetryAfter) as exc:
            logger.warning("Не удалось отправить озвучку (audio): %s", exc)
            if await _keep_speech():
                await message.answer(AUDIO_KEEP_TEXT)
        return
    try:
        await message.answer_voice(voice=audio)
    except (VkBadRequest, VkNetworkError, VkRetryAfter) as exc:
        logger.warning("Мессенджер не принял voice, пробую audio: %s", exc)
        try:
            await message.answer_audio(
                audio=BufferedInputFile(speech.audio, filename=speech.filename)
            )
        except (VkBadRequest, VkNetworkError, VkRetryAfter) as nested:
            logger.warning("Не удалось отправить озвучку: %s", nested)
            if await _keep_speech():
                await message.answer(AUDIO_KEEP_TEXT)
