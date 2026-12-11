"""Платная расшифровка: парковка объекта S3 и отправка в чат."""

from __future__ import annotations

from app.bot.constants import (
    Bot,
    S3Storage,
    VkBadRequest,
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
from app.bot.text_delivery import _flood_send
from app.bot.vk_text import (
    MAX_TEXT_LIMIT,
    MAX_TEXT_SAFE,
    clip_max_text,
    max_text_units,
    split_max_text,
)
from app.storage.s3_storage import (
    TRANSCRIPT_PREFIX,
    TRANSCRIPT_RETENTION_DAYS,
    TRANSCRIPT_URL_SECONDS,
)
from app.vk.errors import VkRetryAfter

_PAID_TRANSCRIPT_INTRO = "Файл расшифровки в чат не дошёл. Ниже уже готовый текст."
_PAID_TRANSCRIPT_PREVIEW = "Файл расшифровки в чат не дошёл. Ниже начало текста."
_PAID_TRANSCRIPT_MORE = (
    "Дальше текст не присылаю. Полный файл по ссылке, "
    f"она действует {TRANSCRIPT_RETENTION_DAYS} дней."
)
_PAID_TRANSCRIPT_MORE_UNSTORED = (
    "Дальше текст не присылаю: полная копия в хранилище не легла."
)
# Пять сообщений, не вся расшифровка: дальше Telegram отвечает flood.
_TRANSCRIPT_CHAT_CHUNKS = 5
# В историю темы уходит фрагмент, не час аудио. Лимит истории — число реплик.
_TRANSCRIPT_HISTORY_CHARS = 4000


def _transcript_history_body(
    filename: str, transcript: str, *, link_sent: bool, shown: bool
) -> str:
    """Короткая реплика для темы. Полный текст и ссылка сюда не кладутся."""
    excerpt = clip_max_text(transcript, _TRANSCRIPT_HISTORY_CHARS)
    if shown and excerpt == transcript:
        return (
            f"Расшифровка «{filename}» отправлена текстом ({len(transcript)} символов)."
        )
    if excerpt != transcript:
        excerpt = excerpt.rstrip() + "…"
    if link_sent:
        where = (
            f"Полный текст ({len(transcript)} символов) — "
            f"ссылка в чате, действует {TRANSCRIPT_RETENTION_DAYS} дней."
        )
    else:
        where = f"Полный текст ({len(transcript)} символов) в хранилище не лёг."
    if shown:
        lead = f"Расшифровка «{filename}»: в чат ушло только начало."
    else:
        lead = f"Расшифровка «{filename}» в чат не дошла."
    return f"{lead} {where}\n\n{excerpt}"


async def _drop_transcript_object(
    storage: S3Storage, object_key: str, chat_id: int
) -> None:
    """Снимает копию, которую не удалось отдать ссылкой. Ключ в лог не пишется."""
    try:
        await storage.delete_object(object_key)
    except Exception:
        logger.warning("upload_transcript_park_delete_failed", chat_id=chat_id)


async def _park_transcript_copy(
    storage: S3Storage, chat_id: int, user_id: int, raw: bytes
) -> tuple[str, str] | None:
    """Полный текст и ссылка на скачивание. None — копии, которой можно пользоваться, нет.

    Ключ не совпадает с исходным аудио. Сессия его не удаляет: бакет снимает
    префикс ``transcripts/`` через 7 дней. Без lifecycle объект не кладётся.
    """
    import uuid

    try:
        await storage.ensure_transcript_lifecycle()
    except Exception:
        logger.warning("upload_transcript_lifecycle_failed", chat_id=chat_id)
        return None
    object_key = (
        f"{TRANSCRIPT_PREFIX}{chat_id}/{user_id}/{uuid.uuid4().hex}/transcript.txt"
    )
    try:
        await storage.upload_bytes(
            object_key=object_key, data=raw, content_type="text/plain"
        )
    except Exception:
        logger.warning("upload_transcript_park_failed", chat_id=chat_id, bytes=len(raw))
        return None
    try:
        url = await storage.create_presigned_get(
            object_key, expires_in=TRANSCRIPT_URL_SECONDS
        )
    except Exception:
        logger.warning("upload_transcript_link_failed", chat_id=chat_id)
        await _drop_transcript_object(storage, object_key, chat_id)
        return None
    if not url or max_text_units(url) > MAX_TEXT_LIMIT:
        await _drop_transcript_object(storage, object_key, chat_id)
        return None
    logger.info("upload_transcript_parked", chat_id=chat_id, bytes=len(raw))
    return url, object_key


async def _send_transcript_link(bot: Bot, chat_id: int, url: str) -> bool:
    """Одно сообщение: пояснение и ссылка. Обещание без URL не отправляется."""
    from app.vk.errors import VkNetworkError

    payload = f"{_PAID_TRANSCRIPT_MORE}\n{url}"
    if max_text_units(payload) > MAX_TEXT_LIMIT:
        return False
    try:
        await _flood_send(lambda: bot.send_message(chat_id, payload))
    except (VkBadRequest, VkNetworkError, VkRetryAfter):
        logger.warning("upload_transcript_more_failed", chat_id=chat_id)
        return False
    return True


async def _send_paid_transcript_text(
    bot: Bot, chat_id: int, text: str, *, download_url: str | None
) -> tuple[bool, bool]:
    """Не больше пяти кусков. Пара: превью ушло целиком, ссылка ушла в чат."""
    from app.vk.errors import VkNetworkError

    chunks = split_max_text(text, MAX_TEXT_SAFE)
    if not chunks:
        return True, False
    shown = chunks[:_TRANSCRIPT_CHAT_CHUNKS]
    intro = (
        _PAID_TRANSCRIPT_PREVIEW if len(chunks) > len(shown) else _PAID_TRANSCRIPT_INTRO
    )
    try:
        await _flood_send(lambda: bot.send_message(chat_id, intro))
    except (VkBadRequest, VkNetworkError, VkRetryAfter):
        logger.warning("upload_transcript_intro_failed", chat_id=chat_id)
    preview_sent = True
    for chunk in shown:
        try:
            await _flood_send(lambda: bot.send_message(chat_id, chunk))
        except (VkBadRequest, VkNetworkError, VkRetryAfter):
            logger.warning(
                "upload_transcript_text_failed",
                chat_id=chat_id,
                chars=len(text),
            )
            preview_sent = False
            break
    link_sent = False
    if len(chunks) > len(shown):
        if download_url:
            link_sent = await _send_transcript_link(bot, chat_id, download_url)
        else:
            try:
                await _flood_send(
                    lambda: bot.send_message(chat_id, _PAID_TRANSCRIPT_MORE_UNSTORED)
                )
            except (VkBadRequest, VkNetworkError, VkRetryAfter):
                logger.warning("upload_transcript_more_failed", chat_id=chat_id)
    return preview_sent, link_sent
