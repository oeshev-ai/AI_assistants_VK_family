"""Короткий токен на кнопку «Сохранить в память».

Живёт 15 минут в процессе бота. В callback уходит только токен:
байты и ключ S3 остаются здесь. Чужой user_id токен не получает.
Пока память выключена, кнопка не ставится и база не читается.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import structlog

logger = structlog.get_logger("memory.save_offer")

_TTL_SEC = 15 * 60
_offers: dict[str, SaveOffer] = {}


@dataclass(slots=True)
class SaveOffer:
    token: str
    user_id: int
    chat_id: int
    filename: str
    mime: str
    kind: str
    size_bytes: int
    expires_at: float
    data: bytes | None = None
    s3_key: str | None = None


def reset_offers() -> None:
    _offers.clear()


def put_offer(
    *,
    user_id: int,
    chat_id: int,
    filename: str,
    mime: str,
    kind: str,
    size_bytes: int,
    data: bytes | None = None,
    s3_key: str | None = None,
    now: float | None = None,
) -> SaveOffer:
    moment = time.time() if now is None else now
    _purge(moment)
    token = secrets.token_urlsafe(9)
    offer = SaveOffer(
        token=token,
        user_id=user_id,
        chat_id=chat_id,
        filename=filename,
        mime=mime,
        kind=kind,
        size_bytes=size_bytes,
        expires_at=moment + _TTL_SEC,
        data=data,
        s3_key=s3_key,
    )
    _offers[token] = offer
    return offer


def peek_offer(token: str, *, now: float | None = None) -> SaveOffer | None:
    moment = time.time() if now is None else now
    _purge(moment)
    offer = _offers.get(token)
    if offer is None or offer.expires_at <= moment:
        _offers.pop(token, None)
        return None
    return offer


def take_offer(token: str, *, now: float | None = None) -> SaveOffer | None:
    offer = peek_offer(token, now=now)
    if offer is None:
        return None
    _offers.pop(token, None)
    return offer


def _purge(now: float) -> None:
    expired = [token for token, offer in _offers.items() if offer.expires_at <= now]
    for token in expired:
        _offers.pop(token, None)


Send = Callable[..., Awaitable[object]]
# Пары (подпись, callback). Клавиатуру собирает слой бота: память не знает VK.
MarkupFactory = Callable[[Sequence[tuple[str, str]]], object]


async def offer_file_message(
    send: Send,
    *,
    user_id: int,
    chat_id: int,
    filename: str,
    mime: str,
    kind: str,
    data: bytes | None = None,
    s3_key: str | None = None,
    size_bytes: int | None = None,
    label: str = "💾 Сохранить в память",
    markup_for: MarkupFactory,
) -> bool:
    """Сообщение с кнопкой. ``MEMORY_ENABLED=0`` выходит до базы и S3."""
    from app.infra.settings import get_settings
    from app.memory.file_storage import current_file_store

    settings = get_settings()
    if not settings.memory_enabled:
        return False
    store = current_file_store()
    if store is None:
        return False
    size = len(data) if data is not None else (size_bytes or 0)
    if size <= 0 or size > settings.memory_file_max_mb * 1024 * 1024:
        return False
    try:
        if await store.count_for(user_id) >= settings.memory_files_limit:
            return False
    except Exception as exc:
        logger.warning("memory_offer_count_failed", error=type(exc).__name__)
        return False
    offer = put_offer(
        user_id=user_id,
        chat_id=chat_id,
        filename=filename,
        mime=mime,
        kind=kind,
        size_bytes=size,
        data=data,
        s3_key=s3_key,
    )
    markup = markup_for([(label, f"mem:save:{offer.token}")])
    try:
        await send("Можно сохранить файл в память.", reply_markup=markup)
    except Exception as exc:
        logger.warning("memory_offer_send_failed", error=type(exc).__name__)
        return False
    return True


async def offer_images(
    send: Send,
    *,
    user_id: int,
    chat_id: int,
    images: list[tuple[str, str, bytes]],
    markup_for: MarkupFactory,
) -> bool:
    """Кнопка на каждое фото. Пока память выключена, сообщение не отправляется."""
    from app.infra.settings import get_settings
    from app.memory.file_storage import current_file_store

    settings = get_settings()
    if not settings.memory_enabled or not images:
        return False
    store = current_file_store()
    if store is None:
        return False
    try:
        if await store.count_for(user_id) >= settings.memory_files_limit:
            return False
    except Exception as exc:
        logger.warning("memory_offer_count_failed", error=type(exc).__name__)
        return False
    offers: list[SaveOffer] = []
    for filename, mime, data in images:
        if not data:
            continue
        offers.append(
            put_offer(
                user_id=user_id,
                chat_id=chat_id,
                filename=filename or "photo.jpg",
                mime=mime or "image/jpeg",
                kind="vision",
                size_bytes=len(data),
                data=data,
            )
        )
    if not offers:
        return False
    buttons: list[tuple[str, str]] = []
    for index, offer in enumerate(offers, start=1):
        text = (
            "💾 Сохранить в память"
            if len(offers) == 1
            else f"💾 Сохранить фото {index}"
        )
        buttons.append((text, f"mem:save:{offer.token}"))
    try:
        await send(
            "Можно сохранить фото в память.",
            reply_markup=markup_for(buttons),
        )
    except Exception as exc:
        logger.warning("memory_offer_send_failed", error=type(exc).__name__)
        return False
    return True


async def offer_pdf_memory(
    send: Send,
    *,
    user_id: int,
    chat_id: int,
    filename: str,
    data: bytes,
    markup_for: MarkupFactory,
) -> None:
    """Текстовый PDF — как раньше. Скан — описание страниц, сверх лимита отказ."""
    from app.infra.settings import get_settings
    from app.memory.parse import pdf_overview

    if not get_settings().memory_enabled:
        return
    overview = pdf_overview(data)
    if overview is None:
        return
    has_text, pages = overview
    if has_text:
        await offer_file_message(
            send,
            user_id=user_id,
            chat_id=chat_id,
            filename=filename,
            mime="application/pdf",
            kind="pdf",
            data=data,
            markup_for=markup_for,
        )
        return
    limit = get_settings().memory_vision_max_pages
    if pages > limit:
        try:
            await send(
                f"В скане {pages} стр. Память сохраняет описание "
                f"не больше {limit} страниц."
            )
        except Exception as exc:
            logger.warning("memory_offer_send_failed", error=type(exc).__name__)
        return
    await offer_file_message(
        send,
        user_id=user_id,
        chat_id=chat_id,
        filename=filename,
        mime="application/pdf",
        kind="scan",
        data=data,
        label="Сохранить описание страниц",
        markup_for=markup_for,
    )
