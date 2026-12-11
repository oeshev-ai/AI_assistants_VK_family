"""DTO и константы аудио/видео API."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any

_VIDEO_FAILED_USER = (
    "Видео не получилось, в чат оно не придёт. "
    "Если попросить ещё раз, начнётся новая генерация."
)
_VIDEO_POLL_USER = (
    "Видео в этот чат не придёт: задача ушла в сервис, "
    "но готовность проверить не удалось. "
    "Если попросить ещё раз, начнётся новая генерация."
)
_VIDEO_DOWNLOAD_USER = (
    "Видео в этот чат не придёт: файл не скачался. "
    "Если попросить ещё раз, начнётся новая генерация."
)
_VIDEO_RETRY_PAUSE = 1.0


def video_user_error(kind: str) -> str:
    """Stable Telegram-safe copy for video failures (no provider payloads/URLs)."""
    if kind == "poll":
        return _VIDEO_POLL_USER
    if kind == "download":
        return _VIDEO_DOWNLOAD_USER
    return _VIDEO_FAILED_USER


@dataclass(frozen=True)
class SpeechResult:
    """Готовый аудиоответ TTS: байты, имя файла и MIME."""

    audio: bytes
    filename: str
    mime_type: str
    cost_usd: float | None = None
    cost_rub: float | None = None
    cost_source: str | None = None
    provider_id: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    """Распознанный текст и фактическая цена, если провайдер её вернул."""

    text: str
    cost_usd: float | None = None
    cost_rub: float | None = None
    cost_source: str | None = None
    provider_id: str | None = None
    model: str | None = None


def extract_cost_rub(usage: dict[str, Any] | None) -> float | None:
    """``usage.cost_rub`` или алиас ``usage.cost``.

    Пропускает bool и нечисловые значения. NaN, Inf и отрицательные
    отсекаются: если ``cost_rub`` числовой, но непригоден, алиас ``cost``
    его не подменяет.
    """
    if not isinstance(usage, dict):
        return None
    for key in ("cost_rub", "cost"):
        if key not in usage:
            continue
        value = usage[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if not math.isfinite(number) or number < 0:
            return None
        return number
    return None


def _usage_price(
    usage: dict[str, Any] | None,
) -> tuple[float | None, float | None, str | None]:
    """``(cost_usd, cost_rub, cost_source)``. Рубли провайдера не переводим в USD."""
    rub = extract_cost_rub(usage)
    if rub is None:
        return None, None, None
    return None, rub, "cost_rub"


@dataclass(frozen=True)
class VideoResult:
    """Готовый ролик: байты файла, имя и MIME."""

    data: bytes
    filename: str
    mime_type: str = "video/mp4"
    cost_usd: float | None = None
    cost_rub: float | None = None
    cost_source: str | None = None
    provider_id: str | None = None
    model: str | None = None
    source_url: str | None = None


# Seedance 2.0: до 9 изображений-референсов и на Polza, и на ProxyAPI.
VIDEO_MAX_REFERENCE_IMAGES = 9
VIDEO_REFERENCE_MAX_BYTES = 10 * 1024 * 1024
# Совпадает с app.llm.vision.MAX_IMAGE_SIZE_MB. Видео — запас над лимитом Bot API.
CDN_IMAGE_MAX_BYTES = 20 * 1024 * 1024
CDN_VIDEO_MAX_BYTES = 64 * 1024 * 1024
_IMAGE_MIME = {
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/png": "image/png",
    "image/webp": "image/webp",
    "image/gif": "image/gif",
}


@dataclass(frozen=True)
class VideoReference:
    """Картинка-референс для видео: байты или публичный https URL."""

    data: bytes | None = None
    url: str | None = None
    mime_type: str = "image/png"


def safe_image_mime(mime: str | None) -> str:
    """MIME для data-URI референса. Неизвестный тип становится ``image/png``."""
    cleaned = (mime or "").split(";", 1)[0].strip().casefold()
    return _IMAGE_MIME.get(cleaned, "image/png")


def decode_image_b64(value: str) -> tuple[bytes, str]:
    """Сырой base64 или data-URI → байты и MIME. Пустой результат — битые данные."""
    mime = "image/png"
    raw = value.strip()
    if raw.startswith("data:"):
        header, _, payload = raw.partition(",")
        declared = header[5:].split(";", 1)[0].strip()
        if declared:
            mime = safe_image_mime(declared)
        raw = payload
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception:
        return b"", mime
    return data, mime
