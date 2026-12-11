"""ImageModelScope и contextvars текущего хода."""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Self

_REQUEST_IMAGE_MODEL: ContextVar[str | None] = ContextVar(
    "request_image_model", default=None
)
_REQUEST_IMAGE_SIZE: ContextVar[str | None] = ContextVar(
    "request_image_size", default=None
)
_REQUEST_IMAGE_BACKGROUND: ContextVar[str | None] = ContextVar(
    "request_image_background", default=None
)
_REQUEST_IMAGE_AS_FILE: ContextVar[dict[str, bool] | None] = ContextVar(
    "request_image_as_file", default=None
)
IMAGE_BACKGROUNDS = ("auto", "transparent", "opaque")
_REQUEST_IMAGES: ContextVar[list[dict[str, str]] | None] = ContextVar(
    "request_generated_images", default=None
)
_GENERATION_IDS: ContextVar[list[str | None] | None] = ContextVar(
    "assist_ai_generation_ids", default=None
)


def _set_generation_ids(ids: list[str | None]) -> None:
    """Store image generation ids for the current asyncio task only."""
    _GENERATION_IDS.set(list(ids))


def _get_generation_ids() -> list[str | None]:
    value = _GENERATION_IDS.get()
    return list(value) if value else []


def current_image_as_file(model_id: str | None) -> bool:
    """Флаг «файлом» для модели текущего хода. Вне хода — фото."""
    if not isinstance(model_id, str) or not model_id.strip():
        return False
    flags = _REQUEST_IMAGE_AS_FILE.get()
    if not isinstance(flags, dict):
        return False
    return flags.get(model_id.strip()) is True


def generated_image_records() -> list[dict[str, str]]:
    """Картинки generate_image этого хода, без служебных generation_id."""
    bucket = _REQUEST_IMAGES.get() or []
    records: list[dict[str, str]] = []
    for item in bucket:
        kind = item.get("type")
        value = item.get("value")
        if kind in {"url", "base64"} and isinstance(value, str) and value:
            records.append({"type": kind, "value": value})
    return records


def _user_photo_count() -> int:
    """Фото пользователя в текущем ходе. Импорт локальный: media_tools → image_ops."""
    from app.media.media_tools import get_user_media

    return sum(1 for item in get_user_media() if item.kind == "image" and item.data)


class ImageModelScope:
    """На время запроса подставляет image-модель персоны и собирает картинки.

    Если модель сама передала ``model``, её значение важнее.
    Размер персоны важнее аргумента ``size`` инструмента: выбор в настройках
    должен дойти до провайдера. Пустой размер персоны оставляет аргумент
    инструмента, а если его нет — ``1024x1024``.
    Байты и URL из ``generate_image`` копятся в ``images`` и не уходят
    обратно в контекст текстовой модели.
    """

    def __init__(
        self,
        model: str | None,
        size: str | None = None,
        background: str | None = None,
        as_file: dict[str, bool] | None = None,
    ) -> None:
        self._model = (
            model.strip() if isinstance(model, str) and model.strip() else None
        )
        self._size = size.strip() if isinstance(size, str) and size.strip() else None
        self._background = (
            background.strip()
            if isinstance(background, str) and background.strip()
            else None
        )
        self._as_file = dict(as_file) if isinstance(as_file, dict) else {}
        self.images: list[dict[str, str]] = []
        self._token: Token[str | None] | None = None
        self._size_token: Token[str | None] | None = None
        self._background_token: Token[str | None] | None = None
        self._as_file_token: Token[dict[str, bool] | None] | None = None
        self._images_token: Token[list[dict[str, str]] | None] | None = None

    def __enter__(self) -> Self:
        self._token = _REQUEST_IMAGE_MODEL.set(self._model)
        self._size_token = _REQUEST_IMAGE_SIZE.set(self._size)
        self._background_token = _REQUEST_IMAGE_BACKGROUND.set(self._background)
        self._as_file_token = _REQUEST_IMAGE_AS_FILE.set(self._as_file)
        self._images_token = _REQUEST_IMAGES.set(self.images)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._images_token is not None:
            _REQUEST_IMAGES.reset(self._images_token)
        if self._as_file_token is not None:
            _REQUEST_IMAGE_AS_FILE.reset(self._as_file_token)
        if self._background_token is not None:
            _REQUEST_IMAGE_BACKGROUND.reset(self._background_token)
        if self._size_token is not None:
            _REQUEST_IMAGE_SIZE.reset(self._size_token)
        if self._token is not None:
            _REQUEST_IMAGE_MODEL.reset(self._token)


def note_generation_id(generation_id: str | None) -> None:
    """Кладёт id в scope текущего хода. В JSON для модели его не добавляют."""
    if not isinstance(generation_id, str) or not generation_id:
        return
    bucket = _REQUEST_IMAGES.get()
    if bucket is None:
        return
    bucket.append({"generation_id": generation_id})
