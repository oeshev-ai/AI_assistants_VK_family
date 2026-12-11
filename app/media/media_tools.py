"""Tools персоны для медиа: edit image, video, STT, TTS + исходящие вложения."""

from __future__ import annotations

import json
import time
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import structlog

from app.infra.request_user import current_request_user
from app.llm.assist_ai import AssistAIClient
from app.llm.errors import AssistAIError
from app.llm.image_ops import (
    _get_generation_ids,
    current_image_as_file,
    generated_image_records,
    note_generation_id,
)
from app.llm.media_api import (
    VIDEO_MAX_REFERENCE_IMAGES,
    SpeechResult,
    VideoReference,
    decode_image_b64,
    safe_image_mime,
)
from app.llm.tooling import BaseTool, _error_json, _exception_text
from app.llm.video_settings import current_video_settings
from app.media.media_utils import (
    MediaProcessingError,
    close_stt_chunks,
    iter_stt_chunk_bytes,
    prepare_audio_for_stt,
)

logger = structlog.get_logger("media_tools")

OutboundKind = Literal["image", "audio", "video", "document"]
UserMediaKind = Literal["image", "audio", "video"]


@dataclass
class OutboundMedia:
    kind: OutboundKind
    filename: str
    mime_type: str
    data: bytes | None = None
    url: str | None = None
    model: str | None = None


@dataclass
class UserMedia:
    kind: UserMediaKind
    filename: str
    mime_type: str
    data: bytes


@dataclass
class MediaBucket:
    """Собирает исходящие файлы за один ход диалога."""

    items: list[OutboundMedia] = field(default_factory=list)

    def add(self, item: OutboundMedia) -> None:
        self.items.append(item)


_REQUEST_OUTBOUND: ContextVar[MediaBucket | None] = ContextVar(
    "request_outbound_media", default=None
)
_REQUEST_USER_MEDIA: ContextVar[list[UserMedia] | None] = ContextVar(
    "request_user_media", default=None
)


class MediaTurnScope:
    """На время LLM-хода открывает корзину исходящих медиа."""

    def __init__(self) -> None:
        self.bucket = MediaBucket()
        self._token: Token[MediaBucket | None] | None = None

    def __enter__(self) -> Self:
        self._token = _REQUEST_OUTBOUND.set(self.bucket)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._token is not None:
            _REQUEST_OUTBOUND.reset(self._token)


def set_user_media(items: list[UserMedia]) -> Token[list[UserMedia] | None]:
    return _REQUEST_USER_MEDIA.set(items)


def reset_user_media(token: Token[list[UserMedia] | None]) -> None:
    _REQUEST_USER_MEDIA.reset(token)


def get_user_media() -> list[UserMedia]:
    return list(_REQUEST_USER_MEDIA.get() or [])


# Следующая реплика («речь в текст») приходит уже без байтов файла.
_RECENT_MEDIA_TTL_SEC = 15 * 60
_RECENT_MEDIA: dict[tuple[int, int], tuple[UserMedia, float]] = {}


def remember_recent_media(
    chat_id: int,
    user_id: int,
    items: list[UserMedia],
    *,
    now: float | None = None,
) -> None:
    """Запоминает последнее аудио или видео чата на один уточняющий ход."""
    moment = time.time() if now is None else now
    _purge_recent_media(moment)
    picked = next(
        (
            item
            for item in reversed(items)
            if item.kind in {"audio", "video"} and item.data
        ),
        None,
    )
    if picked is None:
        return
    _RECENT_MEDIA[(int(chat_id), int(user_id))] = (
        picked,
        moment + _RECENT_MEDIA_TTL_SEC,
    )


def recent_media(
    chat_id: int,
    user_id: int,
    *kinds: UserMediaKind,
    now: float | None = None,
) -> UserMedia | None:
    moment = time.time() if now is None else now
    _purge_recent_media(moment)
    held = _RECENT_MEDIA.get((int(chat_id), int(user_id)))
    if held is None:
        return None
    item, _expires = held
    if kinds and item.kind not in kinds:
        return None
    return item


def drop_recent_media(chat_id: int, user_id: int) -> None:
    _RECENT_MEDIA.pop((int(chat_id), int(user_id)), None)


def clear_recent_media() -> None:
    _RECENT_MEDIA.clear()


def _purge_recent_media(now: float) -> None:
    expired = [key for key, (_item, until) in _RECENT_MEDIA.items() if until <= now]
    for key in expired:
        _RECENT_MEDIA.pop(key, None)


def _outbound() -> MediaBucket | None:
    return _REQUEST_OUTBOUND.get()


def _last_user_media(*kinds: UserMediaKind) -> UserMedia | None:
    items = get_user_media()
    for item in reversed(items):
        if item.kind in kinds:
            return item
    return None


class EditImageTool(BaseTool):
    """Редактирование одного или нескольких изображений через ``/images/edits``."""

    def __init__(self, client: AssistAIClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "edit_image"

    @property
    def description(self) -> str:
        return (
            "Изменить присланные фото. Если фото больше одного, индексы обязательны: "
            "не угадывай роли по порядку альбома. "
            "Примеры: «костюм с фото 1 надень на человека с фото 2» — "
            "base_index=1, reference_indexes=[0]; "
            "«лицо с фото 1 замени лицом с фото 2» — base_index=1, reference_indexes=[0]; "
            "«предмет с фото 1 помести на фото 2» — base_index=1, reference_indexes=[0]. "
            "Фото 1 — это индекс 0."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Что изменить. Только просьба пользователя, без служебного текста.",
                },
                "base_index": {
                    "type": "integer",
                    "description": "Индекс основы с нуля. Обязателен, если фото больше одного.",
                },
                "reference_indexes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Индексы референсов с нуля. Обязательны, если фото больше одного.",
                },
                "edit_type": {
                    "type": "string",
                    "enum": [
                        "face_swap",
                        "outfit_transfer",
                        "object_insert",
                        "background_replace",
                        "style_transfer",
                        "generic",
                    ],
                    "description": "Тип правки.",
                },
            },
            "required": ["instruction"],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> str:
        instruction = kwargs.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            instruction = kwargs.get("prompt")
        model = kwargs.get("model")
        if not isinstance(instruction, str) or not instruction.strip():
            return _error_json("Параметр instruction обязателен.")
        images = [item for item in get_user_media() if item.kind == "image"]
        if not images:
            return _error_json(
                "Нет изображения во вложении. Попросите пользователя прислать картинку."
            )
        base, refs, error = _resolve_edit_indexes(images, kwargs)
        if error is not None:
            return _error_json(error)
        if base is None:
            raise RuntimeError("Индекс основы не выбран")
        ordered = [images[base]]
        labels = [str(base + 1)]
        for index in refs:
            ordered.append(images[index])
            labels.append(str(index + 1))
        files = [(item.data, item.filename, item.mime_type) for item in ordered]
        selected = model.strip() if isinstance(model, str) and model.strip() else None
        edit_type = kwargs.get("edit_type")
        from app.infra.security import security

        prompt = security.sanitize_prompt(instruction.strip())
        if isinstance(edit_type, str) and edit_type.strip():
            prompt = f"{edit_type.strip()}: {prompt}"
        config = getattr(self._client, "config", None)
        fallback = getattr(config, "default_image_edit_model", None)
        used_model = selected or (
            fallback if isinstance(fallback, str) and fallback.strip() else None
        )
        logger.info(
            "edit_image_call",
            count=len(files),
            base_index=base,
            reference_indexes=refs,
            model=selected,
        )
        from app.infra.image_gate import image_user_slot
        from app.infra.rate_limiter import rate_limiter

        user_id = current_request_user()
        if user_id is not None and not await rate_limiter.consume_image_bucket(
            user_id, "image_edit"
        ):
            retry_after = await rate_limiter.get_retry_after(user_id, "image_edit")
            return _error_json(
                f"Слишком много запросов картинок. Подождите {int(retry_after) or 60} секунд."
            )
        try:
            import app.infra.job_queue as job_queue

            async with image_user_slot(user_id):
                result = await job_queue.edit_images(
                    self._client,
                    files,
                    prompt,
                    model=selected,
                    labels=labels,
                    billing_user_id=user_id,
                )
        except AssistAIError as exc:
            from app.bot.image_retry import image_failure_reply
            from app.storage.upload_sessions import get_upload_request_context

            ctx = get_upload_request_context()
            billed = current_request_user()
            user_id = ctx.user_id if ctx is not None else billed
            chat_id = ctx.chat_id if ctx is not None else user_id
            if chat_id is not None and user_id is not None:
                return _error_json(
                    await image_failure_reply(
                        chat_id,
                        user_id,
                        exc,
                        as_file=current_image_as_file(used_model),
                    )
                )
            return _error_json(exc.message)
        except (TypeError, ValueError) as exc:
            return _error_json(_exception_text(exc))
        except Exception as exc:
            logger.exception("edit_image_failed")
            return _error_json(_exception_text(exc))

        for generation_id in _get_generation_ids():
            note_generation_id(
                generation_id if isinstance(generation_id, str) else None
            )
        bucket = _outbound()
        for index, image in enumerate(result):
            if image.startswith(("http://", "https://")):
                item = OutboundMedia(
                    kind="image",
                    filename=f"edited_{index + 1}.png",
                    mime_type="image/png",
                    url=image,
                    model=used_model,
                )
            else:
                import base64

                item = OutboundMedia(
                    kind="image",
                    filename=f"edited_{index + 1}.png",
                    mime_type="image/png",
                    data=base64.b64decode(image),
                    model=used_model,
                )
            if bucket is not None:
                bucket.add(item)
        logger.info("edit_image_done", count=len(result), base_index=base)
        return json.dumps(
            {
                "status": "success",
                "image_count": len(result),
                "base_index": base,
                "note": (
                    "Отредактированное изображение уже отправляется пользователю. "
                    "Кратко подтверди результат, без base64 и без URL."
                ),
            },
            ensure_ascii=False,
        )


def _resolve_edit_indexes(
    images: list[UserMedia], kwargs: dict[str, Any]
) -> tuple[int | None, list[int], str | None]:
    """Индексы из аргументов модели. При нескольких фото без индексов — ошибка."""
    raw_base = kwargs.get("base_index")
    raw_refs = kwargs.get("reference_indexes")
    count = len(images)
    if count > 1 and (not isinstance(raw_base, int) or not isinstance(raw_refs, list)):
        return (
            None,
            [],
            "Для нескольких фото укажи base_index и reference_indexes. Не угадывай роли.",
        )
    if count == 1 and not isinstance(raw_base, int):
        return 0, [], None
    if not isinstance(raw_base, int):
        return None, [], "Параметр base_index обязателен."
    if not 0 <= raw_base < count:
        return None, [], "Индекс основы вне диапазона фото."
    refs = _int_list(raw_refs) if raw_refs is not None else []
    if refs is None:
        return None, [], "reference_indexes должен быть списком индексов."
    refs = [index for index in refs if index != raw_base]
    if any(index < 0 or index >= count for index in refs):
        return None, [], "Индекс референса вне диапазона фото."
    return raw_base, refs, None


def _int_list(value: Any) -> list[int] | None:
    if value is None:
        return []
    if not isinstance(value, list):
        return None
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        result.append(item)
    return result


def video_reference_catalog() -> list[VideoReference]:
    """Фото пользователя, затем кадры generate_image этого хода. Индексы с нуля."""
    items: list[VideoReference] = []
    for media in get_user_media():
        if media.kind == "image" and media.data:
            items.append(
                VideoReference(
                    data=media.data, mime_type=safe_image_mime(media.mime_type)
                )
            )
    for record in generated_image_records():
        if record["type"] == "url":
            items.append(VideoReference(url=record["value"]))
            continue
        data, mime = decode_image_b64(record["value"])
        items.append(VideoReference(data=data, mime_type=mime))
    return items


def resolve_video_references(
    raw: Any,
) -> tuple[list[VideoReference] | None, str | None]:
    """Индексы → референсы. Пустой список оставляет текстовый ролик.

    Ошибка возвращается до вызова провайдера, чтобы не открывать платную задачу.
    """
    if raw is None:
        return None, None
    indexes = _int_list(raw)
    if indexes is None:
        return None, "reference_indexes должен быть списком целых чисел."
    if not indexes:
        return None, None
    if len(indexes) > VIDEO_MAX_REFERENCE_IMAGES:
        return None, (
            f"Можно передать не больше {VIDEO_MAX_REFERENCE_IMAGES} референсов."
        )
    if len(set(indexes)) != len(indexes):
        return None, "reference_indexes не должен повторять один и тот же номер."
    catalog = video_reference_catalog()
    if any(index < 0 or index >= len(catalog) for index in indexes):
        return None, (
            "Номер референса вне диапазона. "
            f"Сейчас доступно картинок: {len(catalog)} (номера с 0)."
        )
    return [catalog[index] for index in indexes], None


class GenerateVideoTool(BaseTool):
    """Генерация видео через ``/v1/videos`` с polling."""

    def __init__(self, client: AssistAIClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "generate_video"

    @property
    def description(self) -> str:
        return (
            "Сгенерировать короткое видео по описанию и картинкам-референсам. "
            "Вызывай, когда пользователь просит ролик, клип или анимацию. "
            "Если внешность, предмет или место уже есть на фото пользователя "
            "или на кадре из generate_image, передай reference_indexes. "
            "Без них сервис видит только текст. "
            "Генерация занимает минуты — предупреди об ожидании только кратко. "
            "Формат, длительность, разрешение и звук уже заданы в настройках персоны."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "Описание сцены и движения. Если переданы референсы, "
                        "называй их «первая картинка», «вторая картинка» "
                        "в порядке reference_indexes."
                    ),
                },
                "reference_indexes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Номера картинок-референсов. Сначала фото пользователя "
                        "в этом сообщении (0, 1, …), затем кадры generate_image "
                        "этого хода — их номера в поле reference_indexes ответа. "
                        "Порядок массива совпадает с «первая картинка» в prompt. "
                        f"Не больше {VIDEO_MAX_REFERENCE_IMAGES}. "
                        "Без поля уходит только текст."
                    ),
                },
                "model": {
                    "type": "string",
                    "description": "Модель видео. Необязательно.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> str:
        prompt = kwargs.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _error_json("Параметр prompt обязателен.")
        references, ref_error = resolve_video_references(
            kwargs.get("reference_indexes")
        )
        if ref_error:
            return _error_json(ref_error)
        from app.infra.rate_limiter import rate_limiter
        from app.infra.security import security

        user_id = current_request_user()
        if user_id is not None and not await rate_limiter.check_media_limit(user_id):
            retry_after = await rate_limiter.get_retry_after(user_id, "media")
            return _error_json(
                f"Слишком много медиа-запросов. Подождите {int(retry_after) or 60} секунд."
            )
        prompt = security.sanitize_prompt(prompt.strip())
        model = kwargs.get("model")
        selected = model.strip() if isinstance(model, str) and model.strip() else None
        scoped = current_video_settings()
        duration: int | None
        resolution: str | None
        aspect_ratio: str | None
        generate_audio: bool | None
        if scoped is not None:
            duration = scoped.duration
            resolution = scoped.resolution
            aspect_ratio = scoped.aspect_ratio
            generate_audio = scoped.generate_audio
        else:
            raw_duration = kwargs.get("duration")
            raw_resolution = kwargs.get("resolution")
            duration = raw_duration if isinstance(raw_duration, int) else None
            resolution = raw_resolution if isinstance(raw_resolution, str) else None
            aspect_ratio = None
            generate_audio = None
        call: dict[str, Any] = {
            "model": selected,
            "duration": duration,
            "resolution": resolution,
            "references": references,
        }
        if aspect_ratio is not None:
            call["aspect_ratio"] = aspect_ratio
        if generate_audio is not None:
            call["generate_audio"] = generate_audio
        try:
            import app.infra.job_queue as job_queue

            video = await job_queue.generate_video(self._client, prompt, **call)
        except AssistAIError as exc:
            from app.bot.video_retry import video_failure_reply
            from app.storage.upload_sessions import get_upload_request_context

            ctx = get_upload_request_context()
            user_id = ctx.user_id if ctx is not None else current_request_user()
            chat_id = ctx.chat_id if ctx is not None else user_id
            if chat_id is not None and user_id is not None:
                return _error_json(await video_failure_reply(chat_id, user_id, exc))
            return _error_json(exc.message)
        except Exception as exc:
            logger.exception("generate_video_failed")
            return _error_json(_exception_text(exc))

        bucket = _outbound()
        if bucket is not None:
            source = video.source_url if isinstance(video.source_url, str) else None
            bucket.add(
                OutboundMedia(
                    kind="video",
                    filename=video.filename,
                    mime_type=video.mime_type,
                    data=video.data,
                    url=source,
                )
            )
        sent = 0 if references is None else len(references)
        return json.dumps(
            {
                "status": "success",
                "filename": video.filename,
                "bytes": len(video.data),
                "references": sent,
                "note": (
                    "Видео уже отправляется пользователю в чат. "
                    "Кратко подтверди готовность."
                ),
            },
            ensure_ascii=False,
        )


class TranscribeMediaTool(BaseTool):
    """Распознавание речи из аудио/видео; длинный текст уходит файлом."""

    def __init__(self, client: AssistAIClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "transcribe_media"

    @property
    def description(self) -> str:
        return (
            "Извлечь текст из присланного аудио или видео. "
            "Для видео сначала извлекается звуковая дорожка. "
            "Вызывай, когда пользователь просит расшифровать, распознать речь, "
            "сделать транскрипт или субтитры. "
            "Готовый текст пользователь получает файлом, не вставляй его целиком в ответ."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "description": "Код языка, например ru. Необязательно.",
                },
            },
            "required": [],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> str:
        language = kwargs.get("language")
        lang = (
            language.strip() if isinstance(language, str) and language.strip() else None
        )
        source = _last_user_media("audio", "video")
        from app.storage.upload_sessions import get_upload_request_context

        ctx = get_upload_request_context()
        from_recent = False
        if source is None and ctx is not None:
            source = recent_media(ctx.chat_id, ctx.user_id, "audio", "video")
            from_recent = source is not None
        if source is None:
            return _error_json(
                "Нет аудио или видео во вложении. Попросите пользователя прислать файл."
            )
        if from_recent:
            logger.info(
                "transcribe_recent_media",
                kind=source.kind,
                bytes=len(source.data),
            )
        from app.infra.rate_limiter import rate_limiter

        user_id = current_request_user()
        if user_id is not None and not await rate_limiter.check_media_limit(user_id):
            retry_after = await rate_limiter.get_retry_after(user_id, "media")
            return _error_json(
                f"Слишком много медиа-запросов. Подождите {int(retry_after) or 60} секунд."
            )
        chunks = None
        try:
            chunks = await prepare_audio_for_stt(
                source.data,
                filename=source.filename,
                is_video=source.kind == "video",
            )
            parts: list[str] = []
            import app.infra.job_queue as job_queue

            async for audio_bytes, name in iter_stt_chunk_bytes(chunks):
                recognized = await job_queue.transcribe_audio(
                    self._client,
                    audio_bytes,
                    filename=name,
                    language=lang,
                    billing_user_id=user_id,
                )
                text = recognized.text
                if text:
                    parts.append(text)
            transcript = "\n\n".join(parts).strip()
            if not transcript:
                return _error_json("Речь не распознана.")
            if ctx is not None:
                drop_recent_media(ctx.chat_id, ctx.user_id)

            bucket = _outbound()
            if bucket is not None:
                bucket.add(
                    OutboundMedia(
                        kind="document",
                        filename="transcript.txt",
                        mime_type="text/plain",
                        data=transcript.encode("utf-8"),
                    )
                )
            preview = transcript[:240] + ("…" if len(transcript) > 240 else "")
            return json.dumps(
                {
                    "status": "success",
                    "chars": len(transcript),
                    "chunks": len(chunks),
                    "preview": preview,
                    "note": (
                        "Полный текст отправлен пользователю файлом transcript.txt. "
                        "Не копируй расшифровку в ответ целиком — кратко подтверди."
                    ),
                },
                ensure_ascii=False,
            )
        except MediaProcessingError as exc:
            return _error_json(exc.message)
        except AssistAIError as exc:
            return _error_json(exc.message)
        except Exception as exc:
            logger.exception("transcribe_media_failed")
            return _error_json(_exception_text(exc))
        finally:
            close_stt_chunks(chunks)


class RequestLargeMediaUploadTool(BaseTool):
    """Выдаёт одноразовую ссылку на загрузку большого аудио/видео в S3."""

    def __init__(self, client: AssistAIClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "request_large_media_upload"

    @property
    def description(self) -> str:
        return (
            "Создать одноразовую ссылку для загрузки большого аудио/видео в облако "
            "(когда файл не влезает в обработку или пользователь просит "
            "ссылку на загрузку). После загрузки бот сам скачает файл и сделает "
            "расшифровку. Обязательно отдай пользователю поле upload_url целиком."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "media_kind": {
                    "type": "string",
                    "enum": ["audio", "video", "auto"],
                    "description": "Ожидаемый тип файла. По умолчанию auto.",
                },
                "note": {
                    "type": "string",
                    "description": "Краткий контекст запроса (необязательно).",
                },
            },
            "required": [],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> str:
        from app.media.upload_server import is_upload_feature_ready, public_upload_url
        from app.storage.upload_sessions import get_upload_request_context

        if not is_upload_feature_ready():
            return _error_json(
                "Загрузка больших файлов не настроена "
                "(нужны YC_* ключи бакета и UPLOAD_PUBLIC_BASE_URL)."
            )
        ctx = get_upload_request_context()
        if ctx is None:
            return _error_json(
                "Нет контекста чата для выдачи ссылки. Попросите пользователя "
                "написать сообщение ещё раз."
            )
        media_kind = kwargs.get("media_kind") or "auto"
        if media_kind not in {"audio", "video", "auto"}:
            media_kind = "auto"

        store = getattr(self._client, "upload_session_store", None)
        if store is None:
            return _error_json("Сервис загрузки не инициализирован.")

        session = await store.create(
            chat_id=ctx.chat_id,
            user_id=ctx.user_id,
            purpose="transcribe",
            media_kind=media_kind,
        )
        url = public_upload_url(session.upload_id, session.token)
        if not url:
            return _error_json("UPLOAD_PUBLIC_BASE_URL не задан.")

        return json.dumps(
            {
                "status": "success",
                "upload_url": url,
                "expires_minutes": 60,
                "media_kind": media_kind,
                "note": (
                    "Обязательно отправь пользователю upload_url одной строкой. "
                    "Попроси открыть ссылку, выбрать файл и дождаться «Готово». "
                    "После загрузки бот сам начнёт расшифровку — не вызывай "
                    "transcribe_media, пока файла ещё нет."
                ),
            },
            ensure_ascii=False,
        )


class SynthesizeSpeechTool(BaseTool):
    """Озвучка текста через TTS."""

    def __init__(self, client: AssistAIClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "synthesize_speech"

    @property
    def description(self) -> str:
        return (
            "Озвучить текст голосом (text-to-speech). "
            "Вызывай, когда пользователь просит озвучить, прочитать вслух "
            "или сделать голосовую версию текста."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Текст для озвучки.",
                },
                "voice": {
                    "type": "string",
                    "description": "Голос TTS, например alloy.",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> str:
        text = kwargs.get("text")
        if not isinstance(text, str) or not text.strip():
            return _error_json("Параметр text обязателен.")
        voice = kwargs.get("voice")
        selected_voice = (
            voice.strip() if isinstance(voice, str) and voice.strip() else None
        )
        from app.bot.models import _clip_tts_text

        cleaned = _clip_tts_text(text)
        from app.infra.rate_limiter import rate_limiter

        user_id = current_request_user()
        if user_id is not None and not await rate_limiter.check_media_limit(user_id):
            retry_after = await rate_limiter.get_retry_after(user_id, "media")
            return _error_json(
                f"Слишком много медиа-запросов. Подождите {int(retry_after) or 60} секунд."
            )
        try:
            import app.infra.job_queue as job_queue

            speech: SpeechResult = await job_queue.synthesize_speech(
                self._client,
                cleaned,
                voice=selected_voice,
                billing_user_id=user_id,
            )
            bucket = _outbound()
            if bucket is not None:
                bucket.add(
                    OutboundMedia(
                        kind="audio",
                        filename=speech.filename,
                        mime_type=speech.mime_type,
                        data=speech.audio,
                    )
                )
            return json.dumps(
                {
                    "status": "success",
                    "chars": len(cleaned),
                    "filename": speech.filename,
                    "note": (
                        "Аудио уже отправляется пользователю. "
                        "Кратко подтверди, что озвучка готова."
                    ),
                },
                ensure_ascii=False,
            )
        except AssistAIError as exc:
            return _error_json(exc.message)
        except Exception as exc:
            logger.exception("synthesize_speech_tool_failed")
            return _error_json(_exception_text(exc))


def register_media_tools(client: AssistAIClient) -> None:
    """Регистрирует медиа-инструменты на клиенте."""
    client.register_tool(EditImageTool(client))
    client.register_tool(GenerateVideoTool(client))
    client.register_tool(TranscribeMediaTool(client))
    client.register_tool(SynthesizeSpeechTool(client))
    client.register_tool(RequestLargeMediaUploadTool(client))
