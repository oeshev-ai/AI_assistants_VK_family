"""Инструмент generate_image для текстовой модели."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import structlog

from app.llm.errors import AssistAIError
from app.llm.image_scope import (
    _REQUEST_IMAGE_BACKGROUND,
    _REQUEST_IMAGE_MODEL,
    _REQUEST_IMAGE_SIZE,
    _REQUEST_IMAGES,
    _get_generation_ids,
    _user_photo_count,
    current_image_as_file,
)
from app.llm.image_sizing import image_model_family
from app.llm.tooling import BaseTool, _error_json, _exception_text

logger = structlog.get_logger("AssistAI.image")

if TYPE_CHECKING:
    from app.llm.assist_ai import AssistAIClient


class GenerateImageTool(BaseTool):
    """Генерация изображения через ``AssistAIClient.generate_image``.

    Модель вызывает инструмент, когда пользователь просит картинку.
    Клиент передаётся снаружи: HTTP и выбор модели по умолчанию остаются в нём.
    """

    def __init__(self, client: AssistAIClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "generate_image"

    @property
    def description(self) -> str:
        return (
            "Сгенерировать изображение по текстовому описанию. "
            "Вызывай, когда пользователь просит нарисовать, сгенерировать или "
            "создать изображение, картинку, схему или иллюстрацию. "
            "Не отвечай, что не умеешь рисовать: используй этот инструмент. "
            "Если модель генерации не указана, берётся модель по умолчанию клиента."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "Детальное описание изображения на русском или английском."
                    ),
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Модель генерации, например openai/gpt-image-2.6-flare. "
                        "Необязательно."
                    ),
                },
                "size": {
                    "type": "string",
                    "description": (
                        "Не передавай. Размер берётся из настроек персоны. "
                        "Аргумент используется только если в настройках размера нет."
                    ),
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> str:
        """Генерирует картинку и возвращает короткий JSON для текстовой модели.

        Сами URL и base64 складываются в ``ImageModelScope`` и в ответ модели
        не попадают: иначе следующий запрос превышает лимит контекста.
        Ошибки аргументов и ProxyAPI становятся ``{"error": "..."}``.
        """
        prompt = kwargs.get("prompt")
        model = kwargs.get("model")
        raw_size = kwargs.get("size")
        if not isinstance(prompt, str) or not prompt.strip():
            return _error_json(
                "Параметр prompt обязателен и должен быть непустой строкой."
            )
        if model is not None and not isinstance(model, str):
            return _error_json("Параметр model должен быть строкой.")
        scoped = _REQUEST_IMAGE_SIZE.get()
        if isinstance(scoped, str) and scoped.strip():
            size = scoped.strip()
        elif raw_size is None:
            size = "1024x1024"
        elif not isinstance(raw_size, str) or not raw_size.strip():
            return _error_json("Параметр size должен быть строкой, например 1024x1024.")
        else:
            size = raw_size.strip()
        selected_model = (
            model.strip() if isinstance(model, str) and model.strip() else None
        )
        if selected_model is None:
            selected_model = _REQUEST_IMAGE_MODEL.get()
        background = _REQUEST_IMAGE_BACKGROUND.get()
        if (
            selected_model is not None
            and image_model_family(selected_model) != "openai"
        ):
            background = None
        used_model = selected_model or self._client.config.default_image_model
        from app.infra.image_gate import image_user_slot
        from app.infra.rate_limiter import rate_limiter
        from app.infra.request_user import current_request_user

        user_id = current_request_user()
        if user_id is not None and not await rate_limiter.consume_image_bucket(
            user_id, "image_generate"
        ):
            retry_after = await rate_limiter.get_retry_after(user_id, "image_generate")
            return _error_json(
                "Слишком много запросов картинок. "
                f"Подождите {int(retry_after) or 60} секунд."
            )
        try:
            import app.infra.job_queue as job_queue

            async with image_user_slot(user_id):
                images = await job_queue.generate_image(
                    self._client,
                    prompt.strip(),
                    selected_model,
                    size.strip(),
                    background=background,
                )
        except AssistAIError as exc:
            logger.error("generate_image: %s", exc.message)
            from app.bot.image_retry import image_failure_reply
            from app.infra.request_user import current_request_user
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
            logger.error("generate_image: %s", exc)
            return _error_json(_exception_text(exc))
        except Exception as exc:
            logger.exception("generate_image: непредвиденная ошибка")
            return _error_json(_exception_text(exc))

        generation_ids = _get_generation_ids()
        packed = []
        for index, image in enumerate(images):
            item = {
                "type": "url"
                if image.startswith(("http://", "https://"))
                else "base64",
                "value": image,
                "model": used_model,
            }
            if index < len(generation_ids):
                generation_id = generation_ids[index]
                if isinstance(generation_id, str) and generation_id:
                    item["generation_id"] = generation_id
            packed.append(item)
        bucket = _REQUEST_IMAGES.get()
        reference_indexes: list[int] = []
        if bucket is None:
            logger.warning(
                "generate_image: нет ImageModelScope, картинки некому отдать в чат"
            )
        else:
            prior = sum(
                1
                for item in bucket
                if item.get("type") in {"url", "base64"} and item.get("value")
            )
            start = _user_photo_count() + prior
            reference_indexes = list(range(start, start + len(packed)))
            bucket.extend(packed)
        logger.info("generate_image: получено изображений=%s", len(packed))
        payload: dict[str, Any] = {
            "status": "success",
            "image_count": len(packed),
            "images": [{"type": item["type"]} for item in packed],
            "prompt": prompt.strip(),
            "note": (
                "Изображение уже передаётся пользователю в чат. "
                "Если это референс для ролика, передай reference_indexes "
                "в generate_video. Не вставляй base64 и не вызывай инструмент "
                "повторно. Кратко подтверди, что картинка готова."
            ),
        }
        if reference_indexes:
            payload["reference_indexes"] = reference_indexes
        return json.dumps(payload, ensure_ascii=False)
