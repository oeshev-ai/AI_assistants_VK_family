"""Генерация и редактирование изображений.

Реализация: ``image_scope``, ``image_sizing``, ``image_tool``; mixin ниже.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import structlog

from app.infra.circuit_breaker import CircuitBreakerError, get_breaker
from app.infra.request_user import current_request_user
from app.infra.security import security
from app.llm import polza_media
from app.llm.errors import (
    AssistAIError,
    counts_toward_circuit,
    fallback_reason,
    is_rate_limited,
)
from app.llm.image_scope import (
    IMAGE_BACKGROUNDS,
    ImageModelScope,
    _get_generation_ids,
    _set_generation_ids,
    current_image_as_file,
    generated_image_records,
    note_generation_id,
)
from app.llm.image_sizing import (
    _OPENAI_SIZE_ALIASES,
    ImageModelFamily,
    _image_generation_body,
    _image_params_rejected,
    _image_records,
    _without_image_params,
    image_model_family,
    openai_background,
)
from app.llm.image_tool import GenerateImageTool
from app.llm.providers import ProviderConfig
from app.llm.retry import MAX_RETRY_AFTER_SECONDS as _MAX_RETRY_AFTER_SECONDS
from app.llm.retry import RATE_LIMIT_RETRIES as _RATE_LIMIT_RETRIES
from app.llm.retry import sleep as _sleep
from app.llm.transport import (
    _IMAGE_READ_TIMEOUT,
    _IMAGES_EDIT_PATH,
    _IMAGES_PATH,
    ProviderTransportMixin,
    _provider_label,
    _response_error_text,
    _retry_after_seconds,
    _ssl_context,
)

logger = structlog.get_logger("AssistAI.image")

__all__ = [
    "IMAGE_BACKGROUNDS",
    "GenerateImageTool",
    "ImageModelFamily",
    "ImageModelScope",
    "ImageOpsMixin",
    "_get_generation_ids",
    "_image_generation_body",
    "_set_generation_ids",
    "current_image_as_file",
    "generated_image_records",
    "image_model_family",
    "max_edit_images",
    "note_generation_id",
    "openai_background",
    "prepare_edit_files",
    "supports_multi_image",
]


def supports_multi_image(model_id: str, provider: ProviderConfig | None = None) -> bool:
    """True, если edits принимает несколько файлов.

    По карточкам каталога несколько ``image`` принимает семейство OpenAI
    (``openai/gpt-image-*``). Остальные семейства и неизвестные id — одно фото.
    На Polza (``/v1/media``) контракт проверен только для этого же семейства;
    лимит ``images`` — ``POLZA_MAX_REFERENCE_IMAGES`` (см. ``max_edit_images``).
    ``provider=None`` и ProxyAPI — прежнее поведение.
    """
    cleaned = model_id.strip()
    if not cleaned.casefold().startswith("openai/"):
        return False
    return image_model_family(cleaned) == "openai"


def max_edit_images(provider: ProviderConfig | None = None) -> int | None:
    """Лимит референсов у провайдера. ``None`` — без явного лимита (ProxyAPI)."""
    if provider is not None and provider.kind == "polza_media":
        return polza_media.POLZA_MAX_REFERENCE_IMAGES
    return None


def prepare_edit_files(
    files: list[tuple[bytes, str, str]],
    model_id: str,
    *,
    provider: ProviderConfig | None = None,
) -> list[tuple[bytes, str, str]]:
    """Оставляет файлы по отдельности. Модель без multi-image получает ошибку.

    OpenAI сохраняет исходный порядок (основа первой). Лишний референс не
    отбрасывается молча.
    """
    if len(files) <= 1 or supports_multi_image(model_id, provider):
        limit = max_edit_images(provider)
        if limit is not None and len(files) > limit:
            raise AssistAIError(
                f"Слишком много изображений: максимум {limit}.",
                error_code="BAD_REQUEST",
            )
        return list(files)
    raise AssistAIError(
        f"Модель {model_id} не принимает несколько изображений. "
        "Выберите другую в настройках или опишите словами, что взять со второго фото."
    )


class ImageOpsMixin(ProviderTransportMixin):
    """Миксин generate/edit image для ``AssistAIClient``."""

    def _resolve_edit_size(self, explicit: str | None, first_bytes: bytes) -> str:
        """Размер правки: явный аргумент важнее режима конфига."""
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        mode = self.config.image_edit_size_mode
        if mode == "fixed":
            return "1024x1024"
        if mode == "auto":
            return "auto"
        from app.media.media_utils import fit_image_size, source_image_size

        try:
            width, height = source_image_size(first_bytes)
        except Exception:
            logger.warning("edit_size_unreadable")
            return "auto"
        return fit_image_size(width, height)

    def _downscale_edit_input(self, data: bytes, mime: str) -> tuple[bytes, str]:
        """Даунскейл байтов правки. Размер запроса считается до этого шага."""
        from app.media.media_utils import downscale_for_edit

        return downscale_for_edit(data, mime, self.config.image_input_max_edge)

    async def _post_image_json(
        self,
        payload: dict[str, Any],
        timeout: httpx.Timeout,
        provider: ProviderConfig | None = None,
    ) -> dict[str, Any]:
        """POST генерации. Один повтор без quality/complexity, если провайдер их отверг."""
        target = provider or self._endpoint("image")
        try:
            return await self._post_json(
                _IMAGES_PATH, payload, timeout=timeout, provider=target
            )
        except AssistAIError as exc:
            if not _image_params_rejected(exc, payload):
                raise
            logger.warning(
                "image_params_rejected",
                model=payload.get("model"),
                status_code=exc.status_code,
            )
            return await self._post_json(
                _IMAGES_PATH,
                _without_image_params(payload),
                timeout=timeout,
                provider=target,
            )

    async def _post_image_edit(
        self,
        form: dict[str, str],
        files: dict[str, tuple[str, bytes, str]]
        | list[tuple[str, tuple[str, bytes, str]]],
        provider: ProviderConfig | None = None,
    ) -> dict[str, Any]:
        """Multipart ``/images/edits`` с одним повтором без quality/complexity."""
        target = provider or self._endpoint("image")
        try:
            return await self._post_edit_once(form, files, target)
        except AssistAIError as exc:
            if not _image_params_rejected(exc, form):
                raise
            logger.warning(
                "image_params_rejected",
                model=form.get("model"),
                status_code=exc.status_code,
            )
            return await self._post_edit_once(
                _without_image_params(form), files, target
            )

    async def _post_edit_once(
        self,
        form: dict[str, str],
        files: dict[str, tuple[str, bytes, str]]
        | list[tuple[str, tuple[str, bytes, str]]],
        provider: ProviderConfig | None = None,
    ) -> dict[str, Any]:
        target = provider or self._endpoint("image")
        label = _provider_label(target)
        url = f"{target.base_url.rstrip('/')}/{_IMAGES_EDIT_PATH}"
        read_timeout = max(self.config.timeout, _IMAGE_READ_TIMEOUT)
        timeout = httpx.Timeout(read_timeout, connect=self.config.timeout)
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                verify=_ssl_context(),
                headers={
                    "Authorization": f"Bearer {target.api_key}",
                    "User-Agent": "AssistAIClient/1.0",
                },
            ) as client:
                response = await client.post(url, data=form, files=files)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = _response_error_text(exc.response)
            raise AssistAIError(
                f"{label} вернул HTTP {exc.response.status_code}: {detail}",
                status_code=exc.response.status_code,
                retry_after=_retry_after_seconds(exc.response),
            ) from exc
        except httpx.TimeoutException as exc:
            raise AssistAIError(
                f"Превышено время ожидания ответа {label} ({_IMAGES_EDIT_PATH}).",
                error_code="TIMEOUT",
            ) from exc
        except httpx.RequestError as exc:
            raise AssistAIError(
                f"Сетевая ошибка при обращении к {label}: {exc}",
                error_code="NETWORK_ERROR",
            ) from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise AssistAIError(f"{label} вернул ответ не в формате JSON.") from exc
        if not isinstance(data, dict):
            raise AssistAIError(f"{label} вернул неожиданный формат ответа.")
        return data

    async def _polza_image(
        self,
        provider: ProviderConfig,
        *,
        model: str,
        prompt: str,
        size: str,
        images: list[bytes] | None = None,
        background: str | None = None,
    ) -> dict[str, Any]:
        """Генерация или правка через Polza ``/v1/media`` под breaker провайдера."""
        breaker = get_breaker(provider.id)
        try:
            async with breaker.attempt() as probe:
                fields = polza_media.polza_request_fields(
                    model, size, quality=self.config.image_quality
                )
                if fields.get("unsupported"):
                    raise AssistAIError(
                        "Сервис генерации изображений временно недоступен. "
                        "Попробуйте позже.",
                        error_code="SERVICE_UNAVAILABLE",
                    )
                read_timeout = max(self.config.timeout, _IMAGE_READ_TIMEOUT)
                timeout = httpx.Timeout(read_timeout, connect=self.config.timeout)
                try:
                    result = await polza_media.generate(
                        self._client_for(provider),
                        provider,
                        model=str(fields.get("model") or model),
                        prompt=prompt,
                        aspect_ratio=fields.get("aspect_ratio"),
                        size=fields.get("size"),
                        image_resolution=fields.get("image_resolution"),
                        quality=fields.get("quality"),
                        output_format=fields.get("output_format"),
                        images=images,
                        background=background,
                        user=polza_media.hash_user_id(current_request_user()),
                        pin_upstream=bool(fields.get("pin_upstream", True)),
                        send_max_price=bool(fields.get("send_max_price", True)),
                        poll_interval=self.config.polza_poll_interval,
                        total_wait=self.config.polza_total_wait,
                        timeout=timeout,
                    )
                except AssistAIError as exc:
                    # Только недоступность считается сбоем breaker-а; 4xx и 429 — нет.
                    if counts_toward_circuit(exc):
                        await probe.failure(exc)
                    raise
                await probe.success()
                return result.as_images_response()
        except CircuitBreakerError as exc:
            raise AssistAIError(
                "⚠️ Сервис генерации изображений временно недоступен. "
                "Попробуйте через минуту.",
                error_code="CIRCUIT_OPEN",
            ) from exc

    async def _attempt_image(
        self,
        provider: ProviderConfig,
        attempt: Callable[[ProviderConfig], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Один провайдер: до двух повторов на 429 (``Retry-After`` или 1/2 с)."""
        retries = 0
        while True:
            try:
                return await attempt(provider)
            except AssistAIError as exc:
                if not is_rate_limited(exc) or retries >= _RATE_LIMIT_RETRIES:
                    raise
                delay = (
                    exc.retry_after
                    if exc.retry_after is not None
                    else float(2**retries)
                )
                delay = min(max(delay, 0.0), _MAX_RETRY_AFTER_SECONDS)
                retries += 1
                logger.warning(
                    "provider_rate_limited",
                    provider=provider.id,
                    retry=retries,
                    delay=delay,
                )
                await _sleep(delay)

    async def _image_with_fallback(
        self,
        attempt: Callable[[ProviderConfig], Awaitable[dict[str, Any]]],
    ) -> tuple[dict[str, Any], ProviderConfig]:
        """Картинка у основного провайдера; один fallback только при недоступности.

        TIMEOUT/NETWORK без ``job_committed`` на fallback не уходят: sync-запрос
        мог уже создаться у провайдера.
        """
        primary, fallback = self._registry.resolve_route("image")
        try:
            return await self._attempt_image(primary, attempt), primary
        except AssistAIError as exc:
            reason = fallback_reason(exc, paid_side_effect=True)
            if reason == "insufficient_balance":
                logger.error("provider_balance_exhausted", provider=primary.id)
            if fallback is None or reason is None:
                raise
            logger.warning(
                "provider_fallback",
                **{"from": primary.id, "to": fallback.id, "reason": reason},
            )
            return await self._attempt_image(fallback, attempt), fallback

    async def generate_image(
        self,
        prompt: str,
        model: str | None = None,
        size: str = "1024x1024",
        background: str | None = None,
    ) -> list[str]:
        """Генерирует изображение и возвращает URL или строки base64.

        Запрос уходит основному провайдеру картинок: ProxyAPI
        ``{base_url}/images/generations`` или Polza ``/v1/media``
        (``IMAGE_PROVIDER``). Если элемент ответа
        содержит ``url``, в список попадает он. Иначе, при наличии ``b64_json``,
        возвращается сама строка base64 без префикса data-URL.

        Таймаут чтения для этого запроса не короче 180 секунд: картинка
        готовится дольше текстового ответа. Таймаут соединения остаётся
        ``config.timeout``. Остальные запросы клиента ограничены им целиком.

        Args:
            prompt: Текстовое описание изображения.
            model: Модель генерации. По умолчанию ``default_image_model``.
            size: Размер в формате семейства модели (пиксели, ярус или ``w:h``).
                Преобразование в поля запроса делает ``_image_generation_body``.

        Returns:
            Список URL или base64-строк, по одному элементу на картинку.

        Raises:
            ValueError: Пустой prompt или size.
            AssistAIError: Ошибка HTTP или ответ без изображения.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt не может быть пустым.")
        if not isinstance(size, str) or not size.strip():
            raise ValueError("size не может быть пустым.")
        if not security.validate_prompt_length(prompt):
            raise ValueError("Prompt слишком длинный")
        sanitized_prompt = security.sanitize_prompt(prompt)
        selected_model = model or self.config.default_image_model
        resolved_background = openai_background(selected_model, background, edit=False)
        payload = _image_generation_body(
            selected_model,
            sanitized_prompt,
            size.strip(),
            quality=self.config.image_quality,
            background=resolved_background,
        )
        read_timeout = max(self.config.timeout, _IMAGE_READ_TIMEOUT)
        timeout = httpx.Timeout(read_timeout, connect=self.config.timeout)
        size_label = (
            payload.get("size")
            or payload.get("size_preset")
            or payload.get("aspect_ratio")
            or size.strip()
        )
        logger.info(
            "generate_image",
            model=selected_model,
            size=size_label,
            background=resolved_background,
            prompt_chars=len(sanitized_prompt),
        )
        polza_size = size.strip()
        if image_model_family(selected_model) == "openai":
            polza_size = _OPENAI_SIZE_ALIASES.get(polza_size, polza_size)

        async def attempt(provider: ProviderConfig) -> dict[str, Any]:
            if provider.kind == "polza_media":
                return await self._polza_image(
                    provider,
                    model=selected_model,
                    prompt=sanitized_prompt,
                    size=polza_size,
                    background=resolved_background,
                )
            return await self._post_image_json(
                payload, timeout=timeout, provider=provider
            )

        data, used = await self._image_with_fallback(attempt)

        records = _image_records(data)
        _set_generation_ids([record.get("generation_id") for record in records])
        images = [record["value"] for record in records]

        if not images:
            logger.error("generate_image: в ответе нет url и b64_json")
            raise AssistAIError(
                f"{_provider_label(used)} не вернул изображение.",
                job_committed=True,
                pending_provider=used.id,
            )

        logger.info("generate_image: получено изображений: %s", len(images))
        return images

    async def edit_image(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        filename: str = "image.png",
        mime_type: str = "image/png",
        model: str | None = None,
    ) -> list[str]:
        """Редактирует изображение через ``/images/edits`` (multipart) или Polza media."""
        if not image_bytes:
            raise ValueError("image_bytes не может быть пустым.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt не может быть пустым.")
        if not security.validate_prompt_length(prompt):
            raise ValueError("Prompt слишком длинный")
        if self._closed:
            raise AssistAIError("Клиент уже закрыт.")

        selected_model = model or self.config.default_image_edit_model
        edit_size = await asyncio.to_thread(self._resolve_edit_size, None, image_bytes)
        image_bytes, mime_type = await asyncio.to_thread(
            self._downscale_edit_input, image_bytes, mime_type
        )
        sanitized = security.sanitize_prompt(prompt.strip())
        edit_background = openai_background(selected_model, None, edit=True)
        body = _image_generation_body(
            selected_model,
            sanitized,
            edit_size,
            quality=self.config.image_quality,
            background=edit_background,
        )
        form = {key: str(value) for key, value in body.items() if key != "n"}
        files = {
            "image": (
                filename,
                image_bytes,
                mime_type or "application/octet-stream",
            )
        }
        logger.info(
            "edit_image",
            model=selected_model,
            bytes=len(image_bytes),
            prompt_chars=len(sanitized),
        )
        polza_size = _OPENAI_SIZE_ALIASES.get(edit_size, edit_size)

        async def attempt(provider: ProviderConfig) -> dict[str, Any]:
            if provider.kind == "polza_media":
                return await self._polza_image(
                    provider,
                    model=selected_model,
                    prompt=sanitized,
                    size=polza_size,
                    images=[image_bytes],
                    background=edit_background,
                )
            return await self._post_image_edit(form, files, provider)

        data, used = await self._image_with_fallback(attempt)

        records = _image_records(data)
        _set_generation_ids([record.get("generation_id") for record in records])
        images = [record["value"] for record in records]
        if not images:
            raise AssistAIError(
                f"{_provider_label(used)} не вернул отредактированное изображение.",
                job_committed=True,
                pending_provider=used.id,
            )
        return images

    async def edit_images(
        self,
        files: list[tuple[bytes, str, str]],
        prompt: str,
        *,
        model: str | None = None,
        labels: list[str] | None = None,
        size: str | None = None,
    ) -> list[str]:
        """Правит несколько фото через multipart ``/images/edits`` или Polza media.

        Первый файл — основа. Поле формы — ``image[]``. Размер уходит в полях
        семейства модели, как у ``generate_image``.
        """
        if not files:
            raise ValueError("files не может быть пустым.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt не может быть пустым.")
        if not security.validate_prompt_length(prompt):
            raise ValueError("Prompt слишком длинный")
        if self._closed:
            raise AssistAIError("Клиент уже закрыт.")

        selected_model = model or self.config.default_image_edit_model
        edit_size = await asyncio.to_thread(self._resolve_edit_size, size, files[0][0])
        scaled: list[tuple[bytes, str, str]] = []
        for raw, name, mime in files:
            scaled_data, scaled_mime = await asyncio.to_thread(
                self._downscale_edit_input, raw, mime
            )
            scaled.append((scaled_data, name, scaled_mime))
        polza_size = _OPENAI_SIZE_ALIASES.get(edit_size, edit_size)
        edit_background = openai_background(selected_model, None, edit=True)

        async def attempt(provider: ProviderConfig) -> dict[str, Any]:
            # Лимит числа файлов зависит от провайдера, поэтому готовим их здесь.
            prepared = prepare_edit_files(scaled, selected_model, provider=provider)
            sanitized = security.sanitize_prompt(prompt.strip())
            if labels:
                numbered = ", ".join(labels)
                sanitized = f"{sanitized}\nImage order: {numbered}."
            logger.info(
                "edit_image",
                model=selected_model,
                files=len(prepared),
                prompt_chars=len(sanitized),
                provider=provider.id,
            )
            if provider.kind == "polza_media":
                return await self._polza_image(
                    provider,
                    model=selected_model,
                    prompt=sanitized,
                    size=polza_size,
                    images=[data for data, _name, _mime in prepared],
                    background=edit_background,
                )
            body = _image_generation_body(
                selected_model,
                sanitized,
                edit_size,
                quality=self.config.image_quality,
                background=edit_background,
            )
            form = {key: str(value) for key, value in body.items() if key not in {"n"}}
            multipart = [
                ("image[]", (name, data, mime or "application/octet-stream"))
                for data, name, mime in prepared
            ]
            return await self._post_image_edit(form, multipart, provider)

        payload, used = await self._image_with_fallback(attempt)
        records = _image_records(payload)
        _set_generation_ids([record.get("generation_id") for record in records])
        images = [record["value"] for record in records]
        if not images:
            raise AssistAIError(
                f"{_provider_label(used)} не вернул отредактированное изображение.",
                job_committed=True,
                pending_provider=used.id,
            )
        return images
