"""Video generate / poll / recover mixin."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote, urlparse

import httpx
import structlog

from app.infra.security import security
from app.llm import polza_media
from app.llm.errors import AssistAIError, fallback_reason
from app.llm.media_call import _T, MediaCallMixin
from app.llm.media_cdn import (
    _url_with_pinned_ip,
    download_public_video,
    paid_job_id,
    public_https_image_url,
    resolve_video_resource_url,
)
from app.llm.media_types import (
    _VIDEO_RETRY_PAUSE,
    VIDEO_MAX_REFERENCE_IMAGES,
    VIDEO_REFERENCE_MAX_BYTES,
    VideoReference,
    VideoResult,
    safe_image_mime,
    video_user_error,
)
from app.llm.models_config import resolve_polza_video_model
from app.llm.providers import ProviderConfig
from app.llm.transport import (
    _VIDEO_POLL_INTERVAL,
    _VIDEO_POLL_MAX_SECONDS,
    _VIDEO_READ_TIMEOUT,
    _VIDEOS_PATH,
    _provider_label,
    _ssl_context,
)

logger = structlog.get_logger("AssistAI.media")


def _video_poll_retryable(exc: httpx.HTTPError) -> bool:
    """Сеть, 429 и 5xx не отменяют уже оплаченную задачу."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return True


def checked_video_references(
    references: list[VideoReference] | None,
) -> list[VideoReference]:
    """Проверяет референсы до платного create. Ошибка не открывает fallback."""
    if not references:
        return []
    if len(references) > VIDEO_MAX_REFERENCE_IMAGES:
        raise AssistAIError(
            f"Можно передать не больше {VIDEO_MAX_REFERENCE_IMAGES} референсов.",
            error_code="BAD_REQUEST",
        )
    checked: list[VideoReference] = []
    for ref in references:
        if ref.url:
            url = ref.url.strip()
            if not public_https_image_url(url):
                raise AssistAIError(
                    "Референс-картинка недоступна: нужна публичная https-ссылка.",
                    error_code="BAD_REQUEST",
                )
            checked.append(
                VideoReference(url=url, mime_type=safe_image_mime(ref.mime_type))
            )
            continue
        if not ref.data:
            raise AssistAIError("Референс-картинка пустая.", error_code="BAD_REQUEST")
        if len(ref.data) > VIDEO_REFERENCE_MAX_BYTES:
            raise AssistAIError(
                "Референс-картинка слишком большая для запроса видео.",
                error_code="PAYLOAD_TOO_LARGE",
            )
        checked.append(
            VideoReference(data=ref.data, mime_type=safe_image_mime(ref.mime_type))
        )
    return checked


def polza_reference_images(references: list[VideoReference]) -> list[dict[str, str]]:
    """``input.images`` для Polza Seedance: url или сырой base64."""
    images: list[dict[str, str]] = []
    for ref in references:
        if ref.url:
            images.append({"type": "url", "data": ref.url})
        elif ref.data:
            images.append(
                {
                    "type": "base64",
                    "data": base64.b64encode(ref.data).decode("ascii"),
                }
            )
    return images


def proxy_input_references(references: list[VideoReference]) -> list[dict[str, Any]]:
    """``input_references`` ProxyAPI. Байты уходят data-URI: своего хранилища нет."""
    items: list[dict[str, Any]] = []
    for ref in references:
        if ref.url:
            url = ref.url
        elif ref.data:
            mime = safe_image_mime(ref.mime_type)
            payload = base64.b64encode(ref.data).decode("ascii")
            url = f"data:{mime};base64,{payload}"
        else:
            continue
        items.append({"type": "image_url", "image_url": {"url": url}})
    return items


class VideoApiMixin(MediaCallMixin):
    """Миксин video для ``AssistAIClient``."""

    async def _video_with_fallback(
        self,
        attempt: Callable[[ProviderConfig], Awaitable[_T]],
    ) -> _T:
        """Видео у основного провайдера; один fallback только на create-time сбой.

        После принятия задачи провайдером (``AssistAIError.job_committed``) fallback
        запрещён — иначе вторая платная job на ProxyAPI.
        """
        primary, fallback = self._registry.resolve_route("video")
        try:
            return await attempt(primary)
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
            return await attempt(fallback)

    async def generate_video(
        self,
        prompt: str,
        *,
        model: str | None = None,
        duration: int | None = None,
        resolution: str | None = None,
        aspect_ratio: str | None = None,
        generate_audio: bool | None = None,
        references: list[VideoReference] | None = None,
    ) -> VideoResult:
        """Создаёт видео-задачу, ждёт completion и скачивает mp4."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt не может быть пустым.")
        if self._closed:
            raise AssistAIError("Клиент уже закрыт.")

        catalog_model = model or self.config.default_video_model
        sanitized_prompt = security.sanitize_prompt(prompt.strip())
        create_timeout = httpx.Timeout(
            max(self.config.timeout, _VIDEO_READ_TIMEOUT),
            connect=self.config.timeout,
        )

        checked_refs = checked_video_references(references)

        async def attempt(provider: ProviderConfig) -> VideoResult:
            if provider.kind == "polza_media":
                return await self._generate_video_polza(
                    provider,
                    catalog_model=catalog_model,
                    prompt=sanitized_prompt,
                    duration=duration,
                    resolution=resolution,
                    aspect_ratio=aspect_ratio,
                    generate_audio=generate_audio,
                    references=checked_refs,
                    timeout=create_timeout,
                )
            return await self._generate_video_proxyapi(
                provider,
                catalog_model=catalog_model,
                prompt=sanitized_prompt,
                duration=duration,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                generate_audio=generate_audio,
                references=checked_refs,
                timeout=create_timeout,
            )

        logger.info(
            "generate_video_create",
            model=catalog_model,
            prompt_chars=len(sanitized_prompt),
            references=len(checked_refs),
            aspect_ratio=aspect_ratio,
            duration=duration,
            resolution=resolution,
            generate_audio=generate_audio,
        )
        result = await self._video_with_fallback(attempt)
        logger.info("generate_video_done", bytes=len(result.data))
        return result

    def _video_result(
        self,
        provider: ProviderConfig,
        *,
        data: bytes,
        model: str,
        cost_rub: float | None = None,
        filename: str = "video.mp4",
        mime_type: str = "video/mp4",
        source_url: str | None = None,
    ) -> VideoResult:
        """Собирает ``VideoResult``. Рубли провайдера в доллары не переводим."""
        cost_source = "cost_rub" if cost_rub is not None else None
        return VideoResult(
            data=data,
            filename=filename,
            mime_type=mime_type,
            cost_usd=None,
            cost_rub=cost_rub,
            cost_source=cost_source,
            provider_id=provider.id,
            model=model,
            source_url=source_url,
        )

    async def _generate_video_polza(
        self,
        provider: ProviderConfig,
        *,
        catalog_model: str,
        prompt: str,
        duration: int | None,
        resolution: str | None,
        aspect_ratio: str | None,
        generate_audio: bool | None,
        references: list[VideoReference],
        timeout: httpx.Timeout,
    ) -> VideoResult:
        polza_model = resolve_polza_video_model(catalog_model) or catalog_model
        # Video jobs often exceed the image poll budget; floor at ProxyAPI poll max.
        total_wait = max(float(self.config.polza_total_wait), _VIDEO_POLL_MAX_SECONDS)
        media = await self._call_under_breaker(
            provider.id,
            lambda: polza_media.generate_video(
                self._client_for(provider),
                provider,
                model=polza_model,
                prompt=prompt,
                duration=duration,
                resolution=resolution,
                aspect_ratio=aspect_ratio or "16:9",
                generate_audio=generate_audio,
                images=polza_reference_images(references) or None,
                poll_interval=max(
                    float(self.config.polza_poll_interval), _VIDEO_POLL_INTERVAL
                ),
                total_wait=total_wait,
                timeout=timeout,
            ),
            unavailable=(
                "⚠️ Сервис генерации видео временно недоступен. Попробуйте через минуту."
            ),
        )
        # Media job already completed/billed on Polza — download failures stay put.
        first = media.images[0]
        if first.get("type") == "base64":
            raw = first.get("value") or ""
            try:
                data = base64.b64decode(raw, validate=False)
            except Exception as exc:
                raise AssistAIError(
                    video_user_error("download"),
                    error_code="BAD_GATEWAY",
                    job_committed=True,
                ) from exc
            if not data:
                raise AssistAIError(
                    video_user_error("download"),
                    error_code="BAD_GATEWAY",
                    job_committed=True,
                )
            return self._video_result(
                provider, data=data, model=polza_model, cost_rub=media.cost_rub
            )

        content_url = first.get("value") or ""
        if not content_url:
            raise AssistAIError(
                video_user_error("download"),
                error_code="SERVICE_UNAVAILABLE",
                job_committed=True,
            )
        try:
            data = await download_public_video(
                content_url,
                timeout=httpx.Timeout(45.0, connect=15.0),
                attempts=1,
            )
        except AssistAIError as exc:
            if media.media_id:
                exc.pending_provider = "polza"
                exc.pending_job_id = media.media_id
                exc.pending_kind = "video"
            raise
        return self._video_result(
            provider,
            data=data,
            model=polza_model,
            cost_rub=media.cost_rub,
            source_url=content_url if content_url.startswith("https://") else None,
        )

    async def _generate_video_proxyapi(
        self,
        provider: ProviderConfig,
        *,
        catalog_model: str,
        prompt: str,
        duration: int | None,
        resolution: str | None,
        aspect_ratio: str | None,
        generate_audio: bool | None,
        references: list[VideoReference],
        timeout: httpx.Timeout,
    ) -> VideoResult:
        label = _provider_label(provider)
        payload: dict[str, Any] = {
            "model": catalog_model,
            "prompt": prompt,
        }
        if isinstance(aspect_ratio, str) and aspect_ratio.strip():
            payload["aspect_ratio"] = aspect_ratio.strip()
        if isinstance(duration, int) and duration > 0:
            payload["duration"] = duration
        if isinstance(resolution, str) and resolution.strip():
            payload["resolution"] = resolution.strip()
        if generate_audio is not None:
            payload["generate_audio"] = bool(generate_audio)
        image_refs = proxy_input_references(references)
        if image_refs:
            payload["input_references"] = image_refs

        created = await self._post_json(
            _VIDEOS_PATH, payload, timeout=timeout, provider=provider
        )
        # Create succeeded — poll/download errors must not open another provider.
        job_id: str | None = None
        recoverable = True
        try:
            job_id = created.get("id") if isinstance(created.get("id"), str) else None
            if not job_id:
                raise AssistAIError(
                    f"{label} не вернул id видео-задачи.",
                    error_code="BAD_GATEWAY",
                    job_committed=True,
                )
            status_fallback = f"{provider.base_url.rstrip('/')}/{_VIDEOS_PATH}/{job_id}"
            status_url, status_with_auth, status_pins = resolve_video_resource_url(
                created.get("polling_url")
                if isinstance(created.get("polling_url"), str)
                else None,
                provider_base_url=provider.base_url,
                fallback=status_fallback,
            )
            if not status_url:
                raise AssistAIError(
                    video_user_error("poll"),
                    error_code="BAD_GATEWAY",
                    job_committed=True,
                )

            deadline = time.monotonic() + _VIDEO_POLL_MAX_SECONDS
            status_payload: dict[str, Any] = created
            while time.monotonic() < deadline:
                status = str(status_payload.get("status") or "").casefold()
                if status in {"completed", "succeeded", "success"}:
                    break
                if status in {"failed", "error", "cancelled"}:
                    recoverable = False
                    logger.warning(
                        "generate_video_failed",
                        status=status,
                        job_id=job_id,
                        payload_keys=sorted(status_payload.keys()),
                    )
                    raise AssistAIError(
                        video_user_error("failed"),
                        error_code="INTERNAL_ERROR",
                        job_committed=True,
                    )
                await asyncio.sleep(_VIDEO_POLL_INTERVAL)
                try:
                    response = await self._video_get(
                        provider,
                        status_url,
                        with_auth=status_with_auth,
                        pinned_ips=status_pins,
                        timeout=httpx.Timeout(30.0, connect=self.config.timeout),
                    )
                    response.raise_for_status()
                    body = response.json()
                except httpx.HTTPError as exc:
                    if not _video_poll_retryable(exc):
                        logger.warning(
                            "generate_video_poll_failed",
                            error=str(exc),
                            job_id=job_id,
                        )
                        raise AssistAIError(
                            video_user_error("poll"),
                            error_code="NETWORK_ERROR",
                            job_committed=True,
                        ) from exc
                    logger.warning(
                        "generate_video_poll_retry",
                        error=str(exc),
                        job_id=job_id,
                    )
                    continue
                except ValueError:
                    logger.warning(
                        "generate_video_poll_retry", reason="bad_json", job_id=job_id
                    )
                    continue
                if not isinstance(body, dict):
                    logger.warning(
                        "generate_video_poll_retry", reason="bad_body", job_id=job_id
                    )
                    continue
                status_payload = body
            else:
                raise AssistAIError(
                    video_user_error("poll"),
                    error_code="POLL_TIMEOUT",
                    job_committed=True,
                )

            content_fallback = (
                f"{provider.base_url.rstrip('/')}/{_VIDEOS_PATH}/{job_id}/content"
            )
            content_candidate = None
            unsigned = status_payload.get("unsigned_urls")
            if isinstance(unsigned, list) and unsigned:
                first = unsigned[0]
                if isinstance(first, str):
                    content_candidate = first
            content_url, content_with_auth, content_pins = resolve_video_resource_url(
                content_candidate,
                provider_base_url=provider.base_url,
                fallback=content_fallback,
            )
            if not content_url:
                raise AssistAIError(
                    video_user_error("download"),
                    error_code="BAD_GATEWAY",
                    job_committed=True,
                )
            data = await self._download_video_bytes(
                provider,
                content_url,
                with_auth=content_with_auth,
                pinned_ips=content_pins,
                timeout=timeout,
            )
            if not data:
                raise AssistAIError(
                    f"{label} вернул пустой видеофайл.",
                    error_code="BAD_GATEWAY",
                    job_committed=True,
                )
            return self._video_result(provider, data=data, model=catalog_model)
        except AssistAIError as exc:
            exc.job_committed = True
            if recoverable and job_id:
                exc.pending_provider = provider.id
                exc.pending_job_id = job_id
                exc.pending_kind = "video"
            raise

    async def _download_video_bytes(
        self,
        provider: ProviderConfig,
        url: str,
        *,
        with_auth: bool,
        pinned_ips: tuple[str, ...],
        timeout: httpx.Timeout,
    ) -> bytes:
        """Несколько попыток скачать уже оплаченный ролик."""
        last: httpx.HTTPError | None = None
        for attempt in range(1, 4):
            try:
                response = await self._video_get(
                    provider,
                    url,
                    with_auth=with_auth,
                    pinned_ips=pinned_ips,
                    timeout=timeout,
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                last = exc
                if attempt == 3 or not _video_poll_retryable(exc):
                    logger.warning("generate_video_download_failed", error=str(exc))
                    raise AssistAIError(
                        video_user_error("download"),
                        error_code="NETWORK_ERROR",
                        job_committed=True,
                    ) from exc
                logger.warning(
                    "generate_video_download_retry",
                    attempt=attempt,
                    error=str(exc),
                )
                await asyncio.sleep(_VIDEO_RETRY_PAUSE)
                continue
            data = response.content
            if data:
                return data
        logger.warning(
            "generate_video_download_failed",
            error=str(last) if last else "empty",
        )
        return b""

    async def recover_paid_file(
        self, provider_id: str, job_id: str, *, kind: str
    ) -> bytes:
        """Забирает уже оплаченный файл по id задачи. ``NOT_READY`` — ещё не готов."""
        if provider_id not in {"polza", "proxyapi"} or not paid_job_id(job_id):
            raise AssistAIError(
                video_user_error("failed") if kind == "video" else "Файл не найден.",
                error_code="BAD_REQUEST",
                job_committed=True,
            )
        try:
            provider = self._registry.get(provider_id)
        except KeyError as exc:
            raise AssistAIError(
                video_user_error("failed") if kind == "video" else "Файл не найден.",
                error_code="FAILED",
                job_committed=True,
            ) from exc
        if provider_id == "polza":
            return await self._recover_polza_file(provider, job_id, kind=kind)
        if kind != "video":
            raise AssistAIError(
                "Файл не найден.",
                error_code="FAILED",
                job_committed=True,
            )
        return await self._recover_proxy_video(provider, job_id)

    async def _recover_polza_file(
        self, provider: ProviderConfig, job_id: str, *, kind: str
    ) -> bytes:
        url = f"{provider.base_url.rstrip('/')}/v1/media/{quote(job_id, safe='')}"
        timeout = httpx.Timeout(30.0, connect=15.0)
        try:
            response = await self._client_for(provider).get(url, timeout=timeout)
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AssistAIError(
                video_user_error("poll")
                if kind == "video"
                else "Файл ещё не скачался.",
                error_code="NOT_READY",
                job_committed=True,
            ) from exc
        if not isinstance(body, dict):
            raise AssistAIError(
                video_user_error("poll"),
                error_code="NOT_READY",
                job_committed=True,
            )
        status = str(body.get("status") or "").casefold()
        logger.info("paid_file_status", provider="polza", job_id=job_id, status=status)
        if status in polza_media._PENDING_STATUSES:
            raise AssistAIError(
                video_user_error("poll") if kind == "video" else "Файл ещё не готов.",
                error_code="NOT_READY",
                job_committed=True,
            )
        if status in polza_media._FAILED_STATUSES:
            raise AssistAIError(
                video_user_error("failed")
                if kind == "video"
                else "Картинка не получилась.",
                error_code="FAILED",
                job_committed=True,
            )
        result = polza_media.parse_media_payload(body)
        if not result.images:
            raise AssistAIError(
                video_user_error("download")
                if kind == "video"
                else "Файл ещё не готов.",
                error_code="NOT_READY",
                job_committed=True,
            )
        first = result.images[0]
        if first.get("type") == "base64":
            try:
                data = base64.b64decode(first.get("value") or "", validate=False)
            except Exception as exc:
                raise AssistAIError(
                    video_user_error("download"),
                    error_code="NOT_READY",
                    job_committed=True,
                ) from exc
            if not data:
                raise AssistAIError(
                    video_user_error("download"),
                    error_code="NOT_READY",
                    job_committed=True,
                )
            return data
        content_url = first.get("value") or ""
        return await download_public_video(
            content_url,
            timeout=httpx.Timeout(45.0, connect=15.0),
            attempts=1,
        )

    async def _recover_proxy_video(
        self, provider: ProviderConfig, job_id: str
    ) -> bytes:
        status_url = f"{provider.base_url.rstrip('/')}/{_VIDEOS_PATH}/{job_id}"
        timeout = httpx.Timeout(30.0, connect=15.0)
        try:
            response = await self._video_get(
                provider,
                status_url,
                with_auth=True,
                pinned_ips=(),
                timeout=timeout,
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AssistAIError(
                video_user_error("poll"),
                error_code="NOT_READY",
                job_committed=True,
            ) from exc
        if not isinstance(body, dict):
            raise AssistAIError(
                video_user_error("poll"),
                error_code="NOT_READY",
                job_committed=True,
            )
        status = str(body.get("status") or "").casefold()
        logger.info(
            "paid_file_status", provider=provider.id, job_id=job_id, status=status
        )
        if status in {"failed", "error", "cancelled"}:
            raise AssistAIError(
                video_user_error("failed"),
                error_code="FAILED",
                job_committed=True,
            )
        if status not in {"completed", "succeeded", "success"}:
            raise AssistAIError(
                video_user_error("poll"),
                error_code="NOT_READY",
                job_committed=True,
            )
        content_url = f"{status_url}/content"
        data = await self._download_video_bytes(
            provider,
            content_url,
            with_auth=True,
            pinned_ips=(),
            timeout=httpx.Timeout(45.0, connect=15.0),
        )
        if not data:
            raise AssistAIError(
                video_user_error("download"),
                error_code="NOT_READY",
                job_committed=True,
            )
        return data

    async def _video_get(
        self,
        provider: ProviderConfig,
        url: str,
        *,
        with_auth: bool,
        timeout: httpx.Timeout,
        pinned_ips: tuple[str, ...] = (),
    ) -> httpx.Response:
        """GET video status/content; never send provider Bearer to foreign hosts.

        Foreign CDN fetches connect to a pinned public IP with Host/SNI of the
        original hostname so a DNS rebind after validation cannot redirect TCP.
        """
        if not isinstance(url, str) or not url.strip():
            raise AssistAIError(video_user_error("download"), error_code="BAD_GATEWAY")
        if with_auth:
            return await self._client_for(provider).get(url, timeout=timeout)
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").strip()
        request_url = url
        headers = {"User-Agent": "AssistAIClient/1.0"}
        extensions: dict[str, Any] = {}
        if pinned_ips and hostname:
            request_url = _url_with_pinned_ip(url, pinned_ips[0])
            headers["Host"] = hostname
            extensions["sni_hostname"] = hostname
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            verify=_ssl_context(),
            headers=headers,
        ) as anon:
            return await anon.get(request_url, extensions=extensions or None)
