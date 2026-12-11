"""STT / TTS mixin."""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import structlog

from app.llm.errors import AssistAIError
from app.llm.media_call import _T, MediaCallMixin
from app.llm.media_types import SpeechResult, TranscriptionResult, _usage_price
from app.llm.providers import ProviderConfig
from app.llm.transport import (
    _SPEECH_PATH,
    _SPEECH_READ_TIMEOUT,
    _TRANSCRIBE_PATH,
    _TRANSCRIBE_READ_TIMEOUT,
    _provider_label,
    _request_base,
    _response_error_text,
    _ssl_context,
)

logger = structlog.get_logger("AssistAI.media")


def _audio_mime(filename: str) -> str:
    """MIME по расширению аудиофайла для multipart STT."""
    lowered = filename.rsplit(".", 1)[-1].casefold() if "." in filename else ""
    return {
        "ogg": "audio/ogg",
        "oga": "audio/ogg",
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "m4a": "audio/mp4",
        "webm": "audio/webm",
    }.get(lowered, "application/octet-stream")


_TTS_FORMATS: dict[str, tuple[str, str]] = {
    "opus": ("answer.ogg", "audio/ogg"),
    "ogg": ("answer.ogg", "audio/ogg"),
    "mp3": ("answer.mp3", "audio/mpeg"),
    "wav": ("answer.wav", "audio/wav"),
    "aac": ("answer.aac", "audio/aac"),
    "flac": ("answer.flac", "audio/flac"),
    "pcm": ("answer.pcm", "audio/pcm"),
}


def normalize_tts_format(response_format: str | None, *, default: str = "opus") -> str:
    """Return a known TTS format or ``default``."""
    raw = (response_format or default).strip().casefold() or default
    if raw in _TTS_FORMATS:
        return raw
    return default if default in _TTS_FORMATS else "opus"


def _speech_file(response_format: str) -> tuple[str, str]:
    """Имя файла и MIME для ответа TTS."""
    fmt = normalize_tts_format(response_format)
    return _TTS_FORMATS[fmt]


class AudioApiMixin(MediaCallMixin):
    """Миксин STT/TTS для ``AssistAIClient``."""

    async def _audio_with_fallback(
        self,
        attempt: Callable[[ProviderConfig], Awaitable[_T]],
    ) -> _T:
        """Audio у основного провайдера; один fallback только при недоступности."""
        primary, fallback = self._registry.resolve_route("audio")
        return await self._call_with_fallback(primary, fallback, attempt)

    async def _tts_with_fallback(
        self,
        attempt: Callable[[ProviderConfig], Awaitable[_T]],
    ) -> _T:
        """Каталожный TTS у ``TTS_PROVIDER``; запасной хост — маршрут audio."""
        route_primary, route_fallback = self._registry.resolve_route("audio")
        primary = route_primary
        wanted = self.config.tts_provider
        if wanted in {"polza", "proxyapi"}:
            try:
                primary = self._registry.get(wanted)
            except KeyError:
                primary = route_primary
        fallback = route_fallback
        if fallback is not None and fallback.id == primary.id:
            fallback = route_primary if route_primary.id != primary.id else None
        elif fallback is None and route_primary.id != primary.id:
            fallback = route_primary
        return await self._call_with_fallback(primary, fallback, attempt)

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        model: str | None = None,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Распознаёт речь через ``/audio/transcriptions`` (AUDIO_PROVIDER).

        Args:
            audio_bytes: байты аудиофайла.
            filename: имя файла с расширением. Telegram voice обычно OGG/Opus.
            model: модель распознавания. Если None — ``default_transcribe_model``.
            language: язык речи, например ``ru``. Если None — автоопределение.

        Returns:
            Текст и, для Polza, фактическая цена из ``usage.cost_rub``.
            Если речи нет — пустой ``text``.

        Raises:
            ValueError: если ``audio_bytes`` пустой.
            AssistAIError: ошибка HTTP, таймаут, некорректный ответ провайдера.
        """
        if not audio_bytes:
            raise ValueError("audio_bytes не может быть пустым.")
        if self._closed:
            raise AssistAIError("Клиент уже закрыт.")

        selected_model = model or self.config.default_transcribe_model
        form: dict[str, str] = {"model": selected_model}
        if language:
            form["language"] = language
        mime_type = _audio_mime(filename)
        files = {"file": (filename, audio_bytes, mime_type)}
        read_timeout = max(self.config.timeout, _TRANSCRIBE_READ_TIMEOUT)
        timeout = httpx.Timeout(read_timeout, connect=self.config.timeout)
        logger.info(
            "transcribe_audio: модель=%s, байт=%s, язык=%s",
            selected_model,
            len(audio_bytes),
            language or "auto",
        )

        async def attempt(provider: ProviderConfig) -> TranscriptionResult:
            return await self._call_under_breaker(
                provider.id,
                lambda: self._transcribe_provider(
                    provider,
                    form=form,
                    files=files,
                    timeout=timeout,
                    model=selected_model,
                ),
                unavailable=(
                    "⚠️ Сервис распознавания речи временно недоступен. "
                    "Попробуйте через минуту."
                ),
            )

        recognized = await self._audio_with_fallback(attempt)
        logger.info("transcribe_audio: символов=%s", len(recognized.text))
        return recognized

    async def _transcribe_provider(
        self,
        provider: ProviderConfig,
        *,
        form: dict[str, str],
        files: dict[str, tuple[str, bytes, str]],
        timeout: httpx.Timeout,
        model: str,
    ) -> TranscriptionResult:
        label = _provider_label(provider)
        url = f"{_request_base(provider, _TRANSCRIBE_PATH)}/{_TRANSCRIBE_PATH}"
        try:
            # Базовый клиент шлёт Content-Type: application/json. Для multipart
            # нужен отдельный клиент без этого заголовка, иначе boundary пропадёт.
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                verify=_ssl_context(),
                headers={
                    "Authorization": f"Bearer {provider.api_key}",
                    "User-Agent": "AssistAIClient/1.0",
                },
            ) as client:
                response = await client.post(url, data=form, files=files)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = _response_error_text(exc.response)
            logger.error(
                "audio_http_error",
                status_code=exc.response.status_code,
                path=_TRANSCRIBE_PATH,
                provider=provider.id,
                detail=detail,
            )
            raise AssistAIError(
                f"{label} вернул HTTP {exc.response.status_code}: {detail}",
                status_code=exc.response.status_code,
            ) from exc
        except httpx.TimeoutException as exc:
            logger.error("audio_timeout", path=_TRANSCRIBE_PATH, provider=provider.id)
            raise AssistAIError(
                f"Превышено время ожидания ответа {label} ({_TRANSCRIBE_PATH}).",
                error_code="TIMEOUT",
            ) from exc
        except httpx.RequestError as exc:
            logger.error(
                "audio_network_error",
                path=_TRANSCRIBE_PATH,
                provider=provider.id,
                error=str(exc),
            )
            raise AssistAIError(
                f"Сетевая ошибка при обращении к {label}: {exc}",
                error_code="NETWORK_ERROR",
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            logger.error("audio_non_json", path=_TRANSCRIBE_PATH, provider=provider.id)
            raise AssistAIError(f"{label} вернул ответ не в формате JSON.") from exc
        if not isinstance(data, dict):
            raise AssistAIError(f"{label} вернул неожиданный формат ответа.")
        text = data.get("text")
        recognized_text = text.strip() if isinstance(text, str) else ""
        usage = data.get("usage")
        cost_usd, cost_rub, cost_source = _usage_price(
            usage if isinstance(usage, dict) else None,
        )
        return TranscriptionResult(
            text=recognized_text,
            cost_usd=cost_usd,
            cost_rub=cost_rub,
            cost_source=cost_source,
            provider_id=provider.id,
            model=model,
        )

    async def synthesize_speech(
        self,
        text: str,
        model: str | None = None,
        voice: str | None = None,
        response_format: str | None = None,
        role: str | None = None,
    ) -> SpeechResult:
        """Синтезирует речь: SpeechKit или ``/audio/speech`` у ``TTS_PROVIDER``.

        Args:
            text: текст ответа персоны.
            model: TTS-модель (Polza/ProxyAPI).
            voice: голос.
            response_format: формат аудио. По умолчанию opus.
            role: амплуа SpeechKit (игнорируется, если голос его не поддерживает).

        Returns:
            SpeechResult с байтами аудио, filename и mime_type.

        Raises:
            ValueError: пустой текст.
            AssistAIError: ошибка HTTP, таймаут или пустой аудиоответ.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text не может быть пустым.")
        if self._closed:
            raise AssistAIError("Клиент уже закрыт.")

        from app.llm.models_config import resolve_tts_model
        from app.llm.speechkit_tts import is_speechkit_tts_model

        raw_model = model or self.config.default_tts_model
        selected_model = resolve_tts_model(raw_model) or raw_model
        if selected_model != raw_model:
            logger.info("tts_model_aliased", old=raw_model, new=selected_model)

        if is_speechkit_tts_model(selected_model):
            return await self._synthesize_speech_speechkit(text, voice=voice, role=role)

        selected_voice = voice or self.config.default_tts_voice
        selected_format = normalize_tts_format(
            response_format or self.config.default_tts_format
        )
        payload = {
            "model": selected_model,
            "input": text,
            "voice": selected_voice,
            "response_format": selected_format,
        }
        read_timeout = max(self.config.timeout, _SPEECH_READ_TIMEOUT)
        timeout = httpx.Timeout(read_timeout, connect=self.config.timeout)
        logger.info(
            "synthesize_speech: модель=%s, голос=%s, формат=%s, символов=%s",
            selected_model,
            selected_voice,
            selected_format,
            len(text),
        )

        async def attempt(provider: ProviderConfig) -> SpeechResult:
            return await self._call_under_breaker(
                provider.id,
                lambda: self._synthesize_provider(
                    provider,
                    payload=payload,
                    selected_format=selected_format,
                    selected_model=selected_model,
                    timeout=timeout,
                ),
                unavailable=(
                    "⚠️ Сервис озвучки временно недоступен. Попробуйте через минуту."
                ),
            )

        speech = await self._tts_with_fallback(attempt)
        logger.info("synthesize_speech: байт=%s", len(speech.audio))
        return speech

    async def _synthesize_provider(
        self,
        provider: ProviderConfig,
        *,
        payload: dict[str, Any],
        selected_format: str,
        selected_model: str,
        timeout: httpx.Timeout,
    ) -> SpeechResult:
        label = _provider_label(provider)
        url = f"{_request_base(provider, _SPEECH_PATH)}/{_SPEECH_PATH}"
        try:
            response = await self._client_for(provider).post(
                url, json=payload, timeout=timeout
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = _response_error_text(exc.response)
            logger.error(
                "audio_http_error",
                status_code=exc.response.status_code,
                path=_SPEECH_PATH,
                provider=provider.id,
                detail=detail,
            )
            raise AssistAIError(
                f"{label} вернул HTTP {exc.response.status_code}: {detail}",
                status_code=exc.response.status_code,
            ) from exc
        except httpx.TimeoutException as exc:
            logger.error("audio_timeout", path=_SPEECH_PATH, provider=provider.id)
            raise AssistAIError(
                f"Превышено время ожидания ответа {label} ({_SPEECH_PATH}).",
                error_code="TIMEOUT",
            ) from exc
        except httpx.RequestError as exc:
            logger.error(
                "audio_network_error",
                path=_SPEECH_PATH,
                provider=provider.id,
                error=str(exc),
            )
            raise AssistAIError(
                f"Сетевая ошибка при обращении к {label}: {exc}",
                error_code="NETWORK_ERROR",
            ) from exc

        filename, mime_type = _speech_file(selected_format)
        cost_usd: float | None = None
        cost_rub: float | None = None
        cost_source: str | None = None
        if provider.kind == "polza_media":
            try:
                data = response.json()
            except ValueError as exc:
                raise AssistAIError(f"{label} вернул ответ не в формате JSON.") from exc
            if not isinstance(data, dict):
                raise AssistAIError(f"{label} вернул неожиданный формат ответа.")
            raw_audio = data.get("audio")
            if not isinstance(raw_audio, str) or not raw_audio.strip():
                raise AssistAIError(f"{label} вернул пустой аудиоответ.")
            try:
                audio = base64.b64decode(raw_audio, validate=False)
            except Exception as exc:
                raise AssistAIError(
                    f"{label} вернул некорректный base64 аудио."
                ) from exc
            if not audio:
                raise AssistAIError(f"{label} вернул пустой аудиоответ.")
            usage = data.get("usage")
            cost_usd, cost_rub, cost_source = _usage_price(
                usage if isinstance(usage, dict) else None,
            )
            content_type = data.get("contentType")
            if isinstance(content_type, str) and content_type.strip():
                mime_type = content_type.strip()
                if "mpeg" in mime_type or mime_type.endswith("/mp3"):
                    filename = "answer.mp3"
                elif "ogg" in mime_type or "opus" in mime_type:
                    filename = "answer.ogg"
                elif "wav" in mime_type:
                    filename = "answer.wav"
        else:
            audio = response.content
            if not audio:
                raise AssistAIError(f"{label} вернул пустой аудиоответ.")
        return SpeechResult(
            audio=audio,
            filename=filename,
            mime_type=mime_type,
            cost_usd=cost_usd,
            cost_rub=cost_rub,
            cost_source=cost_source,
            provider_id=provider.id,
            model=selected_model,
        )

    async def _synthesize_speech_speechkit(
        self,
        text: str,
        *,
        voice: str | None = None,
        role: str | None = None,
    ) -> SpeechResult:
        """Озвучка через Yandex SpeechKit TTS v3 (OGG Opus)."""
        from app.llm.speechkit_tts import SpeechKitConfig, SpeechKitError, synthesize

        if not self.config.speechkit_api_key:
            raise AssistAIError(
                "Выбрана модель Yandex SpeechKit, но YC_SPEECHKIT_API_KEY не задан."
            )
        sk_config = SpeechKitConfig(
            api_key=self.config.speechkit_api_key,
            folder_id=self.config.speechkit_folder_id,
            voice=self.config.default_tts_voice,
            role=self.config.speechkit_role,
            speed=self.config.speechkit_speed,
            url=self.config.speechkit_url,
        )
        read_timeout = max(self.config.timeout, _SPEECH_READ_TIMEOUT)

        async def call() -> bytes:
            try:
                return await synthesize(
                    text,
                    config=sk_config,
                    voice=voice,
                    role=role,
                    http=self._http,
                    timeout=read_timeout,
                )
            except SpeechKitError as exc:
                cause = exc.__cause__
                error_code = None
                if isinstance(cause, httpx.TimeoutException):
                    error_code = "TIMEOUT"
                elif isinstance(cause, httpx.RequestError) and not isinstance(
                    cause, httpx.HTTPStatusError
                ):
                    error_code = "NETWORK_ERROR"
                raise AssistAIError(
                    exc.message,
                    status_code=exc.status_code,
                    error_code=error_code,
                ) from exc

        audio = await self._call_under_breaker(
            "speechkit",
            call,
            unavailable=(
                "⚠️ Сервис озвучки временно недоступен. Попробуйте через минуту."
            ),
        )
        filename, mime_type = _speech_file("opus")
        logger.info("synthesize_speech speechkit: байт=%s", len(audio))
        return SpeechResult(audio=audio, filename=filename, mime_type=mime_type)
