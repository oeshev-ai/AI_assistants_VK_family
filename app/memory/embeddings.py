"""Эмбеддинги Polza для памяти. Другая модель и ProxyAPI не подставляются.

Векторы разных моделей несравнимы, поэтому повтор — только тот же id модели.
На 429 память ждёт дольше, чем генерация картинок: лимит провайдера часто
держит дольше двух секунд. ``dimensions`` не отправляем:
у ``baai/bge-m3`` размер фиксирован миграцией.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import structlog

from app.infra.settings import get_settings
from app.llm import retry
from app.llm.assist_ai import AssistAIClient
from app.llm.errors import AssistAIError, is_rate_limited
from app.llm.providers import ProviderConfig

logger = structlog.get_logger("memory.embeddings")

# Потолок input у Polza. Длиннее одного запроса провайдер не принимает:
# ``embed`` режет сам, ``_embed_chunk`` — нет.
_BATCH = 32
# ``POLZA_BASE_URL`` уже заканчивается на ``/api``, как у ``/v1/media``.
_PATH = "v1/embeddings"
# Пять повторов: 5, 10, 20, 40 и 60 с. Картинки остаются на двух коротких.
_RATE_LIMIT_RETRIES = 5
_RATE_LIMIT_BASE_SECONDS = 5.0


class MemoryEmbeddings:
    """Один клиент Polza."""

    def __init__(self, assistant: AssistAIClient) -> None:
        self._assistant = assistant

    async def embed(
        self,
        texts: Sequence[str],
        *,
        user_id: int | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        """Векторы в порядке текстов.

        Список длиннее ``_BATCH`` уходит несколькими запросами. Сейчас
        снаружи один текст (поиск, явная запись) или короткие факты
        экстрактора. Новый пакет передавайте сюда, не в ``_embed_chunk``:
        тот шлёт ``input`` как есть и на батче больше 32 получит ошибку.
        """
        if not texts:
            return ()
        settings = get_settings()
        model = settings.memory_embedding_model
        dim = settings.memory_embedding_dim
        provider = _polza(self._assistant)
        vectors: list[tuple[float, ...]] = []
        for offset in range(0, len(texts), _BATCH):
            chunk = texts[offset : offset + _BATCH]
            vectors.extend(
                await self._embed_chunk(
                    provider,
                    chunk,
                    model=model,
                    dim=dim,
                    user_id=user_id,
                )
            )
        return tuple(vectors)

    async def _embed_chunk(
        self,
        provider: ProviderConfig,
        texts: Sequence[str],
        *,
        model: str,
        dim: int,
        user_id: int | None,
    ) -> tuple[tuple[float, ...], ...]:
        payload = _payload(provider, texts, model=model)
        try:
            data = await _post_with_retry(self._assistant, provider, payload)
            vectors = _vectors(data, expected=len(texts), dim=dim)
        except (AssistAIError, ValueError):
            logger.warning("memory_embed_failed", user_id=user_id, model=model)
            raise
        logger.info("memory_embed_ok", count=len(texts), model=model, user_id=user_id)
        return vectors


def _polza(assistant: AssistAIClient) -> ProviderConfig:
    try:
        return assistant.get_provider("polza")
    except KeyError as exc:
        raise AssistAIError("Polza не настроена для эмбеддингов.") from exc


def _payload(
    provider: ProviderConfig,
    texts: Sequence[str],
    *,
    model: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "input": list(texts),
        "encoding_format": "float",
    }
    only = get_settings().memory_embedding_upstream_only
    if only:
        body["provider"] = {
            "only": list(only),
            "allow_fallbacks": bool(provider.allow_upstream_fallbacks),
        }
    return body


def _vectors(
    data: dict[str, Any], expected: int, *, dim: int
) -> tuple[tuple[float, ...], ...]:
    rows = data.get("data")
    if not isinstance(rows, list):
        raise ValueError("guard_embedding_index")
    by_index: dict[int, tuple[float, ...]] = {}
    for item in rows:
        if not isinstance(item, dict) or isinstance(item.get("index"), bool):
            raise ValueError("guard_embedding_index")
        index = item.get("index")
        if not isinstance(index, int):
            raise ValueError("guard_embedding_index")
        by_index[index] = _finite_vector(item.get("embedding"), dim)
    if set(by_index) != set(range(expected)):
        raise ValueError("guard_embedding_index")
    return tuple(by_index[index] for index in range(expected))


def _finite_vector(raw: object, dim: int) -> tuple[float, ...]:
    if not isinstance(raw, list) or len(raw) != dim:
        raise ValueError("guard_embedding_dim")
    numbers: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("guard_embedding_value")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("guard_embedding_value")
        numbers.append(number)
    return tuple(numbers)


async def _post_with_retry(
    assistant: AssistAIClient,
    provider: ProviderConfig,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Тот же модельный id. ProxyAPI и другая модель не вызываются."""
    retries = 0
    while True:
        try:
            data = await assistant.post_json(_PATH, payload, provider=provider)
        except AssistAIError as exc:
            if not is_rate_limited(exc) or retries >= _RATE_LIMIT_RETRIES:
                raise
            delay = (
                exc.retry_after
                if exc.retry_after is not None
                else _RATE_LIMIT_BASE_SECONDS * (2**retries)
            )
            delay = min(max(delay, 0.0), retry.MAX_RETRY_AFTER_SECONDS)
            retries += 1
            logger.warning(
                "memory_embed_rate_limited",
                provider=provider.id,
                retry=retries,
                delay=delay,
            )
            await retry.sleep(delay)
            continue
        if not isinstance(data, dict):
            raise AssistAIError("Polza вернул неожиданный формат эмбеддингов.")
        return data
