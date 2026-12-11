"""Общий fallback/breaker для video и audio mixin."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TypeVar

import structlog

from app.infra.circuit_breaker import CircuitBreakerError, get_breaker
from app.llm.errors import AssistAIError, counts_toward_circuit, fallback_reason
from app.llm.providers import ProviderConfig
from app.llm.transport import ProviderTransportMixin

_T = TypeVar("_T")

logger = structlog.get_logger("AssistAI.media")


class MediaCallMixin(ProviderTransportMixin):
    """Circuit breaker и один fallback-хост."""

    async def _call_under_breaker(
        self,
        provider_id: str,
        call: Callable[[], Awaitable[_T]],
        *,
        unavailable: str,
    ) -> _T:
        """Один вызов провайдера под его circuit breaker.

        4xx и 429 breaker не открывают. Уже открытый контур даёт
        ``CIRCUIT_OPEN`` без HTTP, и fallback может уйти на другой хост.
        """
        breaker = get_breaker(provider_id)
        try:
            async with breaker.attempt() as probe:
                try:
                    result = await call()
                except AssistAIError as exc:
                    if counts_toward_circuit(exc):
                        await probe.failure(exc)
                    raise
                await probe.success()
                return result
        except CircuitBreakerError as exc:
            raise AssistAIError(unavailable, error_code="CIRCUIT_OPEN") from exc

    async def _call_with_fallback(
        self,
        primary: ProviderConfig,
        fallback: ProviderConfig | None,
        attempt: Callable[[ProviderConfig], Awaitable[_T]],
    ) -> _T:
        """Один вызов у primary и, если хост недоступен, один у fallback."""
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
