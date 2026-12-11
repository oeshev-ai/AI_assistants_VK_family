"""Чат-рантайм: Function Calling loops и SSE deltas.

Реализация: ``chat_payload``, ``chat_delta``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import structlog

from app.llm.chat_delta import (
    ChatDelta,
    ChatDeltaKind,
    _assistant_stream_tool_message,
    _tool_delta_text,
    _ToolCallBuilder,
)
from app.llm.chat_payload import (
    _INPUT_TOO_LARGE,
    _LENGTH_MARK,
    _adapt_rejected_stream_payload,
    _apply_generation_options,
    _as_text,
    _attach_chat_tools,
    _gpt6_chat_omit_tools,
    _gpt6_chat_tools_need_reasoning_none,
    _length_mark_suffix,
    _needs_input_retry,
    _needs_max_completion_tokens_retry,
    _needs_stream_options_retry,
    _reasoning_piece,
    _swap_max_tokens_to_completion,
)
from app.llm.errors import AssistAIError, fallback_reason
from app.llm.models_config import resolve_polza_text_model, resolve_text_model
from app.llm.providers import ProviderConfig
from app.llm.tooling import ToolRegistry
from app.llm.transport import _CHAT_PATH, ProviderTransportMixin

logger = structlog.get_logger("AssistAI.chat")

__all__ = [
    "_LENGTH_MARK",
    "ChatDelta",
    "ChatDeltaKind",
    "ChatRuntimeMixin",
    "_ToolCallBuilder",
    "_adapt_rejected_stream_payload",
    "_apply_generation_options",
    "_attach_chat_tools",
    "_gpt6_chat_omit_tools",
    "_gpt6_chat_tools_need_reasoning_none",
    "_length_mark_suffix",
    "_needs_input_retry",
    "_needs_max_completion_tokens_retry",
    "_needs_stream_options_retry",
    "_swap_max_tokens_to_completion",
]


def _note_search_budget(messages: list[dict[str, Any]]) -> None:
    """Запоминает оценку входа перед инструментом. Базу не открывает."""
    from app.infra.settings import get_settings
    from app.llm.context import estimate_tokens
    from app.memory.turn_budget import note_turn_input_tokens

    settings = get_settings()
    note_turn_input_tokens(
        estimate_tokens(messages, chars_per_token=settings.chars_per_token)
    )


class ChatRuntimeMixin(ProviderTransportMixin):
    """Миксин chat_completion / stream_chat для ``AssistAIClient``."""

    _tools: ToolRegistry
    get_tools_schema: Callable[[], list[dict[str, Any]]]

    def _catalog_chat_model(self, model: str | None) -> str:
        """Id модели в каталоге бота (после legacy-алиаса)."""
        selected = resolve_text_model(model or self.config.default_text_model) or (
            model or self.config.default_text_model
        )
        return selected

    def _provider_chat_model(self, catalog_model: str, provider: ProviderConfig) -> str:
        """Id модели под конкретного провайдера (Polza может отличаться)."""
        if provider.id == "polza":
            return resolve_polza_text_model(catalog_model) or catalog_model
        return catalog_model

    async def _chat_post_with_fallback(
        self,
        payload: dict[str, Any],
        *,
        catalog_model: str,
        stick_to: ProviderConfig | None = None,
    ) -> tuple[dict[str, Any], ProviderConfig]:
        """Один chat POST: основной провайдер, при недоступности — один fallback."""
        if stick_to is not None:
            req = dict(payload)
            req["model"] = self._provider_chat_model(catalog_model, stick_to)
            return await self._post_json(_CHAT_PATH, req, provider=stick_to), stick_to

        primary, fallback = self._registry.resolve_route("text")
        last_exc: AssistAIError | None = None
        for provider in (primary,) + ((fallback,) if fallback is not None else ()):
            req = dict(payload)
            req["model"] = self._provider_chat_model(catalog_model, provider)
            try:
                data = await self._post_json(_CHAT_PATH, req, provider=provider)
            except AssistAIError as exc:
                last_exc = exc
                if reason := fallback_reason(exc):
                    if reason == "insufficient_balance":
                        logger.error("provider_balance_exhausted", provider=provider.id)
                    if provider is primary and fallback is not None:
                        logger.warning(
                            "provider_fallback",
                            **{
                                "from": primary.id,
                                "to": fallback.id,
                                "reason": reason,
                            },
                        )
                        continue
                raise
            return data, provider
        if last_exc is None:
            raise RuntimeError("Обход провайдеров закончился без ошибки")
        raise last_exc

    async def _iter_chat_with_fallback(
        self,
        payload: dict[str, Any],
        *,
        catalog_model: str,
        stick_to: ProviderConfig | None = None,
    ) -> AsyncIterator[tuple[dict[str, Any], ProviderConfig]]:
        """SSE chat: основной провайдер; fallback только до первого chunk."""
        if stick_to is not None:
            req = dict(payload)
            req["model"] = self._provider_chat_model(catalog_model, stick_to)
            async for chunk in self._iter_chat_chunks(req, provider=stick_to):
                yield chunk, stick_to
            return

        primary, fallback = self._registry.resolve_route("text")
        providers: tuple[ProviderConfig, ...] = (primary,) + (
            (fallback,) if fallback is not None else ()
        )
        last_exc: AssistAIError | None = None
        for provider in providers:
            req = dict(payload)
            req["model"] = self._provider_chat_model(catalog_model, provider)
            yielded = False
            try:
                async for chunk in self._iter_chat_chunks(req, provider=provider):
                    yielded = True
                    yield chunk, provider
                return
            except AssistAIError as exc:
                last_exc = exc
                if yielded:
                    raise
                reason = fallback_reason(exc)
                if reason is None or provider is not primary or fallback is None:
                    raise
                if reason == "insufficient_balance":
                    logger.error("provider_balance_exhausted", provider=provider.id)
                logger.warning(
                    "provider_fallback",
                    **{"from": primary.id, "to": fallback.id, "reason": reason},
                )
        if last_exc is None:
            raise RuntimeError("Обход провайдеров закончился без ошибки")
        raise last_exc

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        *,
        use_tools: bool = True,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning: dict[str, Any] | None = None,
    ) -> str:
        """Ведёт диалог с моделью и сама выполняет запрошенные инструменты.

        В каждый запрос уходит поле ``tools``. Пока ``finish_reason`` равен
        ``tool_calls``, метод разбирает ``function.arguments`` как JSON-строку,
        вызывает ``execute`` нужного инструмента и добавляет в ``messages``
        ответ персоны и сообщение ``role: "tool"`` с тем же ``tool_call_id``.
        Цикл останавливается на обычном текстовом ответе и возвращает его ``content``.

        Больше ``max_tool_iterations`` кругов не выполняется: это защита от
        модели, которая запрашивает инструменты без остановки. В этом случае
        выбрасывается ``AssistAIError``, уже полученные результаты остаются в ``messages``.

        Args:
            messages: История диалога в формате OpenAI. Метод дополняет её на месте.
            model: Идентификатор модели ProxyAPI. По умолчанию ``default_text_model``.

        Returns:
            Итоговый текст ответа модели.

        Raises:
            ValueError: Список сообщений пуст.
            AssistAIError: Ошибка HTTP, неразборчивый ответ или лимит итераций.
        """
        if not messages:
            raise ValueError("Список messages не может быть пустым.")

        catalog_model = self._catalog_chat_model(model)
        tools = self.get_tools_schema()
        active_provider: ProviderConfig | None = None
        input_anchor = self._input_anchor(messages)

        for iteration in range(1, self.config.max_tool_iterations + 1):
            input_retried = False
            selected_model = self._provider_chat_model(
                catalog_model, active_provider or self._endpoint("text")
            )
            payload: dict[str, Any] = {
                "model": selected_model,
                "messages": messages,
            }
            if use_tools:
                _attach_chat_tools(payload, tools, selected_model)
                if tool_choice is not None:
                    payload["tool_choice"] = tool_choice
            if iteration > 1:
                payload["messages"] = self._messages_for_provider(
                    messages,
                    protect_tail=self._turn_protect_tail(messages, input_anchor),
                    token_limit=None,
                    stage="round",
                    model=catalog_model,
                )
            _apply_generation_options(
                payload,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning=reasoning,
                catalog_model=catalog_model,
            )

            logger.info(
                "chat_completion: модель=%s, итерация=%s/%s, сообщений=%s",
                selected_model,
                iteration,
                self.config.max_tool_iterations,
                len(messages),
            )
            try:
                data, active_provider = await self._chat_post_with_fallback(
                    payload,
                    catalog_model=catalog_model,
                    stick_to=active_provider,
                )
            except AssistAIError as exc:
                if not input_retried and _needs_input_retry(exc):
                    input_retried = True
                    payload["messages"] = self._messages_for_provider(
                        messages,
                        protect_tail=self._turn_protect_tail(messages, input_anchor),
                        token_limit=self._half_input_budget(),
                        stage="reactive",
                        model=catalog_model,
                    )
                    logger.info("chat_input_retry", model=catalog_model)
                    data, active_provider = await self._chat_post_with_fallback(
                        payload,
                        catalog_model=catalog_model,
                        stick_to=active_provider,
                    )
                elif "max_tokens" in payload and _needs_max_completion_tokens_retry(
                    exc
                ):
                    swapped = _swap_max_tokens_to_completion(payload)
                    logger.info(
                        "chat_max_tokens_remapped",
                        model=selected_model,
                        max_completion_tokens=swapped,
                    )
                    data, active_provider = await self._chat_post_with_fallback(
                        payload,
                        catalog_model=catalog_model,
                        stick_to=active_provider,
                    )
                else:
                    raise
            message, finish_reason = self._extract_choice(data)
            raw_tool_calls = message.get("tool_calls") or []
            tool_calls = [
                self._tools.normalize_tool_call(call)
                for call in raw_tool_calls
                if isinstance(call, dict)
            ]

            # Модель иногда прикладывает tool_calls при другом finish_reason.
            # Такой ответ тоже нужно выполнить, иначе вызов потеряется.
            if use_tools and (finish_reason == "tool_calls" or tool_calls):
                if not tool_calls:
                    raise AssistAIError(
                        "Модель вернула finish_reason=tool_calls без списка tool_calls."
                    )
                names = ", ".join(call["function"]["name"] for call in tool_calls)
                logger.info("Модель запросила инструменты: %s", names)
                messages.append(self._tools.assistant_tool_message(message, tool_calls))
                _note_search_budget(messages)
                results = await asyncio.gather(
                    *(self._tools.execute(call) for call in tool_calls)
                )
                for call, result in zip(tool_calls, results, strict=True):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": result,
                        }
                    )
                if iteration >= self.config.max_tool_iterations:
                    logger.error(
                        "Достигнут лимит итераций инструментов: %s",
                        self.config.max_tool_iterations,
                    )
                    raise AssistAIError(
                        "Превышен лимит вызовов инструментов: "
                        f"{self.config.max_tool_iterations}"
                    )
                continue

            break

        content = _as_text(message.get("content"))
        messages.append({"role": "assistant", "content": content})
        logger.info(
            "chat_completion: финальный ответ, finish_reason=%s, символов=%s",
            finish_reason,
            len(content),
        )
        return content

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        *,
        use_tools: bool = True,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[ChatDelta]:
        """Потоковый диалог с теми же инструментами, что и ``chat_completion``.

        В запрос добавляется ``stream: true`` и
        ``stream_options: {"include_usage": true}``.
        Если провайдер отвечает 400 на ``stream_options``, поле снимается
        и запрос повторяется. Наружу выходят только текст ответа и отметки
        об инструментах. Куски рассуждения в поток и в финальное сообщение
        персоны не попадают.

        Вызовы инструментов собираются из ``delta.tool_calls``. Отметка
        ``tool`` уходит до выполнения, чтобы чат показал статус, пока
        инструмент работает. Для DeepSeek рассуждение сохраняется только
        во внутренних tool-кругах как ``reasoning_content``: без него
        следующий запрос с tools отвечает 400.

        Таймаут чтения не короче 180 секунд. Соединение ограничено ``config.timeout``.

        Args:
            messages: История диалога. Метод дополняет её на месте.
            model: Модель ProxyAPI. По умолчанию ``default_text_model``.

        Yields:
            Фрагменты ответа и отметки о выполненных инструментах.

        Raises:
            ValueError: Список сообщений пуст.
            AssistAIError: Ошибка HTTP, обрыв потока или лимит итераций.
        """
        if not messages:
            raise ValueError("Список messages не может быть пустым.")

        catalog_model = self._catalog_chat_model(model)
        tools = self.get_tools_schema()
        active_provider: ProviderConfig | None = None
        input_anchor = self._input_anchor(messages)

        for iteration in range(1, self.config.max_tool_iterations + 1):
            input_retried = False
            selected_model = self._provider_chat_model(
                catalog_model, active_provider or self._endpoint("text")
            )
            payload: dict[str, Any] = {
                "model": selected_model,
                "messages": messages,
                "stream": True,
                # ProxyAPI/OpenAI отдают usage в стриме только с этим флагом.
                # Polza часто шлёт его и без флага; отказ 400 снимает поле.
                "stream_options": {"include_usage": True},
            }
            if use_tools:
                _attach_chat_tools(payload, tools, selected_model)
                if tool_choice is not None:
                    payload["tool_choice"] = tool_choice
            if iteration > 1:
                payload["messages"] = self._messages_for_provider(
                    messages,
                    protect_tail=self._turn_protect_tail(messages, input_anchor),
                    token_limit=None,
                    stage="round",
                    model=catalog_model,
                )
            _apply_generation_options(
                payload,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
                catalog_model=catalog_model,
            )

            logger.info(
                "stream_chat: модель=%s, итерация=%s/%s, сообщений=%s",
                selected_model,
                iteration,
                self.config.max_tool_iterations,
                len(messages),
            )
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_builder = _ToolCallBuilder()
            finish_reason = ""
            dropped_stream_options = False
            remapped_max_tokens = False
            saw_chunk = False

            while True:
                try:
                    async for chunk, active_provider in self._iter_chat_with_fallback(
                        payload,
                        catalog_model=catalog_model,
                        stick_to=active_provider,
                    ):
                        saw_chunk = True
                        choices = chunk.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        choice = choices[0]
                        if not isinstance(choice, dict):
                            continue
                        reason = choice.get("finish_reason")
                        if isinstance(reason, str) and reason:
                            finish_reason = reason
                        delta = choice.get("delta") or {}
                        if not isinstance(delta, dict):
                            continue

                        reasoning = _reasoning_piece(delta)
                        if reasoning:
                            reasoning_parts.append(reasoning)

                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            content_parts.append(content)
                            yield ChatDelta("content", content)

                        raw_calls = delta.get("tool_calls")
                        if isinstance(raw_calls, list):
                            for call in raw_calls:
                                if isinstance(call, dict):
                                    tool_builder.add(call)
                    break
                except AssistAIError as exc:
                    # Куски уже ушли в чат: повтор продублирует текст.
                    if saw_chunk:
                        raise
                    adapted = _adapt_rejected_stream_payload(
                        exc,
                        payload,
                        allow_drop_stream_options=not dropped_stream_options,
                        allow_remap_max_tokens=not remapped_max_tokens,
                    )
                    if adapted is None:
                        if saw_chunk or input_retried or not _needs_input_retry(exc):
                            raise
                        input_retried = True
                        payload["messages"] = self._messages_for_provider(
                            messages,
                            protect_tail=self._turn_protect_tail(
                                messages, input_anchor
                            ),
                            token_limit=self._half_input_budget(),
                            stage="reactive",
                            model=catalog_model,
                        )
                        logger.info("chat_input_retry", model=catalog_model)
                        reasoning_parts.clear()
                        content_parts.clear()
                        tool_builder = _ToolCallBuilder()
                        finish_reason = ""
                        saw_chunk = False
                        continue
                    dropped_now, remapped_now = adapted
                    if dropped_now:
                        dropped_stream_options = True
                        logger.info(
                            "chat_stream_options_dropped",
                            model=selected_model,
                        )
                    if remapped_now:
                        remapped_max_tokens = True
                        logger.info(
                            "chat_max_tokens_remapped",
                            model=selected_model,
                            max_completion_tokens=payload.get("max_completion_tokens"),
                            stream=True,
                        )
                    reasoning_parts.clear()
                    content_parts.clear()
                    tool_builder = _ToolCallBuilder()
                    finish_reason = ""
                    saw_chunk = False

            tool_calls = [
                self._tools.normalize_tool_call(call) for call in tool_builder.calls()
            ]
            reasoning_text = "".join(reasoning_parts)
            content_text = "".join(content_parts)
            wants_tools = (
                use_tools
                and (finish_reason == "tool_calls" or bool(tool_calls))
                and bool(tool_calls)
            )
            if use_tools and finish_reason == "tool_calls" and not tool_calls:
                raise AssistAIError(
                    "Модель вернула finish_reason=tool_calls без списка tool_calls."
                )
            if wants_tools:
                names = ", ".join(call["function"]["name"] for call in tool_calls)
                logger.info("Модель запросила инструменты: %s", names)
                messages.append(
                    _assistant_stream_tool_message(
                        reasoning_text, content_text, tool_calls
                    )
                )
                _note_search_budget(messages)
                # До await: потребитель успевает сменить «Готовлю ответ…»,
                # пока generate_image / generate_video ещё не стартовали.
                for call in tool_calls:
                    yield ChatDelta("tool", _tool_delta_text(call))
                results = await asyncio.gather(
                    *(self._tools.execute(call) for call in tool_calls)
                )
                for call, result in zip(tool_calls, results, strict=True):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": result,
                        }
                    )
                if iteration >= self.config.max_tool_iterations:
                    logger.error(
                        "Достигнут лимит итераций инструментов: %s",
                        self.config.max_tool_iterations,
                    )
                    raise AssistAIError(
                        "Превышен лимит вызовов инструментов: "
                        f"{self.config.max_tool_iterations}"
                    )
                continue

            messages.append({"role": "assistant", "content": content_text})
            if finish_reason == "length":
                suffix = _length_mark_suffix(content_text)
                if suffix:
                    yield ChatDelta("notice", suffix)
            logger.info(
                "stream_chat: финальный ответ, finish_reason=%s, символов=%s",
                finish_reason,
                len(content_text),
            )
            return

        raise AssistAIError(
            f"Превышен лимит вызовов инструментов: {self.config.max_tool_iterations}"
        )

    @staticmethod
    def _input_anchor(messages: list[dict[str, Any]]) -> int:
        """Индекс текущего user: всё после него — этот ход, его не режем."""
        if messages and messages[-1].get("role") == "user":
            return len(messages) - 1
        return len(messages)

    @staticmethod
    def _turn_protect_tail(messages: list[dict[str, Any]], anchor: int) -> int:
        return max(0, len(messages) - anchor)

    @staticmethod
    def _half_input_budget() -> int:
        from app.infra.settings import get_settings

        return max(1, get_settings().turn_input_token_limit // 2)

    def _messages_for_provider(
        self,
        messages: list[dict[str, Any]],
        *,
        protect_tail: int,
        token_limit: int | None,
        stage: str,
        model: str,
    ) -> list[dict[str, Any]]:
        """Копия входа для провайдера. Общий список хода не сдвигается."""
        from app.infra.settings import get_settings
        from app.llm.context import estimate_tokens
        from app.storage.message_trim import shrink_to_token_limit, trim_messages

        settings = get_settings()
        limit = settings.turn_input_token_limit if token_limit is None else token_limit
        before = len(messages)
        fitted = trim_messages(
            messages,
            max(before, 1),
            max_chars=settings.history_max_chars,
            protect_tail=protect_tail,
        )
        fitted = shrink_to_token_limit(
            fitted,
            token_limit=limit,
            chars_per_token=settings.chars_per_token,
            protect_tail=protect_tail,
        )
        tokens = estimate_tokens(fitted, chars_per_token=settings.chars_per_token)
        if tokens > limit:
            logger.info("input_refused", reason="too_large", model=model, tokens=tokens)
            raise AssistAIError(_INPUT_TOO_LARGE, error_code="INPUT_TOO_LARGE")
        dropped = before - len(fitted)
        if dropped > 0:
            logger.info(
                "input_trimmed",
                model=model,
                kept=len(fitted),
                dropped=dropped,
                tokens=tokens,
            )
        return fitted

    @staticmethod
    def _extract_choice(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AssistAIError("ProxyAPI не вернул choices.")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise AssistAIError("ProxyAPI вернул некорректный элемент choices.")
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise AssistAIError("ProxyAPI вернул некорректное сообщение модели.")
        finish_reason = choice.get("finish_reason")
        return message, finish_reason if isinstance(finish_reason, str) else ""
