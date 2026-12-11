"""Сборка chat payload, retry при отвергнутых параметрах."""

from __future__ import annotations

import json
from typing import Any

import structlog

from app.llm.errors import AssistAIError
from app.llm.models_config import clamp_max_tokens

logger = structlog.get_logger("AssistAI.chat")


def _as_text(content: Any) -> str:
    """Приводит ``message.content`` к строке. Мультимодальный content сериализуется в JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def _reasoning_piece(delta: dict[str, Any]) -> str:
    """Достаёт кусок рассуждения. DeepSeek кладёт его в ``reasoning_content``."""
    for key in ("reasoning_content", "reasoning"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


# GPT-6: tools на chat/completions только с reasoning_effort=none.
_GPT6_TOOLS_REASONING_NONE: frozenset[str] = frozenset(
    {
        "gpt-6-luna",
        "gpt-6-luna-decisions",
        "gpt-6-sol",
        "gpt-6-terra",
        "gpt-6.1-terra",
    }
)
# GPT-6: tools на chat/completions не поддерживаются (нужен /v1/responses).
# Каталог бота такие модели больше не предлагает; сет оставлен под будущие id.
_GPT6_CHAT_OMIT_TOOLS: frozenset[str] = frozenset()


def _normalize_openai_model_id(model_id: str) -> str:
    name = model_id.strip().casefold()
    if name.startswith("openai/"):
        return name[len("openai/") :]
    return name


def _gpt6_chat_tools_need_reasoning_none(model_id: str) -> bool:
    """True для GPT-6, где tools на chat/completions требуют ``reasoning_effort=none``."""
    return _normalize_openai_model_id(model_id) in _GPT6_TOOLS_REASONING_NONE


def _gpt6_chat_omit_tools(model_id: str) -> bool:
    """True если tools на chat/completions для модели нельзя отправлять."""
    return _normalize_openai_model_id(model_id) in _GPT6_CHAT_OMIT_TOOLS


def _attach_chat_tools(
    payload: dict[str, Any], tools: list[dict[str, Any]], model_id: str
) -> None:
    """Добавляет tools в chat/completions с учётом ограничений GPT-6."""
    if not tools:
        return
    if _gpt6_chat_omit_tools(model_id):
        logger.warning(
            "chat_tools_omitted",
            model=model_id,
            reason="model requires /v1/responses for function tools",
        )
        return
    payload["tools"] = tools
    payload["tool_choice"] = "auto"
    if _gpt6_chat_tools_need_reasoning_none(model_id):
        payload["reasoning_effort"] = "none"


def _apply_generation_options(
    payload: dict[str, Any],
    *,
    response_format: dict[str, Any] | None,
    temperature: float | None,
    max_tokens: int | None,
    reasoning: dict[str, Any] | None = None,
    catalog_model: str | None = None,
) -> None:
    """Добавляет необязательные поля генерации, не трогая tools."""
    if response_format is not None:
        payload["response_format"] = response_format
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        model_id = catalog_model if catalog_model is not None else payload.get("model")
        payload["max_tokens"] = clamp_max_tokens(
            model_id if isinstance(model_id, str) else None,
            max_tokens,
        )
    if reasoning is not None:
        payload["reasoning"] = reasoning


_INPUT_TOO_LARGE = "Запрос слишком большой. Сократите текст или начните новую тему"
_CONTEXT_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "too many tokens",
    "context window",
    "input too long",
)


def _needs_input_retry(exc: AssistAIError) -> bool:
    """400 из-за длины входа: один повтор с урезанной историей, без fallback."""
    if exc.status_code not in (400, None):
        return False
    text = (exc.message or "").casefold()
    return any(marker in text for marker in _CONTEXT_MARKERS)


def _needs_max_completion_tokens_retry(exc: AssistAIError) -> bool:
    """True если провайдер отклонил ``max_tokens`` в пользу ``max_completion_tokens``."""
    if exc.status_code not in (400, None):
        return False
    text = (exc.message or "").casefold()
    return "max_completion_tokens" in text and "max_tokens" in text


def _swap_max_tokens_to_completion(payload: dict[str, Any]) -> int | None:
    """Перекладывает ``max_tokens`` → ``max_completion_tokens``. Возвращает лимит."""
    value = payload.pop("max_tokens", None)
    if value is None:
        return None
    payload["max_completion_tokens"] = value
    return int(value)


def _needs_stream_options_retry(exc: AssistAIError) -> bool:
    """True если провайдер отклонил ``stream_options`` или ``include_usage``."""
    if exc.status_code not in (400, None):
        return False
    text = (exc.message or "").casefold()
    return "stream_options" in text or "include_usage" in text


def _adapt_rejected_stream_payload(
    exc: AssistAIError,
    payload: dict[str, Any],
    *,
    allow_drop_stream_options: bool,
    allow_remap_max_tokens: bool,
) -> tuple[bool, bool] | None:
    """Снимает поля, из-за которых стрим ответил 400.

    Возвращает ``(dropped_stream_options, remapped_max_tokens)``
    или ``None``, если повторять запрос нечем.
    """
    dropped = False
    remapped = False
    if (
        allow_drop_stream_options
        and "stream_options" in payload
        and _needs_stream_options_retry(exc)
    ):
        payload.pop("stream_options", None)
        dropped = True
    if (
        allow_remap_max_tokens
        and "max_tokens" in payload
        and _needs_max_completion_tokens_retry(exc)
    ):
        _swap_max_tokens_to_completion(payload)
        remapped = True
    if not dropped and not remapped:
        return None
    return dropped, remapped


_LENGTH_MARK = "…ответ обрезан по лимиту длины"


def _length_mark_suffix(text: str) -> str:
    """Хвост к финальному ответу, если провайдер остановился по ``length``.

    Пустая строка — пометка уже стоит. Иначе одна строка в конце хода.
    """
    if text.rstrip().endswith(_LENGTH_MARK):
        return ""
    if text.endswith("\n") or not text.strip():
        return _LENGTH_MARK
    return f"\n{_LENGTH_MARK}"
