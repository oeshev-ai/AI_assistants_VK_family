"""Потоковые дельты чата и склейка tool_calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


def _tool_delta_text(call: dict[str, Any]) -> str:
    """Имя инструмента и короткий preview аргументов для ``ChatDelta``."""
    name = str(call["function"]["name"])
    arguments = str(call["function"].get("arguments") or "")
    preview = arguments if len(arguments) <= 120 else arguments[:117] + "..."
    return f"{name} {preview}".rstrip()


def _assistant_stream_tool_message(
    reasoning: str,
    content: str,
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Сообщение персоны с tool_calls для следующего круга потока.

    ``reasoning_content`` нужен DeepSeek: без него следующий запрос с tools
    отвечает 400. В чат и в финальный ответ рассуждение не попадает.
    """
    payload: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": tool_calls,
    }
    if reasoning:
        payload["reasoning_content"] = reasoning
    if content:
        payload["content"] = content
    return payload


class _ToolCallBuilder:
    """Склеивает ``delta.tool_calls``, которые в потоке приходят по кускам.

    Имя пишется один раз: шлюз часто повторяет его в каждом дельте.
    Продолжение без ``index`` относится к последнему открытому слоту,
    а не к нулевому — иначе параллельные вызовы склеиваются.
    """

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, Any]] = {}
        self._opened: list[int] = []

    def add(self, delta_call: dict[str, Any]) -> None:
        slot = self._open(self._index_of(delta_call))
        call_id = delta_call.get("id")
        if isinstance(call_id, str) and call_id:
            slot["id"] = call_id
        call_type = delta_call.get("type")
        if isinstance(call_type, str) and call_type:
            slot["type"] = call_type
        function = delta_call.get("function")
        if not isinstance(function, dict):
            return
        name = function.get("name")
        if isinstance(name, str) and name and not slot["function"]["name"]:
            slot["function"]["name"] = name
        arguments = function.get("arguments")
        if isinstance(arguments, str) and arguments:
            slot["function"]["arguments"] += arguments

    def calls(self) -> list[dict[str, Any]]:
        return [self._calls[index] for index in sorted(self._calls)]

    def _index_of(self, delta_call: dict[str, Any]) -> int:
        if "index" not in delta_call or delta_call.get("index") is None:
            return self._opened[-1] if self._opened else 0
        try:
            return int(delta_call["index"])
        except (TypeError, ValueError):
            return self._opened[-1] if self._opened else 0

    def _open(self, index: int) -> dict[str, Any]:
        slot = self._calls.get(index)
        if slot is not None:
            return slot
        slot = {
            "id": "",
            "type": "function",
            "function": {"name": "", "arguments": ""},
        }
        self._calls[index] = slot
        self._opened.append(index)
        return slot


ChatDeltaKind = Literal["content", "tool", "notice"]


@dataclass(frozen=True)
class ChatDelta:
    """Фрагмент потокового ответа ``stream_chat``.

    ``content`` — кусок итогового текста.
    ``tool`` — инструмент сейчас вызывается; в ``text`` имя и аргументы.
    ``notice`` — служебная пометка только для чата. В ``messages`` и в историю
    не пишется, иначе модель увидит её как часть своего ответа.
    Чат успевает показать статус, пока вызов ещё идёт.
    Рассуждения модели в чат не отдаются.
    """

    kind: ChatDeltaKind
    text: str
