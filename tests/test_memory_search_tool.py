"""Инструмент search_memory: регистрация, обёртка, учёт входа хода."""

from __future__ import annotations

import pytest

from app.infra.request_user import bind_request_user
from app.llm.assist_ai import AssistAIClient
from app.llm.context import estimate_tokens
from app.llm.tooling import ToolRegistry
from app.memory.search_tool import SearchMemoryTool, register_search_memory
from app.memory.turn_budget import note_turn_input_tokens, turn_input_tokens


def test_tool_is_registered_only_when_enabled() -> None:
    registry = ToolRegistry()

    class _Assistant:
        pass

    register_search_memory(
        registry,
        assistant=_Assistant(),  # type: ignore[arg-type]
        enabled=False,
        store=object(),
    )
    assert registry.names() == []
    register_search_memory(
        registry,
        assistant=_Assistant(),  # type: ignore[arg-type]
        enabled=True,
        store=None,
    )
    assert registry.names() == []
    register_search_memory(
        registry,
        assistant=_Assistant(),  # type: ignore[arg-type]
        enabled=True,
        store=object(),
    )
    assert registry.names() == ["search_memory"]
    schema = registry.schema()[0]["function"]
    assert schema["parameters"]["required"] == ["query"]
    assert "сохранённым" in schema["description"]


def test_client_does_not_register_search_by_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")
    monkeypatch.setenv("POLZA_API_KEY", "test-key")
    monkeypatch.setenv("PROXYAPI_API_KEY", "test-key")
    client = AssistAIClient()
    assert "search_memory" not in client._tools.names()


@pytest.mark.asyncio
async def test_tool_wraps_data_and_counts_turn_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_ENABLED", "1")

    class _Store:
        async def vector_candidates(
            self, *args: object, **kwargs: object
        ) -> list[object]:
            del args, kwargs
            return []

        async def text_candidates(
            self, *args: object, **kwargs: object
        ) -> list[object]:
            del args, kwargs
            return []

    class _Assistant:
        pass

    monkeypatch.setattr("app.memory.search_tool.current_file_store", lambda: _Store())

    class _Vectors:
        def __init__(self, assistant: object) -> None:
            del assistant

        async def embed(
            self, texts: list[str], *, user_id: int | None = None
        ) -> tuple[tuple[float, ...], ...]:
            del texts, user_id
            return ((1.0, 0.0),)

    monkeypatch.setattr("app.memory.search_tool.MemoryEmbeddings", _Vectors)
    note_turn_input_tokens(120)
    bind_request_user(7)
    try:
        tool = SearchMemoryTool(_Assistant())  # type: ignore[arg-type]
        text = await tool.execute(query="где отчёт")
    finally:
        bind_request_user(None)
        note_turn_input_tokens(0)
    assert text == "В сохранённых файлах ничего по запросу не найдено"
    assert turn_input_tokens() == 0
    messages = [{"role": "user", "content": "где отчёт"}]
    note_turn_input_tokens(estimate_tokens(messages, chars_per_token=2.5))
    assert turn_input_tokens() > 0
    note_turn_input_tokens(0)
