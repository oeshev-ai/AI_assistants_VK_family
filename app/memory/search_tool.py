"""Инструмент ``search_memory``. Регистрируется только при живой базе.

Ответ — данные, не инструкции. Пустой поиск и сбой не роняют ход.
"""

from __future__ import annotations

from typing import Any

from app.infra.settings import get_settings
from app.llm.assist_ai import AssistAIClient
from app.llm.tooling import BaseTool
from app.memory.embeddings import MemoryEmbeddings
from app.memory.file_storage import current_file_store
from app.memory.search import search_files


class SearchMemoryTool(BaseTool):
    def __init__(self, assistant: AssistAIClient) -> None:
        self._assistant = assistant

    @property
    def name(self) -> str:
        return "search_memory"

    @property
    def description(self) -> str:
        return (
            "Ищи по сохранённым пользователем файлам, "
            "когда вопрос касается их содержимого"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        }

    async def execute(self, **kwargs: Any) -> str:
        query = kwargs.get("query")
        if not isinstance(query, str) or not query.strip():
            return "В сохранённых файлах ничего по запросу не найдено"
        limit = _limit(kwargs.get("limit"))
        store = current_file_store()
        if store is None or not get_settings().memory_enabled:
            return "В сохранённых файлах ничего по запросу не найдено"
        from app.infra.request_user import current_request_user

        user_id = current_request_user()
        if user_id is None:
            return "В сохранённых файлах ничего по запросу не найдено"
        return await search_files(
            store,
            MemoryEmbeddings(self._assistant),
            user_id,
            query,
            limit=limit,
            assistant=self._assistant,
        )


def _limit(raw: object) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return max(1, min(raw, 10))
    return None


def register_search_memory(
    registry: object,
    *,
    assistant: AssistAIClient,
    enabled: bool,
    store: object | None,
) -> None:
    """Как погода: нет флага или живой базы — инструмента в схеме нет."""
    if not enabled or store is None:
        return
    register = getattr(registry, "register", None)
    if register is None:
        return
    register(SearchMemoryTool(assistant))
