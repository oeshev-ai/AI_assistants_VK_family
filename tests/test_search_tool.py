"""Веб-поиск Tavily: успех, пустой ответ, HTTP-ошибки, регистрация по ключу."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.llm.search_tool import WebSearchTool, register_search_tool
from app.llm.tooling import ToolRegistry

_SEARCH_URL = "https://api.tavily.com/search"
_API_KEY = "tvly-test-secret"


def _tool() -> WebSearchTool:
    return WebSearchTool(_API_KEY)


@pytest.mark.asyncio
async def test_web_search_returns_results() -> None:
    long_content = "я" * 500
    with respx.mock() as router:
        router.post(_SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Вред курения",
                            "url": "https://example.com/smoking",
                            "content": long_content,
                        }
                    ]
                },
            )
        )
        raw = await _tool().execute(query="вред курения")

    payload = json.loads(raw)
    assert set(payload) == {"query", "results"}
    assert payload["query"] == "вред курения"
    assert len(payload["results"]) == 1
    item = payload["results"][0]
    assert set(item) == {"title", "url", "snippet"}
    assert item["title"] == "Вред курения"
    assert item["url"] == "https://example.com/smoking"
    assert item["snippet"] == long_content[:350]
    assert len(item["snippet"]) <= 350


def test_web_search_no_key_does_not_register() -> None:
    registry = ToolRegistry()
    register_search_tool(registry, tavily_api_key="")
    assert registry.get("web_search") is None


@pytest.mark.asyncio
async def test_web_search_http_error_returns_error_json() -> None:
    with respx.mock() as router:
        router.post(_SEARCH_URL).mock(
            return_value=httpx.Response(
                500,
                json={"detail": "boom"},
                headers={"content-type": "application/json"},
            )
        )
        raw = await _tool().execute(query="курс доллара")

    payload = json.loads(raw)
    assert "error" in payload
    assert _API_KEY not in raw
    assert "tavily.com" not in raw


@pytest.mark.asyncio
async def test_web_search_html_403_is_blocked_message() -> None:
    with respx.mock() as router:
        router.post(_SEARCH_URL).mock(
            return_value=httpx.Response(
                403,
                text="<html>blocked</html>",
                headers={"content-type": "text/html"},
            )
        )
        raw = await _tool().execute(query="новости")

    payload = json.loads(raw)
    assert "сетевых ограничений" in payload["error"]
    assert _API_KEY not in raw
    assert "tavily" not in raw.lower()
    assert "api.tavily.com" not in raw


@pytest.mark.asyncio
async def test_web_search_empty_results() -> None:
    with respx.mock() as router:
        router.post(_SEARCH_URL).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        raw = await _tool().execute(query="ничего такого")

    assert json.loads(raw) == {"error": "Поиск не дал результатов."}


@pytest.mark.asyncio
async def test_web_search_normalizes_query() -> None:
    with respx.mock() as router:
        route = router.post(_SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Заголовок",
                            "url": "https://example.com",
                            "content": "краткий текст",
                        }
                    ]
                },
            )
        )
        await _tool().execute(query="вред курения.  ")

    sent = json.loads(route.calls.last.request.content)
    assert sent["query"] == "вред курения"
