"""Callback API: confirmation, чужой секрет, мгновенный ok, лимит тела."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app.vk.webhook import WEBHOOK_PATH, _read_webhook_body, setup_webhook_route


def _route(app: web.Application, seen: list[dict[str, object]]) -> None:
    async def on_update(update: dict[str, object]) -> None:
        await asyncio.sleep(0.05)
        seen.append(update)

    setup_webhook_route(
        app,
        secret="good_secret",
        confirmation="confirm-me",
        group_id=10,
        on_update=on_update,
    )


@pytest.mark.asyncio
async def test_confirmation_and_foreign_secret() -> None:
    seen: list[dict[str, object]] = []
    app = web.Application()
    _route(app, seen)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        bad = await client.post(
            WEBHOOK_PATH,
            json={
                "type": "message_new",
                "group_id": 10,
                "secret": "wrong",
                "object": {},
            },
        )
        assert bad.status == 404
        assert seen == []
        confirm = await client.post(
            WEBHOOK_PATH,
            json={"type": "confirmation", "group_id": 10, "secret": "good_secret"},
        )
        assert confirm.status == 200
        assert await confirm.text() == "confirm-me"
        assert confirm.content_type.startswith("text/plain")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ok_returns_before_handler_finishes() -> None:
    seen: list[dict[str, object]] = []
    app = web.Application()
    _route(app, seen)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.post(
            WEBHOOK_PATH,
            json={
                "type": "message_new",
                "group_id": 10,
                "secret": "good_secret",
                "object": {"message": {"peer_id": 1}},
            },
        )
        assert response.status == 200
        assert await response.text() == "ok"
        assert seen == []
        await asyncio.sleep(0.1)
        assert seen and seen[0]["type"] == "message_new"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_body_limit() -> None:
    class _Req:
        content_length = 100
        content = None

    with pytest.raises(web.HTTPRequestEntityTooLarge):
        await _read_webhook_body(_Req(), limit=64)  # type: ignore[arg-type]
