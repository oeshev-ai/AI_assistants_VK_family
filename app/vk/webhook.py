"""Callback API VK: секрет в JSON, confirmation строкой, остальное — ``ok``."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from aiohttp import web

logger = structlog.get_logger("vk.webhook")

WEBHOOK_PATH = "/vk/webhook"
WEBHOOK_MAX_BODY_BYTES = 2 * 1024 * 1024
_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{5,256}$")

UpdateHandler = Callable[[dict[str, Any]], Awaitable[None]]
WEBHOOK_TASKS_KEY: web.AppKey[set[asyncio.Task[Any]]] = web.AppKey(
    "vk_webhook_tasks", set[asyncio.Task[Any]]
)


def secret_is_valid(secret: str) -> bool:
    return bool(_SECRET_RE.fullmatch(secret))


def secrets_match(got: str, expected: str) -> bool:
    """Сравнение секрета за постоянное время."""
    left = got.encode("utf-8")
    right = expected.encode("utf-8")
    if len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


async def _read_webhook_body(request: web.Request, limit: int) -> bytes:
    length = request.content_length
    if length is not None and length > limit:
        raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=length)
    body = await request.content.read(limit + 1)
    if len(body) > limit:
        raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=len(body))
    return body


def setup_webhook_route(
    app: web.Application,
    *,
    secret: str,
    confirmation: str,
    group_id: int,
    on_update: UpdateHandler,
    max_body_bytes: int = WEBHOOK_MAX_BODY_BYTES,
) -> None:
    """``POST /vk/webhook``. Секрет — поле JSON, не заголовок."""

    async def handle(request: web.Request) -> web.Response:
        try:
            raw = await _read_webhook_body(request, max_body_bytes)
        except web.HTTPRequestEntityTooLarge:
            return web.Response(status=413, text="payload too large")
        try:
            payload = json.loads(raw) if raw else None
        except Exception:
            logger.warning("webhook_bad_json")
            return web.Response(status=400, text="bad json")
        if not isinstance(payload, dict):
            return web.Response(status=400, text="bad json")
        got = payload.get("secret")
        if not isinstance(got, str) or not secrets_match(got, secret):
            return web.Response(status=404, text="Not Found")
        incoming_group = payload.get("group_id")
        if isinstance(incoming_group, int):
            same_group = incoming_group == int(group_id)
        elif isinstance(incoming_group, str) and incoming_group.lstrip("-").isdigit():
            same_group = int(incoming_group) == int(group_id)
        else:
            same_group = False
        if not same_group:
            logger.info("vk_webhook_group_mismatch", group_id=incoming_group)
            return web.Response(status=404, text="Not Found")
        if payload.get("type") == "confirmation":
            return web.Response(text=confirmation, content_type="text/plain")
        tasks = request.app[WEBHOOK_TASKS_KEY]
        task = asyncio.create_task(_run_update(on_update, payload))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return web.Response(status=200, text="ok")

    app[WEBHOOK_TASKS_KEY] = set()
    app.router.add_post(WEBHOOK_PATH, handle)
    logger.info("vk_webhook_route", path=WEBHOOK_PATH, max_body_bytes=max_body_bytes)


async def drain_webhook_tasks(app: web.Application, *, timeout: float = 25.0) -> None:
    """Дождаться фоновых feed при остановке."""
    tasks = set(app.get(WEBHOOK_TASKS_KEY) or ())
    if not tasks:
        return
    _done, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def _run_update(on_update: UpdateHandler, update: dict[str, Any]) -> None:
    try:
        await on_update(update)
    except Exception:
        logger.exception("webhook_update_failed", update_type=update.get("type"))
