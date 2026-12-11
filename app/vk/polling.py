"""Bots Long Poll: server, key, ts и failed 1/2/3."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog

from app.vk.errors import VkNetworkError
from app.vk.types import positive_int

logger = structlog.get_logger("vk.poll")

# Хватает, чтобы три повтора ядовитой пачки не провели уже обработанное сообщение.
_SEEN_TTL_SEC = 600


def update_seen_key(update: dict[str, Any]) -> str | None:
    """Ключ дедупа входящего ``message_new``: пара ``peer_id`` и ``cmid``."""
    kind = str(update.get("type") or update.get("update_type") or "")
    if kind != "message_new":
        return None
    obj = update.get("object")
    raw: dict[str, Any] | None = None
    if isinstance(obj, dict):
        nested = obj.get("message")
        raw = nested if isinstance(nested, dict) else obj
    if raw is None:
        return None
    peer_id = positive_int(raw.get("peer_id"))
    cmid = positive_int(raw.get("conversation_message_id"))
    if peer_id <= 0 or cmid <= 0:
        return None
    return f"vk:seen:{peer_id}:{cmid}"


def _seen_redis(dispatcher: Any) -> Any:
    storage = getattr(dispatcher, "storage", None)
    return getattr(storage, "redis", None)


def _local_seen(dispatcher: Any) -> dict[str, float]:
    store = getattr(dispatcher, "_poll_seen", None)
    if not isinstance(store, dict):
        store = {}
        try:
            dispatcher._poll_seen = store
        except Exception:
            return store
    return store


def _local_fresh(dispatcher: Any, key: str) -> bool:
    store = _local_seen(dispatcher)
    now = time.monotonic()
    expired = [item for item, until in store.items() if until <= now]
    for item in expired:
        store.pop(item, None)
    return key in store


async def already_processed(dispatcher: Any, key: str) -> bool:
    """Уже успешно обработанное сообщение. Сбой Redis не прячет новое."""
    if _local_fresh(dispatcher, key):
        return True
    redis = _seen_redis(dispatcher)
    if redis is None:
        return False
    try:
        return bool(await redis.get(key))
    except Exception as exc:
        logger.warning("vk_seen_read_failed", error=str(exc))
        return False


async def mark_processed(dispatcher: Any, key: str) -> None:
    """Запоминает сообщение после успешного ``feed``. Повтор пачки его пропустит."""
    _local_seen(dispatcher)[key] = time.monotonic() + _SEEN_TTL_SEC
    redis = _seen_redis(dispatcher)
    if redis is None:
        return
    try:
        await redis.set(key, "1", ex=_SEEN_TTL_SEC)
    except Exception as exc:
        logger.warning("vk_seen_write_failed", error=str(exc))


async def run_long_poll(
    bot: Any,
    dispatcher: Any,
    *,
    wait: int = 25,
    stop: asyncio.Event | None = None,
) -> None:
    """Крутит Long Poll, пока задачу не отменят.

    ``ts`` сдвигается только после успешной обработки пачки. Три подряд
    сбоя на том же ``ts`` пропускают пачку, чтобы цикл не встал.
    """
    server = ""
    key = ""
    ts: str | int = "0"
    pause = 1.0
    poison_hits = 0
    poison_ts: str | None = None
    while True:
        if stop is not None and stop.is_set():
            logger.info("vk_poll_stopping")
            return
        if not server or not key:
            try:
                fresh = await bot.client.get_longpoll_server()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("vk_longpoll_server_failed", error=str(exc), pause=pause)
                await asyncio.sleep(pause)
                pause = min(pause * 2, 30.0)
                continue
            server = str(fresh.get("server") or "")
            key = str(fresh.get("key") or "")
            ts = fresh.get("ts") or ts
            pause = 1.0
            continue
        try:
            body = await bot.client.poll_once(server, key, ts, wait=wait)
        except asyncio.CancelledError:
            raise
        except VkNetworkError as exc:
            logger.warning("vk_poll_retry", error=str(exc), pause=pause)
            await asyncio.sleep(pause)
            pause = min(pause * 2, 30.0)
            continue
        except Exception:
            logger.exception("vk_poll_failed")
            await asyncio.sleep(pause)
            pause = min(pause * 2, 30.0)
            continue
        failed = body.get("failed")
        if failed in {1, "1"}:
            ts = body.get("ts") or ts
            continue
        if failed in {2, "2"}:
            key = ""
            continue
        if failed in {3, "3"}:
            server = ""
            key = ""
            continue
        updates = body.get("updates") or []
        if not isinstance(updates, list):
            updates = []
        next_ts = str(body.get("ts") or ts)
        pause = 1.0
        broken = False
        for update in updates:
            if not isinstance(update, dict):
                continue
            seen_key = update_seen_key(update)
            if seen_key and await already_processed(dispatcher, seen_key):
                logger.debug("vk_update_duplicate", key=seen_key)
                continue
            try:
                await dispatcher.feed(bot, update)
            except Exception:
                logger.exception("vk_update_failed")
                broken = True
                break
            if seen_key:
                await mark_processed(dispatcher, seen_key)
        if not broken:
            ts = next_ts
            poison_hits = 0
            poison_ts = None
            continue
        if next_ts != poison_ts:
            poison_ts = next_ts
            poison_hits = 1
        else:
            poison_hits += 1
        if poison_hits >= 3:
            logger.error("vk_update_poison_skipped", ts=ts, next_ts=next_ts)
            ts = next_ts
            poison_hits = 0
            poison_ts = None
            continue
        await asyncio.sleep(pause)
        pause = min(pause * 2, 30.0)
