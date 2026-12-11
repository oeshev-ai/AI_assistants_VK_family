"""Маршрутизация апдейтов VK на хендлеры."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from app.vk.filters import matches
from app.vk.fsm import FSMContext, MemoryStorage, RedisStorage
from app.vk.types import (
    CallbackQuery,
    Chat,
    Message,
    User,
    callback_from_api,
    message_from_api,
)

logger = structlog.get_logger("vk.dispatch")

Handler = Callable[..., Awaitable[Any]]
Storage = MemoryStorage | RedisStorage


class BaseMiddleware:
    async def __call__(
        self,
        handler: Callable[[Any, dict[str, Any]], Awaitable[Any]],
        event: Any,
        data: dict[str, Any],
    ) -> Any:
        return await handler(event, data)


class HandlerObject:
    def __init__(self, callback: Handler, filters: tuple[Any, ...]) -> None:
        self.callback = callback
        self.filters = filters

    async def check(
        self,
        event: object,
        raw_state: str | None = None,
        bot: object = None,
    ) -> tuple[bool, dict[str, Any]]:
        del bot
        for item in self.filters:
            if not matches(item, event, raw_state):
                return False, {}
        return True, {}


class Observer:
    def __init__(self) -> None:
        self.handlers: list[HandlerObject] = []
        self.middlewares: list[BaseMiddleware] = []

    def register(self, callback: Handler, *filters: Any) -> None:
        self.handlers.append(HandlerObject(callback, filters))

    def middleware(self, middleware: BaseMiddleware) -> None:
        self.middlewares.append(middleware)


class _Hooks:
    def __init__(self) -> None:
        self._items: list[Handler] = []

    def register(self, callback: Handler) -> None:
        self._items.append(callback)

    async def run(self, *args: Any) -> None:
        for callback in self._items:
            await callback(*args)


class Dispatcher:
    def __init__(self, storage: Storage | None = None) -> None:
        self.storage: Storage = storage or MemoryStorage()
        self.message = Observer()
        self.callback_query = Observer()
        self.membership = Observer()
        self.workflow_data: dict[str, Any] = {}
        self.startup = _Hooks()
        self.shutdown = _Hooks()

    async def feed(self, bot: Any, update: dict[str, Any]) -> None:
        kind = str(update.get("type") or update.get("update_type") or "")
        obj = update.get("object")
        if kind in {"message_allow", "message_deny"}:
            user_id = _allow_user(obj)
            _note_dialog(bot, kind, user_id)
            logger.info("vk_membership", kind=kind, user_id=user_id)
            await self._dispatch(self.membership, _membership_event(kind, user_id, bot))
            return
        if kind == "message_event":
            query = callback_from_api(update, bot)
            if _foreign_peer(query.message, query.from_user):
                logger.info(
                    "vk_chat_ignored",
                    peer_id=query.message.chat.id if query.message else 0,
                    from_id=query.from_user.id,
                )
                return
            await self._dispatch(self.callback_query, query)
            return
        if kind != "message_new":
            return
        raw = _message_object(obj)
        if raw is None:
            return
        from_id = raw.get("from_id")
        if isinstance(from_id, int) and from_id < 0:
            return
        message = message_from_api(raw, bot)
        if message.from_user is None:
            return
        if message.chat.id != message.from_user.id:
            logger.info(
                "vk_chat_ignored",
                peer_id=message.chat.id,
                from_id=message.from_user.id,
            )
            return
        processable = bool(message.photo or message.voice or message.document)
        if message.unsupported and not processable:
            await message.answer(message.unsupported)
            return
        if message.unsupported and processable:
            await message.answer(message.unsupported)
        await self._dispatch(self.message, message)

    async def _dispatch(
        self, observer: Observer, event: Message | CallbackQuery
    ) -> None:
        chat_id, user_id = _ids(event)
        state = FSMContext(self.storage, chat_id, user_id)
        data: dict[str, Any] = {
            **self.workflow_data,
            "state": state,
            "event_from_user": _user_of(event),
            "bot": getattr(event, "bot", None),
        }

        async def call_next(current: Any, payload: dict[str, Any]) -> Any:
            raw_state = await payload["state"].get_state()
            for handler in observer.handlers:
                matched, _extra = await handler.check(current, raw_state=raw_state)
                if matched:
                    return await _invoke(handler.callback, current, payload)
            return None

        wrapped: Callable[[Any, dict[str, Any]], Awaitable[Any]] = call_next
        for middleware in reversed(observer.middlewares):
            wrapped = _bind(middleware, wrapped)
        try:
            await wrapped(event, data)
        except Exception:
            logger.exception("handler_failed", chat_id=chat_id, user_id=user_id)


def _message_object(obj: object) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    nested = obj.get("message")
    if isinstance(nested, dict):
        return nested
    if "peer_id" in obj or "from_id" in obj:
        return obj
    return None


def _note_dialog(bot: Any, kind: str, user_id: int) -> None:
    """``message_deny`` закрывает диалог, ``message_allow`` открывает его снова."""
    stopped = getattr(bot, "stopped", None)
    if not isinstance(stopped, set) or user_id <= 0:
        return
    if kind == "message_deny":
        stopped.add(user_id)
    else:
        stopped.discard(user_id)


def _allow_user(obj: object) -> int:
    if isinstance(obj, dict):
        user = obj.get("user_id")
        if isinstance(user, int):
            return user
    return 0


def _membership_event(kind: str, user_id: int, bot: Any) -> Message:
    text = "/allow" if kind == "message_allow" else "/deny"
    return Message(
        message_id=f"{kind}.{user_id}",
        chat=Chat(id=user_id),
        from_user=User(id=user_id),
        text=text,
        bot=bot,
    )


def _foreign_peer(message: Message | None, user: User | None) -> bool:
    if message is None or user is None:
        return False
    return message.chat.id != user.id and message.chat.id != 0


def _bind(
    middleware: BaseMiddleware,
    nxt: Callable[[Any, dict[str, Any]], Awaitable[Any]],
) -> Callable[[Any, dict[str, Any]], Awaitable[Any]]:
    async def wrapped(event: Any, data: dict[str, Any]) -> Any:
        return await middleware(nxt, event, data)

    return wrapped


def _ids(event: Message | CallbackQuery) -> tuple[int, int]:
    if isinstance(event, Message):
        chat_id = event.chat.id
        user_id = event.from_user.id if event.from_user is not None else chat_id
        return chat_id, user_id
    user_id = event.from_user.id
    chat_id = event.message.chat.id if event.message is not None else user_id
    return chat_id, user_id


def _user_of(event: Message | CallbackQuery) -> User | None:
    return event.from_user


async def _invoke(callback: Handler, event: Any, data: dict[str, Any]) -> Any:
    signature = inspect.signature(callback)
    kwargs: dict[str, Any] = {}
    for name, param in signature.parameters.items():
        if name == "message" and isinstance(event, Message):
            kwargs[name] = event
        elif name == "query" and isinstance(event, CallbackQuery):
            kwargs[name] = event
        elif name == "state":
            kwargs[name] = data.get("state")
        elif name in data:
            kwargs[name] = data[name]
        elif param.default is not inspect.Parameter.empty:
            continue
        else:
            raise TypeError(f"handler {callback.__name__} missing {name}")
    return await callback(**kwargs)
