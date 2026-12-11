"""FSM диалога: шаги мастера и данные экранов. Redis с TTL или память."""

from __future__ import annotations

import json
from typing import Any

from redis.asyncio import Redis


class State:
    """Один шаг. ``state`` — строка ``Group:name``, её же пишет хранилище."""

    def __init__(self) -> None:
        self.group = ""
        self.name = ""
        self.state = ""

    def __eq__(self, other: object) -> bool:
        if isinstance(other, State):
            return self.state == other.state
        if isinstance(other, str):
            return self.state == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.state)

    def match(self, _event: object, raw_state: str | None) -> bool:
        return raw_state == self.state


class _StatesMeta(type):
    def __new__(
        mcs,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
    ) -> type:
        cls = super().__new__(mcs, name, bases, namespace)
        for attr, value in namespace.items():
            if isinstance(value, State):
                value.group = name
                value.name = attr
                value.state = f"{name}:{attr}"
        return cls


class StatesGroup(metaclass=_StatesMeta):
    """Группа шагов. Поля ``= State()`` получают имя при создании класса."""


class MemoryStorage:
    """Память процесса. Вне production, если Redis нет."""

    def __init__(self) -> None:
        self._state: dict[tuple[int, int], str | None] = {}
        self._data: dict[tuple[int, int], dict[str, Any]] = {}

    async def get_state(self, chat_id: int, user_id: int) -> str | None:
        return self._state.get((chat_id, user_id))

    async def set_state(self, chat_id: int, user_id: int, state: str | None) -> None:
        self._state[(chat_id, user_id)] = state

    async def get_data(self, chat_id: int, user_id: int) -> dict[str, Any]:
        return dict(self._data.get((chat_id, user_id), {}))

    async def set_data(self, chat_id: int, user_id: int, data: dict[str, Any]) -> None:
        self._data[(chat_id, user_id)] = dict(data)

    async def close(self) -> None:
        return None


class RedisStorage:
    """Ключи ``fsm:{chat}:{user}:state|data`` с EXPIRE, чтобы volatile-ttl их снимал."""

    def __init__(self, redis: Redis, *, state_ttl: int, data_ttl: int) -> None:
        self.redis = redis
        self.state_ttl = state_ttl
        self.data_ttl = data_ttl

    @classmethod
    def from_url(cls, url: str, *, state_ttl: int, data_ttl: int) -> RedisStorage:
        client = Redis.from_url(url, decode_responses=True)
        return cls(client, state_ttl=state_ttl, data_ttl=data_ttl)

    @staticmethod
    def _state_key(chat_id: int, user_id: int) -> str:
        return f"fsm:{chat_id}:{user_id}:state"

    @staticmethod
    def _data_key(chat_id: int, user_id: int) -> str:
        return f"fsm:{chat_id}:{user_id}:data"

    async def get_state(self, chat_id: int, user_id: int) -> str | None:
        raw = await self.redis.get(self._state_key(chat_id, user_id))
        if raw is None or raw == "":
            return None
        return str(raw)

    async def set_state(self, chat_id: int, user_id: int, state: str | None) -> None:
        key = self._state_key(chat_id, user_id)
        if not state:
            await self.redis.delete(key)
            return
        await self.redis.set(key, state, ex=self.state_ttl)

    async def get_data(self, chat_id: int, user_id: int) -> dict[str, Any]:
        raw = await self.redis.get(self._data_key(chat_id, user_id))
        if not raw:
            return {}
        loaded = json.loads(raw)
        if not isinstance(loaded, dict):
            return {}
        return loaded

    async def set_data(self, chat_id: int, user_id: int, data: dict[str, Any]) -> None:
        await self.redis.set(
            self._data_key(chat_id, user_id),
            json.dumps(data, ensure_ascii=False),
            ex=self.data_ttl,
        )

    async def close(self) -> None:
        await self.redis.aclose()


class FSMContext:
    """Состояние одного чата и пользователя."""

    def __init__(
        self, storage: MemoryStorage | RedisStorage, chat_id: int, user_id: int
    ) -> None:
        self.storage = storage
        self.chat_id = chat_id
        self.user_id = user_id

    async def get_state(self) -> str | None:
        return await self.storage.get_state(self.chat_id, self.user_id)

    async def set_state(self, state: State | str | None) -> None:
        if state is None:
            value = None
        elif isinstance(state, State):
            value = state.state
        else:
            value = str(state) or None
        await self.storage.set_state(self.chat_id, self.user_id, value)

    async def get_data(self) -> dict[str, Any]:
        return await self.storage.get_data(self.chat_id, self.user_id)

    async def set_data(self, data: dict[str, Any]) -> None:
        await self.storage.set_data(self.chat_id, self.user_id, data)

    async def update_data(
        self, data: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        current = await self.get_data()
        if isinstance(data, dict):
            current.update(data)
        if kwargs:
            current.update(kwargs)
        await self.set_data(current)
        return current

    async def clear(self) -> None:
        await self.set_state(None)
        await self.set_data({})
