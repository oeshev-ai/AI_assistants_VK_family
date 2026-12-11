"""failed 1 обновляет ts, 2 сбрасывает key, 3 — server и key."""

from __future__ import annotations

import asyncio

import pytest

from app.vk.polling import run_long_poll


class _Client:
    def __init__(self, polls: list[dict[str, object]]) -> None:
        self.polls = list(polls)
        self.servers = 0
        self.seen: list[tuple[str, str, str]] = []
        self._done = asyncio.Event()

    async def get_longpoll_server(self) -> dict[str, str]:
        self.servers += 1
        return {
            "server": f"https://lp/{self.servers}",
            "key": f"k{self.servers}",
            "ts": "5",
        }

    async def poll_once(
        self, server: str, key: str, ts: str | int, *, wait: int = 25
    ) -> dict[str, object]:
        del wait
        self.seen.append((server, key, str(ts)))
        if not self.polls:
            self._done.set()
            await asyncio.Event().wait()
            return {"ts": ts, "updates": []}
        return self.polls.pop(0)


@pytest.mark.asyncio
async def test_failed_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    client = _Client(
        [
            {"failed": 1, "ts": "9"},
            {"failed": 2},
            {"failed": 3},
        ]
    )

    class _Bot:
        def __init__(self) -> None:
            self.client = client

    class _Dispatcher:
        async def feed(self, *_args: object) -> None:
            return None

    task = asyncio.create_task(run_long_poll(_Bot(), _Dispatcher()))
    try:
        await asyncio.wait_for(client._done.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert client.seen[0][2] == "5"
    assert client.seen[1][2] == "9"
    assert client.servers >= 2


def _user_message(cmid: int, text: str) -> dict[str, object]:
    return {
        "type": "message_new",
        "object": {
            "message": {
                "peer_id": 5,
                "from_id": 5,
                "conversation_message_id": cmid,
                "text": text,
            }
        },
    }


@pytest.mark.asyncio
async def test_replayed_batch_skips_messages_already_fed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    batch = [_user_message(1, "раз"), _user_message(2, "два")]
    client = _Client(
        [
            {"ts": "6", "updates": batch},
            {"ts": "6", "updates": list(batch)},
            {"ts": "7", "updates": []},
        ]
    )
    fed: list[int] = []

    class _Redis:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        async def get(self, key: str) -> str | None:
            return self.store.get(key)

        async def set(self, key: str, value: str, ex: int | None = None) -> bool:
            del ex
            self.store[key] = value
            return True

    class _Storage:
        def __init__(self) -> None:
            self.redis = _Redis()

    class _Bot:
        def __init__(self) -> None:
            self.client = client

    class _Dispatcher:
        def __init__(self) -> None:
            self.storage = _Storage()
            self._failed = False

        async def feed(self, _bot: object, update: dict[str, object]) -> None:
            obj = update["object"]
            assert isinstance(obj, dict)
            message = obj["message"]
            assert isinstance(message, dict)
            cmid = int(message["conversation_message_id"])
            if cmid == 2 and not self._failed:
                self._failed = True
                raise RuntimeError("середина пачки")
            fed.append(cmid)

    dispatcher = _Dispatcher()
    task = asyncio.create_task(run_long_poll(_Bot(), dispatcher))
    try:
        await asyncio.wait_for(client._done.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert fed == [1, 2]
    assert dispatcher.storage.redis.store["vk:seen:5:1"] == "1"
    assert "vk:seen:5:2" in dispatcher.storage.redis.store
