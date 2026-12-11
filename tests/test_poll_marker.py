"""Long poll двигает ts только после успешной пачки."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.vk.polling import run_long_poll


class _FakeClient:
    def __init__(self, batches: list[dict[str, Any]]) -> None:
        self._batches = list(batches)
        self.ts_seen: list[str] = []
        self._done = asyncio.Event()

    async def get_longpoll_server(self) -> dict[str, str]:
        return {"server": "https://lp.example", "key": "k", "ts": "1"}

    async def poll_once(
        self, server: str, key: str, ts: str | int, *, wait: int = 25
    ) -> dict[str, Any]:
        del server, key, wait
        self.ts_seen.append(str(ts))
        if not self._batches:
            self._done.set()
            await asyncio.Event().wait()
            return {"ts": ts, "updates": []}
        return self._batches.pop(0)


class _FakeBot:
    def __init__(self, client: _FakeClient) -> None:
        self.client = client


class _FakeDispatcher:
    def __init__(self) -> None:
        self.feeds = 0

    async def feed(self, _bot: object, _update: dict[str, Any]) -> None:
        self.feeds += 1
        if self.feeds == 1:
            raise RuntimeError("handler boom")


@pytest.mark.asyncio
async def test_poll_keeps_ts_until_batch_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    client = _FakeClient(
        [
            {"ts": "10", "updates": [{"type": "message_new", "object": {}}]},
            {"ts": "10", "updates": [{"type": "message_new", "object": {}}]},
            {"ts": "20", "updates": [{"type": "message_new", "object": {}}]},
        ]
    )
    dispatcher = _FakeDispatcher()
    task = asyncio.create_task(run_long_poll(_FakeBot(client), dispatcher))
    try:
        await asyncio.wait_for(client._done.wait(), timeout=2)
        assert dispatcher.feeds >= 2
        assert client.ts_seen[0] == "1"
        assert client.ts_seen[1] == "1"
        assert client.ts_seen[2] == "10"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
