"""Токен-бакет: пачка равна rps, следующий вызов ждёт."""

from __future__ import annotations

import asyncio

import pytest

from app.vk.client import _TokenBucket


@pytest.mark.asyncio
async def test_bucket_allows_burst_then_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _sleep)
    bucket = _TokenBucket(20)
    for _ in range(20):
        await bucket.take()
    assert sleeps == []
    await bucket.take()
    assert sleeps and sleeps[0] > 0
