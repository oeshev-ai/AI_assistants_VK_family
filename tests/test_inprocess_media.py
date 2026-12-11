"""Медиа выполняется в процессе и не превышает общий семафор."""

from __future__ import annotations

import asyncio

import pytest

from app.infra.job_queue import (
    generate_image,
    inflight_media_tasks,
    reset_media_semaphore,
)
from app.infra.settings import reset_settings_cache


class _Images:
    def __init__(self, gate: asyncio.Event, started: list[int]) -> None:
        self._gate = gate
        self._started = started

    async def generate_image(
        self,
        *,
        prompt: str,
        model: str | None,
        size: str,
        background: str | None,
    ) -> list[str]:
        del prompt, model, size, background
        self._started.append(1)
        await self._gate.wait()
        return ["https://cdn.example/image.png"]


@pytest.fixture
def limit_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDIA_MAX_CONCURRENT", "2")
    reset_settings_cache()
    reset_media_semaphore()


@pytest.mark.asyncio
async def test_two_images_run_and_the_third_waits(limit_two: None) -> None:
    gate = asyncio.Event()
    started: list[int] = []
    client = _Images(gate, started)
    first = asyncio.create_task(generate_image(client, "one", "model", "1024x1024"))
    second = asyncio.create_task(generate_image(client, "two", "model", "1024x1024"))
    third = asyncio.create_task(generate_image(client, "three", "model", "1024x1024"))
    for _ in range(50):
        if len(started) >= 2:
            break
        await asyncio.sleep(0.01)
    assert len(started) == 2
    assert len(inflight_media_tasks()) == 3
    gate.set()
    results = await asyncio.gather(first, second, third)
    assert results == [["https://cdn.example/image.png"]] * 3
    assert len(started) == 3
    assert inflight_media_tasks() == set()
