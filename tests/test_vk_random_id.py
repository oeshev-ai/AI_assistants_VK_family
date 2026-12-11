"""random_id не ноль, уникален, и повтор messages.send шлёт тот же."""

from __future__ import annotations

import httpx
import pytest

from app.vk.client import VkClient, new_random_id


def test_random_id_is_nonzero_and_unique() -> None:
    values = {new_random_id() for _ in range(50)}
    assert 0 not in values
    assert len(values) > 1
    assert all(1 <= item <= 0x7FFFFFFF for item in values)


@pytest.mark.asyncio
async def test_send_retries_with_the_same_random_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.vk.client.asyncio.sleep", _no_sleep)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode()
        if "random_id=" in body:
            for part in body.split("&"):
                if part.startswith("random_id="):
                    seen.append(part.split("=", 1)[1])
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={"error": {"error_code": 6, "error_msg": "Too many requests"}},
            )
        return httpx.Response(
            200,
            json={
                "response": [
                    {
                        "peer_id": 5,
                        "message_id": 9,
                        "conversation_message_id": 3,
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    api = httpx.AsyncClient(transport=transport, base_url="https://api.vk.com/method")
    client = VkClient("token", group_id=1, api=api, rps=1000)
    try:
        sent = await client.send_message(5, {"text": "hi", "random_id": 42})
    finally:
        await client.aclose()
    assert seen == ["42", "42"]
    assert sent["conversation_message_id"] == 3
