"""JSON-over-HTTP клиент api.vk.com.

Загрузка байтов на upload-сервер не занимает токен-бакет.
``getUploadServer`` и ``save`` идут через ``call`` и троттлятся.
"""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from typing import Any

import httpx
import structlog

from app.vk.errors import (
    VkAuthError,
    VkBadRequest,
    VkError,
    VkFloodError,
    VkNetworkError,
    VkPermissionError,
    error_from_payload,
)
from app.vk.sslutil import api_ssl_context

logger = structlog.get_logger("vk.client")

API_BASE = "https://api.vk.com/method"
# Без браузерного агента userapi часто отдаёт HTML вместо файла.
_DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}
_DEFAULT_RPS = 20.0
_MAX_ATTEMPTS = 5
_BACKOFF_CAP = 8.0


def new_random_id() -> int:
    """int32 без нуля. Один и тот же id повторяет ``messages.send`` при ретрае."""
    value = uuid.uuid4().int & 0x7FFFFFFF
    return value or 1


class _TokenBucket:
    """Ёмкость равна rps: пачка из rps вызовов проходит сразу."""

    def __init__(self, rps: float) -> None:
        self.rps = rps
        self.capacity = rps
        self.tokens = rps
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def take(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self.updated
            self.updated = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rps)
            if self.tokens >= 1:
                self.tokens -= 1
                return
            wait = (1 - self.tokens) / self.rps
            await asyncio.sleep(wait)
            self.updated = time.monotonic()
            self.tokens = 0


def _pause(attempt: int) -> float:
    """``0.5 * 2^n`` плюс дрожание, потолок 8 с. ``attempt`` с нуля."""
    base = min(_BACKOFF_CAP, 0.5 * (2**attempt))
    return min(_BACKOFF_CAP, base + random.uniform(0, 0.25))


class VkClient:
    """Долгоживущий клиент одного сообщества."""

    def __init__(
        self,
        token: str,
        *,
        group_id: int = 0,
        api_version: str = "5.199",
        rps: float | None = None,
        api: httpx.AsyncClient | None = None,
        plain: httpx.AsyncClient | None = None,
    ) -> None:
        self.token = token
        self.group_id = int(group_id)
        self.api_version = api_version
        verify = api_ssl_context()
        self._owns_api = api is None
        self._owns_plain = plain is None
        self._api = api or httpx.AsyncClient(
            base_url=API_BASE,
            verify=verify,
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
        self._plain = plain or httpx.AsyncClient(
            verify=verify,
            timeout=httpx.Timeout(120.0, connect=10.0),
            follow_redirects=True,
        )
        rate = _DEFAULT_RPS if rps is None else float(rps)
        self._bucket = _TokenBucket(rate)

    async def aclose(self) -> None:
        if self._owns_api:
            await self._api.aclose()
        if self._owns_plain:
            await self._plain.aclose()

    async def call(self, method: str, **params: Any) -> Any:
        """POST ``method``. Повторяет 6/9, сеть и 5xx. ``random_id`` не меняется."""
        random_id = params.pop("_random_id", None)
        if method == "messages.send" and params.get("random_id") in (None, "", 0, "0"):
            params["random_id"] = random_id or new_random_id()
        last: VkError | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                return await self._call_once(method, params)
            except VkFloodError as exc:
                last = exc
                delay = _pause(attempt)
                exc.retry_hint = delay
                exc.retry_after = int(delay) or 1
                logger.warning(
                    "vk_flood",
                    method=method,
                    error_code=exc.error_code,
                    pause=round(delay, 3),
                    attempt=attempt + 1,
                )
                if attempt + 1 >= _MAX_ATTEMPTS:
                    break
                await asyncio.sleep(delay)
            except VkNetworkError as exc:
                last = exc
                delay = _pause(attempt)
                logger.warning(
                    "vk_retry",
                    method=method,
                    pause=round(delay, 3),
                    attempt=attempt + 1,
                    error=str(exc),
                )
                if attempt + 1 >= _MAX_ATTEMPTS:
                    break
                await asyncio.sleep(delay)
            except VkPermissionError:
                raise
            except VkAuthError:
                raise
        assert last is not None
        raise last

    async def _call_once(self, method: str, params: dict[str, Any]) -> Any:
        await self._bucket.take()
        form = {
            key: value
            for key, value in params.items()
            if value is not None and not str(key).startswith("_")
        }
        form["access_token"] = self.token
        form["v"] = self.api_version
        try:
            response = await self._api.post(f"/{method}", data=form)
        except httpx.TimeoutException as exc:
            raise VkNetworkError(str(exc)) from exc
        except httpx.TransportError as exc:
            raise VkNetworkError(str(exc)) from exc
        if response.status_code >= 500 or response.status_code in {408, 425}:
            raise VkNetworkError(f"HTTP {response.status_code}")
        if response.status_code >= 400:
            raise VkBadRequest(response.text[:500], code=str(response.status_code))
        try:
            body = response.json()
        except ValueError as exc:
            raise VkBadRequest("response is not json") from exc
        if not isinstance(body, dict):
            raise VkBadRequest("response is not an object")
        error = body.get("error")
        if isinstance(error, dict):
            api_error = error_from_payload(error, method=method)
            raise api_error
        return body.get("response")

    async def post_upload(
        self,
        url: str,
        field: str,
        filename: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        """Байты на upload-сервер. Бакет API не занимает."""
        try:
            response = await self._plain.post(
                url,
                files={field: (filename or "file.bin", data, content_type)},
            )
        except httpx.TimeoutException as exc:
            raise VkNetworkError(str(exc)) from exc
        except httpx.TransportError as exc:
            raise VkNetworkError(str(exc)) from exc
        if response.status_code >= 500:
            raise VkNetworkError(f"HTTP {response.status_code}")
        if response.status_code >= 400:
            raise VkBadRequest(response.text[:500], code="upload.failed")
        if not response.content:
            return {}
        try:
            body = response.json()
        except ValueError as exc:
            raise VkBadRequest(
                "upload response is not json", code="upload.json"
            ) from exc
        if isinstance(body, dict) and body.get("error"):
            raise VkBadRequest(str(body.get("error")), code="upload.failed")
        return body if isinstance(body, dict) else {}

    async def send_message(self, chat_id: int, body: dict[str, Any]) -> dict[str, Any]:
        """``messages.send`` через ``peer_ids``, чтобы в ответе был cmid."""
        peer_id = int(chat_id)
        random_id = int(body.get("random_id") or new_random_id())
        params: dict[str, Any] = {
            "peer_ids": str(peer_id),
            "random_id": random_id,
            "dont_parse_links": 1,
            "group_id": self.group_id or None,
            "_random_id": random_id,
        }
        text = body.get("text")
        if isinstance(text, str) and text:
            params["message"] = text
        keyboard = body.get("keyboard")
        if keyboard:
            params["keyboard"] = keyboard
        attachment = body.get("attachment")
        if attachment:
            params["attachment"] = attachment
        raw = await self.call("messages.send", **params)
        item = _send_item(raw, peer_id)
        error = item.get("error")
        if error:
            raise VkPermissionError(str(error), code="send.peer")
        cmid = item.get("conversation_message_id") or item.get("message_id") or 0
        message_id = item.get("message_id") or cmid
        return {
            "peer_id": peer_id,
            "message_id": int(message_id),
            "conversation_message_id": int(cmid),
            "text": text if isinstance(text, str) else "",
        }

    async def edit_message(
        self,
        peer_id: int,
        conversation_message_id: int,
        body: dict[str, Any],
    ) -> None:
        params: dict[str, Any] = {
            "peer_id": int(peer_id),
            "conversation_message_id": int(conversation_message_id),
            "group_id": self.group_id or None,
            "dont_parse_links": 1,
        }
        text = body.get("text")
        if isinstance(text, str):
            params["message"] = text
        if "keyboard" in body:
            params["keyboard"] = body.get("keyboard") or ""
        if body.get("attachment"):
            params["attachment"] = body["attachment"]
        if "keep_snippets" in body:
            params["keep_snippets"] = body["keep_snippets"]
        await self.call("messages.edit", **params)

    async def delete_messages(self, peer_id: int, cmids: list[int]) -> None:
        if not cmids:
            return
        await self.call(
            "messages.delete",
            peer_id=int(peer_id),
            cmids=",".join(str(int(item)) for item in cmids),
            delete_for_all=1,
            group_id=self.group_id or None,
        )

    async def set_activity(self, peer_id: int, activity: str = "typing") -> None:
        await self.call(
            "messages.setActivity",
            peer_id=int(peer_id),
            type=activity,
            group_id=self.group_id or None,
        )

    async def send_message_event_answer(
        self,
        event_id: str,
        user_id: int,
        peer_id: int,
        event_data: str,
    ) -> None:
        await self.call(
            "messages.sendMessageEventAnswer",
            event_id=event_id,
            user_id=int(user_id),
            peer_id=int(peer_id),
            event_data=event_data,
        )

    async def get_longpoll_server(self) -> dict[str, Any]:
        raw = await self.call("groups.getLongPollServer", group_id=self.group_id)
        if not isinstance(raw, dict):
            raise VkBadRequest("long poll server missing", code="longpoll")
        return raw

    async def poll_once(
        self,
        server: str,
        key: str,
        ts: str | int,
        *,
        wait: int = 25,
    ) -> dict[str, Any]:
        """Long Poll ``a_check``. Не метод API и не занимает бакет."""
        url = server if str(server).startswith("http") else f"https://{server}"
        try:
            response = await self._plain.get(
                url,
                params={"act": "a_check", "key": key, "ts": ts, "wait": wait},
                timeout=httpx.Timeout(wait + 15.0, connect=10.0),
            )
        except httpx.TimeoutException as exc:
            raise VkNetworkError(str(exc)) from exc
        except httpx.TransportError as exc:
            raise VkNetworkError(str(exc)) from exc
        if response.status_code >= 500:
            raise VkNetworkError(f"HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise VkBadRequest("long poll is not json") from exc
        if not isinstance(body, dict):
            raise VkBadRequest("long poll is not an object")
        return body

    async def upload_photo(self, peer_id: int, data: bytes, filename: str) -> str:
        from app.vk.uploads import upload_photo

        return await upload_photo(self, peer_id, data, filename)

    async def upload_doc(self, peer_id: int, data: bytes, filename: str) -> str:
        from app.vk.uploads import upload_doc

        return await upload_doc(self, peer_id, data, filename, kind="doc")

    async def upload_audio_message(
        self, peer_id: int, data: bytes, filename: str
    ) -> str:
        from app.vk.uploads import upload_doc

        return await upload_doc(self, peer_id, data, filename, kind="audio_message")

    async def upload_video(self, data: bytes, filename: str) -> str:
        from app.vk.uploads import upload_video

        return await upload_video(self, data, filename)

    async def download(
        self,
        url: str,
        destination: Any,
        *,
        max_bytes: int | None = None,
    ) -> None:
        """Пишет ответ в ``destination`` по кускам, без второй копии в памяти."""
        if not str(url).startswith(("http://", "https://")):
            raise VkBadRequest("attachment url missing", code="attachment.url")
        limit = 25 * 1024 * 1024 if max_bytes is None else int(max_bytes)
        if limit <= 0:
            raise VkBadRequest("download limit invalid", code="attachment.limit")
        total = 0
        try:
            async with self._plain.stream(
                "GET", url, headers=_DOWNLOAD_HEADERS
            ) as response:
                if response.status_code >= 400:
                    raise VkBadRequest(
                        f"download {response.status_code}",
                        code="attachment.download",
                    )
                declared = response.headers.get("Content-Length")
                if declared is not None:
                    try:
                        if int(declared) > limit:
                            raise VkBadRequest(
                                "attachment too large",
                                code="attachment.too_large",
                            )
                    except ValueError:
                        pass
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > limit:
                        raise VkBadRequest(
                            "attachment too large",
                            code="attachment.too_large",
                        )
                    destination.write(chunk)
        except VkBadRequest:
            raise
        except httpx.TimeoutException as exc:
            raise VkNetworkError(str(exc)) from exc
        except httpx.TransportError as exc:
            raise VkNetworkError(str(exc)) from exc
        if total == 0:
            raise VkBadRequest("empty attachment", code="attachment.empty")


def _send_item(raw: Any, peer_id: int) -> dict[str, Any]:
    if isinstance(raw, list):
        for item in raw:
            if (
                isinstance(item, dict)
                and int(item.get("peer_id") or peer_id) == peer_id
            ):
                return item
        if raw and isinstance(raw[0], dict):
            return raw[0]
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, int):
        return {"message_id": raw, "conversation_message_id": raw, "peer_id": peer_id}
    return {}
