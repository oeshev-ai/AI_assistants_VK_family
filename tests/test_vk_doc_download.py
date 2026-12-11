"""Ссылка документа VK иногда отдаёт страницу, а не MP4."""

from __future__ import annotations

import io

import pytest

from app.vk.client import VkClient
from app.vk.types import Bot, File, message_from_api


def test_doc_attachment_keeps_refresh_id() -> None:
    message = message_from_api(
        {
            "id": 1,
            "peer_id": 5,
            "from_id": 5,
            "conversation_message_id": 2,
            "attachments": [
                {
                    "type": "doc",
                    "doc": {
                        "id": 9,
                        "owner_id": 5,
                        "access_key": "key",
                        "title": "clip.mp4",
                        "size": 4_000_000,
                        "url": "https://vk.com/doc5_9",
                    },
                }
            ],
        },
        Bot(client=None),  # type: ignore[arg-type]
    )
    assert message.document is not None
    assert message.document.doc_ref == "5_9_key"
    assert message.document.peer_id == 5
    assert message.document.cmid == 2


class _Plain:
    def __init__(self, content_type: str, body: bytes) -> None:
        self.seen: dict[str, str] = {}
        self._content_type = content_type
        self._body = body

    def stream(self, method: str, url: str, headers: dict[str, str] | None = None):
        self.seen["method"] = method
        self.seen["url"] = url
        self.seen["agent"] = (headers or {}).get("User-Agent", "")
        return _Response(self._content_type, self._body)


class _Response:
    def __init__(self, content_type: str, body: bytes) -> None:
        self.status_code = 200
        self.headers = {"content-type": content_type, "content-length": str(len(body))}
        self._body = body

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def aiter_bytes(self):
        yield self._body


@pytest.mark.asyncio
async def test_download_sends_browser_agent() -> None:
    plain = _Plain("text/html; charset=utf-8", b"<html>vk</html>")
    client = VkClient("token", plain=plain, rps=1000)
    buffer = io.BytesIO()
    await client.download("https://vk.com/doc1_2", buffer)
    assert buffer.getvalue().startswith(b"<html")
    assert "Mozilla" in plain.seen["agent"]


class _API:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def download(
        self, url: str, dest: object, *, max_bytes: int | None = None
    ) -> None:
        self.urls.append(url)
        write = getattr(dest, "write")
        if url.endswith("bad"):
            write(b"<html><body>no file</body></html>")
            return
        write(b"\x00\x00\x00\x18ftypisom" + b"m" * 64)

    async def call(self, method: str, **params: object) -> list[dict[str, str]]:
        assert method == "docs.getById"
        assert params["docs"] == "5_9_key"
        return [{"url": "https://cdn/good"}]


@pytest.mark.asyncio
async def test_broken_mp4_is_refetched_by_doc_id() -> None:
    api = _API()
    bot = Bot(api)  # type: ignore[arg-type]
    sent = await bot.download(
        File(
            "https://cdn/bad",
            file_name="clip.mp4",
            file_size=80,
            doc_ref="5_9_key",
        )
    )
    assert sent.getvalue().startswith(b"\x00\x00\x00\x18ftyp")
    assert api.urls == ["https://cdn/bad", "https://cdn/good"]


class _PageAPI:
    def __init__(self) -> None:
        self.urls: list[str] = []
        self.methods: list[str] = []

    async def download(
        self, url: str, dest: object, *, max_bytes: int | None = None
    ) -> None:
        self.urls.append(url)
        write = getattr(dest, "write")
        if "userapi.com" in url:
            write(b"\x00\x00\x00\x18ftypisom" + b"m" * 64)
            return
        write(b'<html>"https:\\/\\/psv4.userapi.com\\/s\\/v1\\/clip.mp4"</html>')

    async def call(self, method: str, **params: object) -> dict[str, object]:
        self.methods.append(method)
        if method == "messages.getByConversationMessageId":
            assert params["peer_id"] == 5
            assert params["conversation_message_ids"] == "2"
            return {
                "items": [
                    {
                        "attachments": [
                            {
                                "type": "doc",
                                "doc": {
                                    "title": "clip.mp4",
                                    "url": "https://psv4.userapi.com/from-api.mp4",
                                },
                            }
                        ]
                    }
                ]
            }
        return {}


@pytest.mark.asyncio
async def test_viewer_page_uses_embedded_cdn_link() -> None:
    api = _PageAPI()
    sent = await Bot(api).download(  # type: ignore[arg-type]
        File("https://vk.com/doc5_9?hash=abc", file_name="clip.mp4", file_size=80)
    )
    assert sent.getvalue().startswith(b"\x00\x00\x00\x18ftyp")
    assert api.urls[0].startswith("https://vk.com/doc5_9")
    assert "dl=1" in api.urls[0]
    assert "psv4.userapi.com" in api.urls[1]


@pytest.mark.asyncio
async def test_message_refresh_returns_direct_file_url() -> None:
    api = _PageAPI()

    async def _page(url: str, dest: object, *, max_bytes: int | None = None) -> None:
        api.urls.append(url)
        write = getattr(dest, "write")
        if "from-api" in url:
            write(b"\x00\x00\x00\x18ftypisom" + b"m" * 64)
            return
        write(b"<html><body>viewer</body></html>")

    api.download = _page  # type: ignore[method-assign]
    sent = await Bot(api).download(  # type: ignore[arg-type]
        File(
            "https://vk.com/doc5_9",
            file_name="clip.mp4",
            file_size=80,
            peer_id=5,
            cmid=2,
        )
    )
    assert sent.getvalue().startswith(b"\x00\x00\x00\x18ftyp")
    assert "messages.getByConversationMessageId" in api.methods
    assert any("from-api" in url for url in api.urls)
