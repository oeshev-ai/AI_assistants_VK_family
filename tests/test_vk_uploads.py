"""Три шага загрузки, access_key и фолбэк видео в документ."""

from __future__ import annotations

from typing import Any

import pytest

from app.vk.errors import VkBadRequest
from app.vk.uploads import attachment_id, upload_doc, upload_photo, upload_video


class _Client:
    def __init__(self, calls: list[tuple[str, Any]]) -> None:
        self.calls = calls
        self.group_id = 7
        self.uploads: list[str] = []

    async def call(self, method: str, **params: Any) -> Any:
        self.calls.append((method, params))
        if method == "photos.getMessagesUploadServer":
            return {"upload_url": "https://upload.example/photo"}
        if method == "photos.saveMessagesPhoto":
            return [{"owner_id": -7, "id": 3, "access_key": "abc"}]
        if method == "docs.getMessagesUploadServer":
            return {"upload_url": "https://upload.example/doc"}
        if method == "docs.save":
            return {"type": "doc", "doc": {"owner_id": -7, "id": 8}}
        if method == "video.save":
            return {
                "upload_url": "https://upload.example/video",
                "owner_id": -7,
                "video_id": 4,
                "access_key": "vid",
            }
        return {}

    async def post_upload(
        self, url: str, field: str, filename: str, data: bytes, **_kwargs: object
    ) -> dict[str, str]:
        self.uploads.append(url)
        assert data
        if "photo" in url:
            return {"photo": "p", "server": "1", "hash": "h"}
        return {"file": "file-token"}


@pytest.mark.asyncio
async def test_photo_upload_keeps_access_key() -> None:
    client = _Client([])
    token = await upload_photo(client, 5, b"jpg", "a.jpg")
    assert token == "photo-7_3_abc"
    assert [name for name, _params in client.calls] == [
        "photos.getMessagesUploadServer",
        "photos.saveMessagesPhoto",
    ]
    assert client.uploads == ["https://upload.example/photo"]


@pytest.mark.asyncio
async def test_photo_upload_sends_image_content_type() -> None:
    seen: dict[str, str] = {}

    class _Typed(_Client):
        async def post_upload(
            self,
            url: str,
            field: str,
            filename: str,
            data: bytes,
            *,
            content_type: str = "application/octet-stream",
        ) -> dict[str, str]:
            seen["field"] = field
            seen["filename"] = filename
            seen["content_type"] = content_type
            return {"photo": "p", "server": "1", "hash": "h"}

    token = await upload_photo(_Typed([]), 5, b"\xff\xd8\xff\xd9", "image.png")
    assert token == "photo-7_3_abc"
    assert seen == {
        "field": "photo",
        "filename": "image.jpg",
        "content_type": "image/jpeg",
    }


@pytest.mark.asyncio
async def test_empty_photo_upload_is_rejected() -> None:
    class _Empty(_Client):
        async def post_upload(
            self, *_args: object, **_kwargs: object
        ) -> dict[str, str]:
            return {"photo": "[]", "server": "1", "hash": "h"}

    with pytest.raises(VkBadRequest, match="not accepted"):
        await upload_photo(_Empty([]), 5, b"\x89PNG\r\n\x1a\n", "a.png")


@pytest.mark.asyncio
async def test_audio_message_save_reads_nested_id() -> None:
    """docs.save для голоса кладёт id внутрь audio_message, не в корень."""

    class _Voice(_Client):
        async def call(self, method: str, **params: Any) -> Any:
            self.calls.append((method, params))
            if method == "docs.getMessagesUploadServer":
                assert params["type"] == "audio_message"
                return {"upload_url": "https://upload.example/voice"}
            if method == "docs.save":
                return {
                    "type": "audio_message",
                    "audio_message": {
                        "owner_id": 63603621,
                        "id": 42,
                        "access_key": "key",
                    },
                }
            return {}

    token = await upload_doc(
        _Voice([]), 63603621, b"OggSopus", "voice.ogg", kind="audio_message"
    )
    assert token == "doc63603621_42_key"


@pytest.mark.asyncio
async def test_doc_and_video_ids() -> None:
    client = _Client([])
    doc = await upload_doc(client, 5, b"pdf", "a.pdf", kind="doc")
    video = await upload_video(client, b"mp4", "a.mp4")
    assert doc == "doc-7_8"
    assert video == attachment_id("video", -7, 4, "vid")


@pytest.mark.asyncio
async def test_video_send_falls_back_to_doc(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.vk.errors import VkBadRequest
    from app.vk.types import Bot

    class _API:
        group_id = 1

        async def upload_video(self, data: bytes, filename: str) -> str:
            raise VkBadRequest("processing", code="upload")

        async def upload_doc(self, peer_id: int, data: bytes, filename: str) -> str:
            assert peer_id == 4
            assert filename.endswith(".mp4")
            return "doc1_2"

        async def send_message(
            self, chat_id: int, body: dict[str, object]
        ) -> dict[str, object]:
            assert body["attachment"] == "doc1_2"
            return {
                "peer_id": chat_id,
                "message_id": 1,
                "conversation_message_id": 1,
                "text": "",
            }

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.vk.uploads.VIDEO_PROCESS_PAUSE", 0)
    bot = Bot(_API())  # type: ignore[arg-type]
    sent = await bot.send_video(
        4, type("P", (), {"data": b"mp4", "filename": "a.mp4"})()
    )
    assert sent.conversation_message_id == 1


@pytest.mark.asyncio
async def test_video_auth_error_falls_back_to_doc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Код 5 запоминается: второй ролик уже не вызывает video.save."""
    import app.vk.types as vk_types
    from app.vk.errors import VkAuthError
    from app.vk.types import Bot

    calls: list[str] = []

    class _API:
        group_id = 1

        async def upload_video(self, data: bytes, filename: str) -> str:
            calls.append("video")
            raise VkAuthError("User authorization failed", code="5", error_code=5)

        async def upload_doc(self, peer_id: int, data: bytes, filename: str) -> str:
            calls.append("doc")
            assert data == b"mp4"
            assert filename == "clip.mp4"
            return "doc1_3"

        async def send_message(
            self, chat_id: int, body: dict[str, object]
        ) -> dict[str, object]:
            assert body["attachment"] == "doc1_3"
            return {
                "peer_id": chat_id,
                "message_id": 1,
                "conversation_message_id": 1,
                "text": "",
            }

    monkeypatch.setattr("app.vk.uploads.VIDEO_PROCESS_PAUSE", 0)
    monkeypatch.setattr(vk_types, "_VIDEO_SAVE_DENIED", False)
    bot = Bot(_API())  # type: ignore[arg-type]
    payload = type("P", (), {"data": b"mp4", "filename": "clip.mp4"})()
    try:
        first = await bot.send_video(4, payload)
        second = await bot.send_video(4, payload)
    finally:
        monkeypatch.setattr(vk_types, "_VIDEO_SAVE_DENIED", False)
    assert first.conversation_message_id == 1
    assert second.conversation_message_id == 1
    assert calls == ["video", "doc", "doc"]


@pytest.mark.asyncio
async def test_video_as_doc_skips_video_save(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import app.vk.types as vk_types
    from app.vk.types import Bot

    calls: list[str] = []

    class _API:
        group_id = 1

        async def upload_video(self, data: bytes, filename: str) -> str:
            calls.append("video")
            return "video1_1"

        async def upload_doc(self, peer_id: int, data: bytes, filename: str) -> str:
            calls.append("doc")
            return "doc1_4"

        async def send_message(
            self, chat_id: int, body: dict[str, object]
        ) -> dict[str, object]:
            return {
                "peer_id": chat_id,
                "message_id": 1,
                "conversation_message_id": 1,
                "text": "",
            }

    monkeypatch.setattr(vk_types, "_VIDEO_SAVE_DENIED", False)
    monkeypatch.setattr(
        "app.infra.settings.get_settings",
        lambda: SimpleNamespace(vk_video_as_doc=True),
    )
    bot = Bot(_API())  # type: ignore[arg-type]
    await bot.send_video(4, type("P", (), {"data": b"mp4", "filename": "clip.mp4"})())
    assert calls == ["doc"]


@pytest.mark.asyncio
async def test_voice_fallback_keeps_ogg_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.vk.errors import VkBadRequest
    from app.vk.types import Bot

    seen: dict[str, object] = {}

    class _API:
        group_id = 1

        async def upload_audio_message(
            self, peer_id: int, data: bytes, filename: str
        ) -> str:
            raise VkBadRequest("save response has no id", code="upload.save")

        async def upload_doc(self, peer_id: int, data: bytes, filename: str) -> str:
            seen["filename"] = filename
            seen["data"] = data
            return "doc1_9"

        async def send_message(
            self, chat_id: int, body: dict[str, object]
        ) -> dict[str, object]:
            assert body["attachment"] == "doc1_9"
            return {
                "peer_id": chat_id,
                "message_id": 1,
                "conversation_message_id": 1,
                "text": str(body.get("message") or ""),
            }

    async def _ogg(data: bytes) -> bytes:
        return b"OggS" + data

    monkeypatch.setattr("app.media.media_utils.to_opus_ogg", _ogg)
    bot = Bot(_API())  # type: ignore[arg-type]
    sent = await bot.send_voice(
        4, type("P", (), {"data": b"raw", "filename": "answer.ogg"})()
    )
    assert sent.conversation_message_id == 1
    assert seen["filename"] == "voice.ogg"
    assert seen["data"] == b"OggSraw"
