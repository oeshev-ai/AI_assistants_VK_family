"""Трёхшаговые загрузки вложений VK: сервер, байты, save."""

from __future__ import annotations

import json
from typing import Any

from app.vk.errors import VkBadRequest

# Пауза после video.save: VK обрабатывает ролик асинхронно.
VIDEO_PROCESS_PAUSE = 3.0


def attachment_id(kind: str, owner_id: int, media_id: int, access_key: str = "") -> str:
    """``photo{owner}_{id}`` или с ``_access_key``, если сервер его вернул."""
    token = f"{kind}{int(owner_id)}_{int(media_id)}"
    key = (access_key or "").strip()
    if key:
        return f"{token}_{key}"
    return token


def _saved_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        return raw[0]
    if isinstance(raw, dict):
        # docs.save кладёт голосовое в audio_message, обычный файл — в doc.
        for key in ("audio_message", "doc", "graffiti", "video", "photo"):
            nested = raw.get(key)
            if isinstance(nested, dict):
                return nested
        return raw
    raise VkBadRequest("save response is empty", code="upload.save")


def _from_saved(kind: str, raw: Any) -> str:
    obj = _saved_object(raw)
    owner = obj.get("owner_id")
    media = obj.get("id")
    if owner is None or media is None:
        raise VkBadRequest("save response has no id", code="upload.save")
    key = obj.get("access_key")
    return attachment_id(kind, int(owner), int(media), str(key or ""))


def _image_part(data: bytes, filename: str) -> tuple[str, str]:
    """Имя и Content-Type. Без типа картинки VK отвечает ``photo is undefined``."""
    name = filename or "photo.jpg"
    if data.startswith(b"\xff\xd8\xff"):
        mime, ext = "image/jpeg", ".jpg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime, ext = "image/png", ".png"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        mime, ext = "image/gif", ".gif"
    else:
        mime, ext = "image/jpeg", ".jpg"
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return f"{stem}{ext}", mime


def _photo_token(uploaded: dict[str, Any]) -> str:
    photo = uploaded.get("photo")
    if isinstance(photo, list | dict):
        photo = json.dumps(photo, ensure_ascii=False)
    if not isinstance(photo, str):
        photo = ""
    token = photo.strip()
    if not token or token in {"[]", "null", "undefined"}:
        raise VkBadRequest("photo upload was not accepted", code="upload.photo")
    return token


async def upload_photo(client: Any, peer_id: int, data: bytes, filename: str) -> str:
    meta = await client.call("photos.getMessagesUploadServer", peer_id=int(peer_id))
    url = str((meta or {}).get("upload_url") or "")
    if not url:
        raise VkBadRequest("photo upload url missing", code="upload.url")
    name, mime = _image_part(data, filename)
    uploaded = await client.post_upload(url, "photo", name, data, content_type=mime)
    if not isinstance(uploaded, dict):
        raise VkBadRequest("photo upload was not accepted", code="upload.photo")
    saved = await client.call(
        "photos.saveMessagesPhoto",
        photo=_photo_token(uploaded),
        server=uploaded.get("server"),
        hash=uploaded.get("hash"),
    )
    return _from_saved("photo", saved)


async def upload_doc(
    client: Any,
    peer_id: int,
    data: bytes,
    filename: str,
    *,
    kind: str,
) -> str:
    """``kind`` — ``doc`` или ``audio_message``."""
    meta = await client.call(
        "docs.getMessagesUploadServer",
        peer_id=int(peer_id),
        type=kind,
    )
    url = str((meta or {}).get("upload_url") or "")
    if not url:
        raise VkBadRequest("doc upload url missing", code="upload.url")
    uploaded = await client.post_upload(url, "file", filename or "file.bin", data)
    file_token = uploaded.get("file")
    if not file_token:
        raise VkBadRequest("doc upload file missing", code="upload.file")
    saved = await client.call("docs.save", file=file_token)
    return _from_saved("doc", saved)


async def upload_video(client: Any, data: bytes, filename: str) -> str:
    meta = await client.call(
        "video.save",
        group_id=client.group_id or None,
        name=filename or "video.mp4",
        is_private=1,
        wallpost=0,
    )
    if not isinstance(meta, dict):
        raise VkBadRequest("video save missing", code="upload.url")
    url = str(meta.get("upload_url") or "")
    if not url:
        raise VkBadRequest("video upload url missing", code="upload.url")
    await client.post_upload(url, "video_file", filename or "video.mp4", data)
    owner = meta.get("owner_id")
    media = meta.get("video_id")
    if owner is None or media is None:
        raise VkBadRequest("video id missing", code="upload.save")
    return attachment_id(
        "video",
        int(owner),
        int(media),
        str(meta.get("access_key") or ""),
    )
