"""Вложения VK: фото, документ, голос, видео-подсказка, альбом."""

from __future__ import annotations

from app.vk.types import Bot, message_from_api


def _message(
    attachments: list[dict[str, object]], **extra: object
) -> dict[str, object]:
    body: dict[str, object] = {
        "id": 11,
        "peer_id": 5,
        "from_id": 5,
        "conversation_message_id": 8,
        "text": "смотри",
        "attachments": attachments,
    }
    body.update(extra)
    return body


def test_send_result_uses_conversation_message_id() -> None:
    message = message_from_api(
        {
            "peer_id": 5,
            "message_id": 500,
            "conversation_message_id": 7,
            "text": "Память",
        },
        Bot(client=None),  # type: ignore[arg-type]
    )
    assert message.message_id == 7
    assert message.conversation_message_id == 7


def test_photo_doc_and_voice() -> None:
    raw = _message(
        [
            {
                "type": "photo",
                "photo": {
                    "sizes": [
                        {"url": "https://cdn/s.jpg", "width": 10, "height": 10},
                        {"url": "https://cdn/w.jpg", "width": 100, "height": 80},
                    ]
                },
            },
            {
                "type": "doc",
                "doc": {"url": "https://cdn/a.pdf", "size": 40, "title": "a.pdf"},
            },
            {
                "type": "audio_message",
                "audio_message": {"link_ogg": "https://cdn/v.ogg", "duration": 4},
            },
        ]
    )
    message = message_from_api(raw, Bot(client=None))  # type: ignore[arg-type]
    assert message.photo is not None
    assert message.photo[0].file_id == "https://cdn/w.jpg"
    assert message.document is not None and message.document.file_size == 40
    assert message.document.doc_ref == ""
    assert message.voice is not None and message.voice.duration == 4
    assert message.caption == "смотри"


def test_video_hint_and_album_id() -> None:
    video = message_from_api(
        _message([{"type": "video", "video": {"id": 1}}]),
        Bot(client=None),  # type: ignore[arg-type]
    )
    assert video.unsupported and "файлом" in video.unsupported
    album = message_from_api(
        _message(
            [
                {"type": "photo", "photo": {"sizes": [{"url": "https://cdn/a.jpg"}]}},
                {"type": "photo", "photo": {"sizes": [{"url": "https://cdn/b.jpg"}]}},
            ]
        ),
        Bot(client=None),  # type: ignore[arg-type]
    )
    assert album.photo is not None and len(album.photo) == 2
    assert album.media_group_id == "8"


def test_several_documents_all_survive() -> None:
    message = message_from_api(
        _message(
            [
                {
                    "type": "doc",
                    "doc": {"url": "https://cdn/a.pdf", "size": 1, "title": "a.pdf"},
                },
                {
                    "type": "doc",
                    "doc": {"url": "https://cdn/b.txt", "size": 2, "title": "b.txt"},
                },
            ]
        ),
        Bot(client=None),  # type: ignore[arg-type]
    )
    assert [item.file_name for item in message.documents] == ["a.pdf", "b.txt"]
    assert message.document is not None and message.document.file_name == "a.pdf"


def test_start_payload() -> None:
    message = message_from_api(
        _message([], text="Начать", payload='{"command":"start"}'),
        Bot(client=None),  # type: ignore[arg-type]
    )
    assert message.text == "/start"
