"""Guards for large-upload STT: rate limit, mime, and transcript delivery."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import app.bot.runtime as runtime
import app.bot.upload_flow as upload_flow
from app.bot.constants import MSG_UPLOAD_PROCESS_FAILED
from app.bot.vk_text import MAX_TEXT_SAFE, split_max_text
from app.infra.rate_limiter import rate_limiter
from app.llm.errors import AssistAIError
from app.llm.media_api import TranscriptionResult
from app.media.media_utils import MediaProcessingError
from app.storage.s3_storage import TRANSCRIPT_URL_SECONDS, S3StorageError
from app.storage.upload_sessions import UploadSession
from app.vk.errors import SendMessage, VkNetworkError

_TRANSCRIPT_URL = (
    "https://storage.yandexcloud.net/bucket/transcripts/a.txt?X-Amz-Signature=abc"
)


@pytest.mark.asyncio
async def test_upload_process_respects_media_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime._upload_process_sem = asyncio.Semaphore(2)
    session = UploadSession(
        upload_id="u1",
        token="t",
        chat_id=10,
        user_id=42,
        purpose="transcribe",
        media_kind="audio",
        status="uploaded",
        created_at=0.0,
        expires_at=9999.0,
        object_key="uploads/u1.bin",
        filename="a.mp3",
        mime_type="audio/mpeg",
        file_size=12_000,
    )
    bot: Any = SimpleNamespace(send_message=AsyncMock())
    store: Any = SimpleNamespace(update=AsyncMock())
    storage: Any = SimpleNamespace(
        config=SimpleNamespace(max_upload_mb=64),
        download_file=AsyncMock(),
        delete_object=AsyncMock(),
    )
    monkeypatch.setattr(
        rate_limiter, "check_media_limit", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(rate_limiter, "get_retry_after", AsyncMock(return_value=30.0))

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=MagicMock(),
        assistant_storage=MagicMock(),
        store=store,
        storage=storage,
        session=session,
    )

    assert session.status == "failed"
    assert session.error == "rate_limited"
    storage.download_file.assert_not_called()
    storage.delete_object.assert_awaited_once_with("uploads/u1.bin")
    bot.send_message.assert_awaited()


def _uploaded_session(*, file_size: int, user_id: int) -> UploadSession:
    return UploadSession(
        upload_id="u-size",
        token="t",
        chat_id=10,
        user_id=user_id,
        purpose="transcribe",
        media_kind="video",
        status="uploaded",
        created_at=0.0,
        expires_at=9999.0,
        object_key="uploads/big.bin",
        filename="clip.mp4",
        mime_type="video/mp4",
        file_size=file_size,
    )


@pytest.mark.asyncio
async def test_verified_mime_skips_second_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime._upload_process_sem = asyncio.Semaphore(2)
    user_id = 717171
    session = _uploaded_session(file_size=1200, user_id=user_id)
    session.verified_mime = session.mime_type
    probe = AsyncMock(return_value=True)
    bot: Any = SimpleNamespace(
        send_message=AsyncMock(
            return_value=SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())
        ),
        send_chat_action=AsyncMock(),
    )
    store: Any = SimpleNamespace(update=AsyncMock())
    storage: Any = SimpleNamespace(
        config=SimpleNamespace(max_upload_mb=512),
        download_file=AsyncMock(),
        delete_object=AsyncMock(),
    )
    monkeypatch.setattr(rate_limiter, "check_media_limit", AsyncMock(return_value=True))
    monkeypatch.setattr("app.media.file_magic.mime_compatible", probe)
    prepare_audio = AsyncMock(return_value=[(b"mp3", "audio.mp3")])
    monkeypatch.setattr(upload_flow, "prepare_audio_file_for_stt", prepare_audio)
    monkeypatch.setattr(
        "app.media.media_utils.audio_duration_seconds",
        AsyncMock(return_value=10.0),
    )
    monkeypatch.setattr(
        upload_flow.job_queue,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="",
                cost_usd=0.01,
                cost_rub=0.8,
                cost_source="cost_rub",
                provider_id="proxyapi",
                model="whisper-1",
            )
        ),
    )
    monkeypatch.setattr(upload_flow, "_delete_chat_messages", AsyncMock())

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=MagicMock(append_messages=AsyncMock(), max_length=10),
        assistant_storage=MagicMock(),
        store=store,
        storage=storage,
        session=session,
    )
    probe.assert_not_called()
    prepare_audio.assert_awaited()


@pytest.mark.asyncio
async def test_upload_status_deleted_when_processing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime._upload_process_sem = asyncio.Semaphore(2)
    session = _uploaded_session(file_size=12_000, user_id=7)
    status = SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())
    bot: Any = SimpleNamespace(
        send_message=AsyncMock(return_value=status),
        send_chat_action=AsyncMock(),
    )
    store: Any = SimpleNamespace(update=AsyncMock())
    storage: Any = SimpleNamespace(
        config=SimpleNamespace(max_upload_mb=64),
        download_file=AsyncMock(side_effect=AssistAIError("s3 down")),
        delete_object=AsyncMock(),
    )
    monkeypatch.setattr(rate_limiter, "check_media_limit", AsyncMock(return_value=True))

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=MagicMock(),
        assistant_storage=MagicMock(),
        store=store,
        storage=storage,
        session=session,
    )

    assert session.status == "failed"
    status.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_prepare_deletes_the_downloaded_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime._upload_process_sem = asyncio.Semaphore(2)
    session = _uploaded_session(file_size=12_000, user_id=7)
    session.verified_mime = session.mime_type
    status = SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())
    downloaded: list[Path] = []

    async def _download(_key: str, dest: Path, **_kwargs: object) -> None:
        dest.write_bytes(b"not-a-container")
        downloaded.append(dest)

    async def _prepare(path: Path, **_kwargs: object) -> None:
        assert path.is_file()
        raise MediaProcessingError("битый контейнер")

    bot: Any = SimpleNamespace(
        send_message=AsyncMock(return_value=status),
        send_chat_action=AsyncMock(),
    )
    store: Any = SimpleNamespace(update=AsyncMock())
    storage: Any = SimpleNamespace(
        config=SimpleNamespace(max_upload_mb=64),
        download_file=AsyncMock(side_effect=_download),
        delete_object=AsyncMock(),
    )
    monkeypatch.setattr(rate_limiter, "check_media_limit", AsyncMock(return_value=True))
    monkeypatch.setattr(upload_flow, "prepare_audio_file_for_stt", _prepare)

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=MagicMock(),
        assistant_storage=MagicMock(),
        store=store,
        storage=storage,
        session=session,
    )

    assert downloaded
    assert not downloaded[0].exists()
    assert session.status == "failed"
    assert session.error == "битый контейнер"


@pytest.mark.asyncio
async def test_upload_progress_names_each_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime._upload_process_sem = asyncio.Semaphore(2)
    session = _uploaded_session(file_size=1200, user_id=818181)
    session.media_kind = "audio"
    session.filename = "talk.mp3"
    session.mime_type = "audio/mpeg"
    session.verified_mime = session.mime_type
    status = SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())
    bot: Any = SimpleNamespace(
        send_message=AsyncMock(return_value=status),
        send_chat_action=AsyncMock(),
    )

    async def _download(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(0)

    store: Any = SimpleNamespace(update=AsyncMock())
    storage: Any = SimpleNamespace(
        config=SimpleNamespace(max_upload_mb=512),
        download_file=AsyncMock(side_effect=_download),
        delete_object=AsyncMock(),
    )
    monkeypatch.setattr(rate_limiter, "check_media_limit", AsyncMock(return_value=True))
    monkeypatch.setattr(
        upload_flow,
        "prepare_audio_file_for_stt",
        AsyncMock(return_value=[(b"mp3", f"part{i}.mp3") for i in range(5)]),
    )
    monkeypatch.setattr(
        "app.media.media_utils.audio_duration_seconds",
        AsyncMock(return_value=10.0),
    )
    monkeypatch.setattr(
        upload_flow.job_queue,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="",
                cost_usd=0.01,
                cost_rub=0.8,
                cost_source="cost_rub",
                provider_id="proxyapi",
                model="whisper-1",
            )
        ),
    )
    monkeypatch.setattr(upload_flow, "_delete_chat_messages", AsyncMock())

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=MagicMock(),
        assistant_storage=MagicMock(),
        store=store,
        storage=storage,
        session=session,
    )

    opened = bot.send_message.await_args_list[0].args[1]
    assert "Скачиваю" in opened
    edited = [call.args[0] for call in status.edit_text.await_args_list]
    assert any("Готовлю аудио" in text for text in edited)
    assert "Файл «talk.mp3» получен. Часть 2 из 5…" in edited
    assert "Файл «talk.mp3» получен. Часть 5 из 5…" in edited
    bot.send_chat_action.assert_awaited()


def _telegram_down(chat_id: int = 10) -> VkNetworkError:
    return VkNetworkError(
        method=SendMessage(chat_id=chat_id, text="x"),
        message="Server disconnected",
    )


def _patch_paid_transcript(
    monkeypatch: pytest.MonkeyPatch,
    *,
    text: str,
    keep: bool,
) -> tuple[UploadSession, Any, SimpleNamespace]:
    """Сессия доходит до отправки transcript.txt. keep — ответ бакета доставки."""
    runtime._upload_process_sem = asyncio.Semaphore(2)
    session = _uploaded_session(file_size=1200, user_id=919191)
    session.media_kind = "audio"
    session.filename = "talk.mp3"
    session.mime_type = "audio/mpeg"
    session.verified_mime = session.mime_type
    topic = SimpleNamespace(
        ensure_active=AsyncMock(return_value="topic"),
        append_messages=AsyncMock(),
        max_length=20,
    )
    status = SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())
    bot: Any = SimpleNamespace(
        send_message=AsyncMock(return_value=status),
        send_document=AsyncMock(side_effect=_telegram_down()),
        send_chat_action=AsyncMock(),
        delete_message=AsyncMock(),
    )
    store: Any = SimpleNamespace(update=AsyncMock())
    storage: Any = SimpleNamespace(
        config=SimpleNamespace(max_upload_mb=512),
        download_file=AsyncMock(),
        delete_object=AsyncMock(),
        upload_bytes=AsyncMock(),
        ensure_transcript_lifecycle=AsyncMock(),
        create_presigned_get=AsyncMock(return_value=_TRANSCRIPT_URL),
    )
    monkeypatch.setattr(rate_limiter, "check_media_limit", AsyncMock(return_value=True))
    monkeypatch.setattr(
        upload_flow,
        "prepare_audio_file_for_stt",
        AsyncMock(return_value=[(b"mp3", "talk.mp3")]),
    )
    monkeypatch.setattr(
        "app.media.media_utils.audio_duration_seconds",
        AsyncMock(return_value=10.0),
    )
    monkeypatch.setattr(
        upload_flow.job_queue,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text=text,
                cost_usd=0.01,
                cost_rub=0.8,
                cost_source="cost_rub",
                provider_id="proxyapi",
                model="whisper-1",
            )
        ),
    )
    monkeypatch.setattr(upload_flow, "_delete_chat_messages", AsyncMock())
    monkeypatch.setattr(
        "app.bot.file_retry.keep_paid_bytes", AsyncMock(return_value=keep)
    )
    assistant_storage = SimpleNamespace(
        get_active_assistant=AsyncMock(return_value=SimpleNamespace(id="asst"))
    )
    return (
        session,
        bot,
        SimpleNamespace(
            topic=topic,
            store=store,
            storage=storage,
            assistant_storage=assistant_storage,
            status=status,
        ),
    )


@pytest.mark.asyncio
async def test_unkept_transcript_reaches_chat_and_session_stays_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "оплаченный текст"
    session, bot, parts = _patch_paid_transcript(monkeypatch, text=text, keep=False)

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=parts.topic,
        assistant_storage=parts.assistant_storage,
        store=parts.store,
        storage=parts.storage,
        session=session,
    )

    sent = [call.args[1] for call in bot.send_message.await_args_list]
    assert text in sent
    assert runtime._PAID_TRANSCRIPT_INTRO in sent
    assert MSG_UPLOAD_PROCESS_FAILED not in sent
    assert session.status == "done"
    assert session.error is None
    stored = parts.topic.append_messages.await_args.args[3][1]["content"]
    assert "отправлена текстом" in stored
    assert text not in stored
    parts.storage.upload_bytes.assert_not_awaited()
    parts.storage.ensure_transcript_lifecycle.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejected_transcript_history_is_an_excerpt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "а" * (MAX_TEXT_SAFE * 5 + 50)
    session, bot, parts = _patch_paid_transcript(monkeypatch, text=text, keep=False)
    opened = {"done": False}

    async def _send_message(_chat_id: int, _payload: str) -> object:
        if not opened["done"]:
            opened["done"] = True
            return parts.status
        raise _telegram_down()

    bot.send_message = AsyncMock(side_effect=_send_message)

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=parts.topic,
        assistant_storage=parts.assistant_storage,
        store=parts.store,
        storage=parts.storage,
        session=session,
    )

    assert session.status == "done"
    assert session.error is None
    stored = parts.topic.append_messages.await_args.args[3][1]["content"]
    assert text not in stored
    assert text[:80] in stored
    assert len(stored) < runtime._TRANSCRIPT_HISTORY_CHARS + 400
    assert "ссылка в чате" not in stored
    assert _TRANSCRIPT_URL not in stored
    assert "не лёг" in stored
    parked = parts.storage.upload_bytes.await_args.kwargs
    assert parked["data"] == text.encode()
    assert parked["object_key"].startswith("transcripts/")
    assert parked["object_key"].endswith("/transcript.txt")
    assert parked["object_key"] != session.object_key
    dropped = [call.args[0] for call in parts.storage.delete_object.await_args_list]
    assert parked["object_key"] in dropped
    assert MSG_UPLOAD_PROCESS_FAILED not in {
        call.args[1] for call in bot.send_message.await_args_list if len(call.args) > 1
    }


@pytest.mark.asyncio
async def test_unkept_transcript_chat_stops_after_five_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "".join(f"#{index:02d}#" + ("x" * (MAX_TEXT_SAFE - 4)) for index in range(6))
    session, bot, parts = _patch_paid_transcript(monkeypatch, text=text, keep=False)

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=parts.topic,
        assistant_storage=parts.assistant_storage,
        store=parts.store,
        storage=parts.storage,
        session=session,
    )

    chunks = split_max_text(text, MAX_TEXT_SAFE)
    sent = [call.args[1] for call in bot.send_message.await_args_list]
    assert chunks[0] in sent
    assert chunks[runtime._TRANSCRIPT_CHAT_CHUNKS - 1] in sent
    assert chunks[runtime._TRANSCRIPT_CHAT_CHUNKS] not in sent
    assert any(
        runtime._PAID_TRANSCRIPT_MORE in item and _TRANSCRIPT_URL in item
        for item in sent
    )
    stored = parts.topic.append_messages.await_args.args[3][1]["content"]
    assert text not in stored
    assert _TRANSCRIPT_URL not in stored
    assert "ссылка в чате" in stored
    assert len(stored) < runtime._TRANSCRIPT_HISTORY_CHARS + 400
    parked = parts.storage.upload_bytes.await_args.kwargs
    assert parked["data"] == text.encode()
    assert parked["object_key"].startswith("transcripts/")
    parts.storage.create_presigned_get.assert_awaited_once()
    assert (
        parts.storage.create_presigned_get.await_args.kwargs["expires_in"]
        == TRANSCRIPT_URL_SECONDS
    )
    parts.storage.ensure_transcript_lifecycle.assert_awaited_once()
    dropped = [call.args[0] for call in parts.storage.delete_object.await_args_list]
    assert parked["object_key"] not in dropped
    assert session.status == "done"


@pytest.mark.asyncio
async def test_unkept_transcript_without_link_does_not_keep_the_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "я" * (MAX_TEXT_SAFE * 5 + 50)
    session, bot, parts = _patch_paid_transcript(monkeypatch, text=text, keep=False)
    parts.storage.create_presigned_get = AsyncMock(
        side_effect=S3StorageError("Не удалось создать ссылку скачивания")
    )

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=parts.topic,
        assistant_storage=parts.assistant_storage,
        store=parts.store,
        storage=parts.storage,
        session=session,
    )

    sent = [call.args[1] for call in bot.send_message.await_args_list]
    assert runtime._PAID_TRANSCRIPT_MORE_UNSTORED in sent
    assert not any(runtime._PAID_TRANSCRIPT_MORE in item for item in sent)
    parked = parts.storage.upload_bytes.await_args.kwargs["object_key"]
    dropped = [call.args[0] for call in parts.storage.delete_object.await_args_list]
    assert parked in dropped
    stored = parts.topic.append_messages.await_args.args[3][1]["content"]
    assert "не лёг" in stored
    assert session.status == "done"


@pytest.mark.asyncio
async def test_unkept_transcript_is_not_parked_when_lifecycle_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "я" * (MAX_TEXT_SAFE * 5 + 50)
    session, bot, parts = _patch_paid_transcript(monkeypatch, text=text, keep=False)
    parts.storage.ensure_transcript_lifecycle = AsyncMock(
        side_effect=S3StorageError("Не удалось задать срок хранения расшифровок")
    )

    await runtime._process_s3_upload_session(
        bot=bot,
        assistant=MagicMock(),
        topic_storage=parts.topic,
        assistant_storage=parts.assistant_storage,
        store=parts.store,
        storage=parts.storage,
        session=session,
    )

    sent = [call.args[1] for call in bot.send_message.await_args_list]
    assert runtime._PAID_TRANSCRIPT_MORE_UNSTORED in sent
    parts.storage.upload_bytes.assert_not_awaited()
    assert session.status == "done"
