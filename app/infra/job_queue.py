"""Медиа и разбор файлов в процессе бота, под общим семафором."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import structlog

from app.infra.request_user import bind_request_user
from app.llm.media_api import TranscriptionResult

logger = structlog.get_logger("job_queue")

T = TypeVar("T")

_inflight: set[asyncio.Task[Any]] = set()
_semaphore: asyncio.Semaphore | None = None


def _media_semaphore() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        from app.infra.settings import get_settings

        limit = max(1, get_settings().media_max_concurrent)
        _semaphore = asyncio.Semaphore(limit)
    return _semaphore


def reset_media_semaphore() -> None:
    """Тесты подменяют лимит до первого захвата слота."""
    global _semaphore
    _semaphore = None


def inflight_media_tasks() -> set[asyncio.Task[Any]]:
    return {task for task in _inflight if not task.done()}


async def _limited(factory: Callable[[], Awaitable[T]]) -> T:
    """Ждёт слот в отдельной задаче, чтобы отмена хода не оборвала уже оплаченный вызов."""

    async def _body() -> T:
        async with _media_semaphore():
            return await factory()

    task = asyncio.create_task(_body())
    _inflight.add(task)
    task.add_done_callback(_inflight.discard)
    return await asyncio.shield(task)


async def drain_media_tasks(timeout: float | None = None) -> None:
    """Ждёт идущие медиа-задачи, затем отменяет то, что не успело."""
    pending = list(inflight_media_tasks())
    if not pending:
        return
    if timeout is None:
        from app.infra.settings import get_settings

        timeout = get_settings().media_task_shutdown_timeout
    _done, leftover = await asyncio.wait(pending, timeout=max(0.0, timeout))
    for task in leftover:
        task.cancel()
    if leftover:
        await asyncio.wait(leftover, timeout=5)


async def init_job_queue(_redis_url: str = "") -> None:
    """Семафор поднимается при первом медиа-вызове. Отдельный Redis не нужен."""
    from app.infra.settings import get_settings

    logger.info("media_tasks_ready", concurrent=get_settings().media_max_concurrent)


async def close_job_queue() -> None:
    await drain_media_tasks()
    logger.info("media_tasks_closed")


def _remember_user(user_id: int | None) -> None:
    if user_id is not None:
        bind_request_user(user_id)


async def generate_image(
    assistant: Any,
    prompt: str,
    model: str | None,
    size: str,
    *,
    timeout: float | None = None,
    billing_user_id: int | None = None,
    background: str | None = None,
) -> list[str]:
    """Картинка в этом процессе. ``timeout`` оставлен для совместимости вызовов."""
    del timeout
    _remember_user(billing_user_id)
    from app.infra.tasks import generate_image_task

    return await _limited(
        lambda: generate_image_task(
            assistant, prompt, model, size, background=background
        )
    )


async def edit_images(
    assistant: Any,
    files: list[tuple[bytes, str, str]],
    prompt: str,
    *,
    model: str | None = None,
    labels: list[str] | None = None,
    size: str | None = None,
    timeout: float | None = None,
    billing_user_id: int | None = None,
) -> list[str]:
    del timeout
    _remember_user(billing_user_id)
    from app.infra.tasks import edit_image_task

    return await _limited(
        lambda: edit_image_task(
            assistant,
            files,
            prompt,
            model=model,
            labels=labels,
            size=size,
        )
    )


async def synthesize_speech(
    assistant: Any,
    text: str,
    *,
    model: str | None = None,
    voice: str | None = None,
    response_format: str | None = None,
    role: str | None = None,
    timeout: float | None = None,
    billing_user_id: int | None = None,
) -> Any:
    del timeout
    _remember_user(billing_user_id)
    from app.infra.tasks import synthesize_speech_task

    return await _limited(
        lambda: synthesize_speech_task(
            assistant,
            text,
            model=model,
            voice=voice,
            response_format=response_format,
            role=role,
        )
    )


async def transcribe_audio(
    assistant: Any,
    audio_bytes: bytes,
    *,
    filename: str = "voice.ogg",
    model: str | None = None,
    language: str | None = None,
    timeout: float | None = None,
    billing_user_id: int | None = None,
) -> TranscriptionResult:
    del timeout
    _remember_user(billing_user_id)
    from app.infra.tasks import transcribe_audio_task

    result = await _limited(
        lambda: transcribe_audio_task(
            assistant,
            audio_bytes,
            filename=filename,
            model=model,
            language=language,
        )
    )
    if isinstance(result, TranscriptionResult):
        return result
    text = getattr(result, "text", None)
    if isinstance(text, str):
        return TranscriptionResult(text=text)
    return TranscriptionResult(text="" if result is None else str(result))


async def generate_video(
    assistant: Any,
    prompt: str,
    *,
    billing_user_id: int | None = None,
    **kwargs: Any,
) -> Any:
    _remember_user(billing_user_id)
    from app.infra.tasks import generate_video_task

    return await _limited(lambda: generate_video_task(assistant, prompt, **kwargs))


async def ingest_file(
    *,
    file_id: str,
    user_id: int,
    s3_key: str,
    kind: str,
    filename: str,
    store: Any | None = None,
    storage: Any | None = None,
    assistant: Any | None = None,
) -> dict[str, str]:
    from app.memory.ingest import ingest_file_task

    return await _limited(
        lambda: ingest_file_task(
            file_id,
            user_id,
            s3_key,
            kind,
            filename,
            store=store,
            storage=storage,
            assistant=assistant,
        )
    )


async def extract_file_facts(
    file_id: str,
    user_id: int,
    *,
    files: Any | None = None,
    facts: Any | None = None,
    assistant: Any | None = None,
) -> dict[str, Any]:
    from app.memory.file_facts import extract_file_facts_task

    return await _limited(
        lambda: extract_file_facts_task(
            file_id,
            user_id,
            files=files,
            facts=facts,
            assistant=assistant,
        )
    )
