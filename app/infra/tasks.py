"""Тяжёлые медиа-задачи в том же процессе, что и бот."""

from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger("tasks")


async def generate_image_task(
    assistant: Any,
    prompt: str,
    model: str | None,
    size: str,
    background: str | None = None,
) -> list[str]:
    logger.info(
        "task_generate_image",
        model=model,
        size=size,
        background=background,
        prompt_chars=len(prompt),
    )
    return await assistant.generate_image(
        prompt=prompt, model=model, size=size, background=background
    )


async def edit_image_task(
    assistant: Any,
    files: list[tuple[bytes, str, str]],
    prompt: str,
    *,
    model: str | None = None,
    labels: list[str] | None = None,
    size: str | None = None,
) -> list[str]:
    logger.info(
        "task_edit_image",
        files=len(files),
        model=model,
        prompt_chars=len(prompt),
    )
    return await assistant.edit_images(
        files,
        prompt,
        model=model,
        labels=labels,
        size=size,
    )


async def synthesize_speech_task(
    assistant: Any,
    text: str,
    *,
    model: str | None = None,
    voice: str | None = None,
    response_format: str | None = None,
    role: str | None = None,
) -> Any:
    logger.info("task_synthesize_speech", chars=len(text), voice=voice, role=role)
    return await assistant.synthesize_speech(
        text,
        model=model,
        voice=voice,
        response_format=response_format,
        role=role,
    )


async def transcribe_audio_task(
    assistant: Any,
    audio_bytes: bytes,
    *,
    filename: str = "voice.ogg",
    model: str | None = None,
    language: str | None = None,
) -> Any:
    logger.info(
        "task_transcribe_audio",
        bytes=len(audio_bytes),
        filename=filename,
    )
    return await assistant.transcribe_audio(
        audio_bytes,
        filename=filename,
        model=model,
        language=language,
    )


async def generate_video_task(assistant: Any, prompt: str, **kwargs: Any) -> Any:
    logger.info("task_generate_video", prompt_chars=len(prompt))
    return await assistant.generate_video(prompt, **kwargs)
