"""Аудио/видео API: STT, TTS, video generation.

Реализация: ``media_types``, ``media_cdn``, ``video_api``, ``audio_api``.
"""

from __future__ import annotations

from app.llm.audio_api import (
    AudioApiMixin,
    _audio_mime,
    _speech_file,
    normalize_tts_format,
)
from app.llm.media_cdn import (
    _read_capped_body,
    _url_with_pinned_ip,
    cdn_download_candidates,
    download_public_image,
    download_public_video,
    paid_job_id,
    polza_cdn_url,
    public_https_image_url,
    resolve_video_resource_url,
)
from app.llm.media_types import (
    CDN_IMAGE_MAX_BYTES,
    CDN_VIDEO_MAX_BYTES,
    VIDEO_MAX_REFERENCE_IMAGES,
    VIDEO_REFERENCE_MAX_BYTES,
    SpeechResult,
    TranscriptionResult,
    VideoReference,
    VideoResult,
    _usage_price,
    decode_image_b64,
    safe_image_mime,
    video_user_error,
)
from app.llm.video_api import (
    VideoApiMixin,
    checked_video_references,
    polza_reference_images,
    proxy_input_references,
)

__all__ = [
    "CDN_IMAGE_MAX_BYTES",
    "CDN_VIDEO_MAX_BYTES",
    "VIDEO_MAX_REFERENCE_IMAGES",
    "VIDEO_REFERENCE_MAX_BYTES",
    "MediaApiMixin",
    "SpeechResult",
    "TranscriptionResult",
    "VideoReference",
    "VideoResult",
    "_audio_mime",
    "_read_capped_body",
    "_speech_file",
    "_url_with_pinned_ip",
    "_usage_price",
    "cdn_download_candidates",
    "checked_video_references",
    "decode_image_b64",
    "download_public_image",
    "download_public_video",
    "normalize_tts_format",
    "paid_job_id",
    "polza_cdn_url",
    "polza_reference_images",
    "proxy_input_references",
    "public_https_image_url",
    "resolve_video_resource_url",
    "safe_image_mime",
    "video_user_error",
]


class MediaApiMixin(VideoApiMixin, AudioApiMixin):
    """Миксин video/STT/TTS для ``AssistAIClient``."""
