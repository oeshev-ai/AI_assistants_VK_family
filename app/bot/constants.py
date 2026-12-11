"""Bot package constants, ContextVars and shared imports."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import os
import sys
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any, Literal

import httpx
import sentry_sdk
import structlog
from pydantic import ValidationError
from redis.asyncio import Redis
from sentry_sdk.integrations.aiohttp import AioHttpIntegration
from sentry_sdk.integrations.logging import LoggingIntegration

import app.infra.job_queue as job_queue
from app.bot.vk_text import MAX_TEXT_LIMIT, MAX_TEXT_SAFE
from app.infra.health_server import start_health_server
from app.infra.logging_setup import (
    bind_request_context,
    clear_request_context,
)
from app.infra.rate_limiter import rate_limiter
from app.infra.security import security
from app.infra.settings import get_settings
from app.llm.assist_ai import AssistAIClient, AssistAIConfig
from app.llm.errors import AssistAIError
from app.llm.image_ops import ImageModelScope, image_model_family
from app.llm.models_config import (
    AVAILABLE_IMAGE_MODELS,
    AVAILABLE_TEXT_MODELS,
    AVAILABLE_TTS_MODELS,
    OPENAI_TTS_VOICES,
    model_hint,
)
from app.llm.speechkit_tts import (
    SPEECHKIT_VOICES,
    is_speechkit_tts_model,
    resolve_speechkit_role,
    resolve_speechkit_voice,
    speechkit_roles_for,
)
from app.llm.vision import (
    MAX_IMAGE_SIZE_MB,
    VisionError,
    build_image_content,
    build_multimodal_content,
    ensure_within_size_limit,
    extract_image_from_message,
    process_pdf,
)
from app.media.media_tools import (
    MediaTurnScope,
    OutboundMedia,
    UserMedia,
    reset_user_media,
    set_user_media,
)
from app.media.media_utils import MediaProcessingError, prepare_audio_for_stt
from app.media.upload_server import (
    is_upload_feature_ready,
    public_upload_url,
    setup_upload_routes,
)
from app.storage.assistant_presets import (
    ASSISTANT_PRESETS,
    AssistantPreset,
    get_preset,
    preset_profile,
)
from app.storage.assistant_storage import (
    DEFAULT_ASSISTANT_ID,
    DEFAULT_ASSISTANT_NAME,
    AssistantProfile,
    AssistantStorage,
    AssistantStorageError,
    compose_system_prompt,
    create_assistant_storage,
)
from app.storage.persona_icons import (
    DEFAULT_ICON,
    PERSONA_ICONS,
    normalize_icon,
    persona_label,
)
from app.storage.redis_config import RedisConfig
from app.storage.s3_storage import S3Storage, S3StorageError, get_storage
from app.storage.topic_history import (
    TopicConfig,
    TopicHistoryStorage,
    TopicStorageError,
    create_topic_storage,
)
from app.storage.upload_sessions import (
    UploadMediaKind,
    UploadRequestContext,
    UploadSession,
    UploadSessionStore,
    reset_upload_request_context,
    set_upload_request_context,
)
from app.vk.dispatcher import BaseMiddleware, Dispatcher
from app.vk.errors import SendMessage, VkBadRequest
from app.vk.filters import Command, CommandStart, F
from app.vk.fsm import FSMContext, MemoryStorage, State, StatesGroup
from app.vk.types import (
    Bot,
    BotCommand,
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageId,
    VkObject,
)

logger = structlog.get_logger("VkBot")

# messages.setActivity гаснет примерно через 10 с — обновляем каждые 5.
STREAM_TYPING_INTERVAL = 5.0
# Inline VK: 6 рядов и 10 кнопок.
# Тема — 3 кнопки в ряду плюс «Новая тема», листание и «Готово», поэтому 2 на страницу.
PAGE_SIZE = 2
# Персона и пресет — одна кнопка в ряду плюс листание и нижняя кнопка.
# Четыре пункта занимают все 6 рядов. Шесть пунктов в этот лимит не входят.
CATALOG_PAGE_SIZE = 4


def stream_edit_interval() -> float:
    """Интервал правок стрима из настроек, не короче 1.5 с."""
    from app.infra.settings import get_settings

    return get_settings().stream_edit_interval


def welcome_text(search_enabled: bool) -> str:
    """Короткое приветствие /start. Память не упоминается."""
    closing = "показываю погоду и курсы валют"
    if search_enabled:
        closing = "показываю погоду, курсы валют и ищу в интернете"
    return (
        "Привет! Я AI-персона: отвечаю на вопросы, рисую, делаю короткие видео, "
        f"расшифровываю аудио, озвучиваю, {closing}.\n\n"
        "Просто напишите или пришлите файл — я сам пойму, что нужно.\n"
        "Главное меню под полем ввода: персоны, темы, настройки и помощь."
    )


def _memory_files_line(file_facts_enabled: bool) -> str:
    line = (
        "• Файлы — сохраняются по кнопке под ответом или «Добавить файл»: "
        "PDF, DOCX, текст, расшифровки, фото и сканы."
    )
    if file_facts_enabled:
        line += " Кнопка «Выделить факты» извлекает факты из готового файла."
    return line


def help_text(
    memory_enabled: bool,
    search_enabled: bool,
    file_facts_enabled: bool,
) -> str:
    """Справка /help. Блоки памяти и поиска есть только при включённых флагах."""
    abilities = [
        "📖 Что я умею",
        "",
        "🗣 Диалог — текст и голосовые. Отвечаю потоком, помню контекст темы. "
        "Если ответ оборвался по длине — напишите „продолжи“.",
        "Длина истории задаётся в настройках персоны; "
        "понижение обрезает старые сообщения.",
        "🎨 Картинки — «нарисуй закат над морем» или фото с подписью «убери фон».",
        "🎬 Видео — короткий ролик по описанию.",
        "🎧 Аудио — голосовое из VK или файл WAV, M4A, OGG, AAC, FLAC, OPUS. "
        "Верну расшифровку .txt, ответ могу озвучить. "
        "MP3 этот чат не принимает: его можно прислать по ссылке загрузки.",
        "🌦 Данные — погода, прогноз, качество воздуха, сравнение городов, курсы валют.",
        "📄 Документы — разбираю PDF, DOCX, текст, код, фото и сканы, отвечаю по ним.",
    ]
    if search_enabled:
        abilities.append("🔎 Поиск — ищу в интернете свежие сведения.")

    sections = ["\n".join(abilities)]
    if memory_enabled:
        sections.append(
            "🧠 Память\n"
            "Запоминаю важное о вас из диалога автоматически. "
            "Память общая для всех персон.\n"
            "Управление: Настройки → Память.\n"
            "• Факты — список, кнопка «Запомни» для явной фразы, "
            "удаление по одному, «Забудь всё».\n"
            f"{_memory_files_line(file_facts_enabled)}\n"
            "• Сводка — счётчики, объём, статус очистки.\n"
            "По сохранённым файлам ищу сам, когда вопрос про них."
        )
    sections.append("Команды учить не надо: я сам выбираю нужное действие.")

    navigation = [
        "🧭 Навигация",
        "Главное меню остаётся под полем ввода. "
        "/menu обновляет кнопки: «Персоны», «Темы», внизу «Настройки» и «Помощь».",
        "🎭 «Персоны» — характер, модель и голос. Каталог готовых — в «Настройках».",
        "💬 «Темы» — отдельные диалоги со своей историей.",
        "⚙️ «Настройки» — параметры персоны. «Помощь» рядом — эта справка.",
    ]
    if memory_enabled:
        navigation.append("🧠 «Память» — факты, файлы и сводка (внутри «Настроек»).")
    navigation.append(
        "/start — приветствие, /cancel — отменить ввод или ожидающее фото."
    )
    sections.append("\n".join(navigation))
    sections.append(
        "🎚 Озвучка ответа (задаётся в персоне): off — выключена, "
        "auto — только если вы прислали голос, always — всегда."
    )

    limits = [
        "📏 Лимиты",
        "• Сообщение — до 4000 символов, промпт картинки — до 3000.",
        "• Голосовое — до 10 минут и 20 МБ.",
        "• Альбом — до 5 фото и 20 МБ суммарно.",
        "• Файл больше лимита обработки — пришлю одноразовую ссылку "
        "на загрузку в облако (до 512 МБ), затем сам расшифрую.",
        "• Картинки: до 15 за раз, запас восстанавливается ~1 каждые 2 мин; "
        "одновременно до 3 на пользователя.",
        "• Текст — 10/мин, аудио/видео — 10/час на пользователя.",
    ]
    if memory_enabled:
        settings = get_settings()
        limits.append(
            "• Память: до "
            f"{settings.memory_files_limit} файлов "
            f"(≤{settings.memory_file_max_mb} МБ каждый), "
            f"до {settings.memory_facts_limit} активных фактов."
        )
    sections.append("\n".join(limits))

    samples = [
        "«Какая погода в Москве на выходные?»",
        "«Переведи 200 евро в рубли»",
    ]
    if search_enabled:
        samples.append("«Найди свежие новости о …»")
    if memory_enabled:
        samples.append("«Запомни, что мой проект на Postgres»")
    if len(samples) == 2:
        examples = f"Попробуйте: {samples[0]} или {samples[1]}."
    else:
        examples = (
            f"Попробуйте: {samples[0]} или {samples[1]}, "
            + ", ".join(samples[2:])
            + "."
        )
    sections.append(examples)
    return "\n\n".join(sections)


InputKind = Literal["text", "voice"]
MAX_VOICE_DURATION_SECONDS = 600
MAX_VOICE_SIZE_MB = 20
SHOW_RECOGNIZED_TEXT = True
VOICE_RECOGNIZED_PREVIEW_LIMIT = 500
TTS_MAX_CHARS = 3500
_MENU_ASSISTANTS = "Персоны"
_MENU_TOPICS = "Темы"
_MENU_SETTINGS = "Настройки"
_MENU_HELP = "Помощь"
_OPENAI_IMAGE_SIZES: tuple[str, ...] = ("1024x1024", "1024x1792", "1792x1024")
_TIER_IMAGE_SIZES: tuple[str, ...] = ("1K", "2K")
_BANANA_IMAGE_SIZES: tuple[str, ...] = ("1K", "2K", "4K")
_ASPECT_IMAGE_SIZES: tuple[str, ...] = ("1:1", "16:9", "9:16")
IMAGE_SIZES: tuple[str, ...] = (
    *_OPENAI_IMAGE_SIZES,
    *_TIER_IMAGE_SIZES,
    *_BANANA_IMAGE_SIZES,
    *_ASPECT_IMAGE_SIZES,
)
_FLOW_KEYS = (
    "flow_name",
    "flow_id",
    "flow_prompt",
    "flow_edit_id",
    "flow_text_model",
    "flow_image_model",
    "flow_topic_id",
    "flow_topic_name",
    "flow_assistant_id",
    "flow_icon",
    "flow_preset_id",
    "flow_photo_id",
    "image_model",
    "image_size",
)
_SCREEN_ASSISTANTS = "screen_assistants"
_SCREEN_TOPICS = "screen_topics"
_SCREEN_SETTINGS = "screen_settings"
_SCREEN_PICKER = "screen_picker"
_SCREEN_PRESETS = "screen_presets"
_SCREEN_MEMORY = "screen_memory"
_MENU_ANCHOR = "menu_anchor"
# Текст и вложения сообщения, на котором висит клавиатура. Чтобы правка
# кнопок не запрашивала messages.getByConversationMessageId.
_MENU_BODY = "menu_body"
# Старые сообщения с кнопками «Персоны»/«Темы», пока их не удалось удалить.
_MENU_STALE = "menu_stale"
_CHROME = "chrome_ids"
_CHROME_BUCKET: ContextVar[list[MessageId] | None] = ContextVar(
    "chrome_bucket", default=None
)
_KEEP_OUTGOING: ContextVar[bool] = ContextVar("keep_outgoing", default=False)
# Сообщение этого хода, на котором висит клавиатура под полем ввода.
_LAST_MENU_MESSAGE: ContextVar[MessageId | None] = ContextVar(
    "last_menu_message", default=None
)
# ``{"text": ..., "attachment": ...}`` для этого же сообщения.
_LAST_MENU_SNAPSHOT: ContextVar[dict[str, str] | None] = ContextVar(
    "last_menu_snapshot", default=None
)
_SCREEN_KEYS = (
    _SCREEN_ASSISTANTS,
    _SCREEN_TOPICS,
    _SCREEN_SETTINGS,
    _SCREEN_PICKER,
    _SCREEN_PRESETS,
    _SCREEN_MEMORY,
)
_VOICE_MODE_LABELS: dict[str, str] = {
    "off": "выкл",
    "auto": "авто",
    "always": "всегда",
}
MSG_UNAVAILABLE = "⚠️ Сервис временно недоступен. Попробуйте позже."
MSG_TIMEOUT = "⚠️ Превышено время ожидания."
MSG_INTERNAL = "❌ Произошла внутренняя ошибка."
MSG_UPLOAD_PROCESS_FAILED = "Не удалось обработать загруженный файл."
MSG_HISTORY = "⚠️ Временные проблемы с историей диалога. Попробуйте позже."
MSG_PROFILE = "⚠️ Не удалось прочитать профиль персоны. Попробуйте позже."


from app.bot.states import (
    EditAssistantSG,
    MemoryFileSG,
    NewAssistantSG,
    NewTopicSG,
    RememberSG,
    RenameTopicSG,
)

# Include private screen/menu keys so consumers can import them explicitly.
__all__ = [name for name in globals() if not name.startswith("__")]
