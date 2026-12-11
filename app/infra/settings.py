"""Единое чтение переменных окружения приложения.

Имена, значения по умолчанию и разбор живут здесь. До ``require_valid_settings``
свойства читают ``os.environ`` при обращении, поэтому ``monkeypatch.setenv``
в тестах виден. После успешной проверки старт замораживает снимок, и горячий
цикл больше не трогает окружение. ``load_dotenv`` не перезаписывает уже
заданные переменные и вызывается только со старта процесса, не при импорте.

``REDIS_MAXMEMORY`` и ``APP_IMAGE`` читает только Compose, их здесь нет.
``REDIS_PASSWORD`` нужен процессу: в production пустое значение завершает старт.
"""

from __future__ import annotations

import os
from pathlib import Path

import structlog
from dotenv import load_dotenv

logger = structlog.get_logger("settings")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_project_dotenv() -> None:
    """Подхватывает ``.env`` проекта, затем ``.env`` из текущего каталога."""
    load_dotenv(_PROJECT_ROOT / ".env")
    load_dotenv()


def getenv(name: str, default: str | None = None) -> str | None:
    """Единственный прямой вызов ``os.getenv`` в приложении."""
    if default is None:
        return os.getenv(name)
    return os.getenv(name, default)


def _stripped(name: str, default: str = "") -> str:
    return (getenv(name, default) or "").strip()


def _choice(name: str, default: str, allowed: set[str]) -> str:
    raw = _stripped(name).casefold()
    if not raw:
        return default
    if raw not in allowed:
        raise ValueError(f"{name}={raw} не входит в {sorted(allowed)}")
    return raw


def _strict_flag(name: str, default: bool) -> bool:
    """Пусто — дефолт. Иначе 1/true/yes/on или 0/false/no/off, прочий текст — ошибка."""
    raw = getenv(name)
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().casefold()
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{name}={cleaned!r} должен быть 0/1, true/false, yes/no или on/off"
    )


def _model(name: str, default: str) -> str:
    raw = getenv(name)
    if raw is None:
        return default
    return raw.strip() or default


def _bounded_float(name: str, default: float) -> float:
    raw = _stripped(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} не число") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name}={value} должен быть от 0 до 1")
    return value


def _non_negative_int(name: str, default: int) -> int:
    raw = _stripped(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} не целое число") from exc
    if value < 0:
        raise ValueError(f"{name}={value} должен быть не меньше 0")
    return value


def _positive_int(name: str, default: int) -> int:
    raw = _stripped(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} не целое число") from exc
    if value <= 0:
        raise ValueError(f"{name}={value} должен быть больше 0")
    return value


def _int_at_least(name: str, default: int, minimum: int) -> int:
    """Целое не меньше ``minimum``. Пусто — дефолт. Опечатка — ``ValueError``."""
    value = _positive_int(name, default)
    if value < minimum:
        raise ValueError(f"{name}={value} должен быть не меньше {minimum}")
    return value


def _int_between(name: str, default: int, low: int, high: int) -> int:
    """Целое в отрезке ``[low, high]``. Пусто — дефолт."""
    value = _positive_int(name, default)
    if value < low or value > high:
        raise ValueError(f"{name}={value} должен быть от {low} до {high}")
    return value


def _float_in(name: str, default: float, low: float, high: float) -> float:
    """Число в отрезке ``[low, high]``. Пусто — дефолт."""
    value = _positive_float(name, default)
    if value < low or value > high:
        raise ValueError(f"{name}={value} должен быть от {low} до {high}")
    return value


def _positive_float(name: str, default: float) -> float:
    raw = _stripped(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} не число") from exc
    if value <= 0:
        raise ValueError(f"{name}={value} должен быть больше 0")
    return value


def _optional_float(name: str, default: float) -> float:
    """Пустое значение — дефолт. Ноль и отрицательные остаются, опечатка падает."""
    from app.infra.envparse import env_float

    return env_float(name, default)


def _optional_int(name: str, default: int) -> int:
    from app.infra.envparse import env_int

    return env_int(name, default)


class Settings:
    """До заморозки свойства читают окружение, после — только снимок."""

    def __getattribute__(self, name: str) -> object:
        snapshot = _snapshot
        if snapshot is not None and name in snapshot:
            return snapshot[name]
        return object.__getattribute__(self, name)

    @property
    def redis_url(self) -> str:
        return _stripped("REDIS_URL")

    @property
    def redis_password(self) -> str:
        return _stripped("REDIS_PASSWORD")

    @property
    def topic_ttl_days(self) -> str:
        return getenv("TOPIC_TTL_DAYS", "30") or "30"

    @property
    def max_history_length(self) -> str:
        return getenv("MAX_HISTORY_LENGTH", "20") or "20"

    @property
    def environment(self) -> str:
        return getenv("ENVIRONMENT", "development") or "development"

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    @property
    def app_version(self) -> str:
        return getenv("APP_VERSION", "1.0.0") or "1.0.0"

    @property
    def sentry_dsn(self) -> str:
        return _stripped("SENTRY_DSN")

    @property
    def vk_group_token(self) -> str:
        return _stripped("VK_GROUP_TOKEN")

    @property
    def vk_update_mode(self) -> str:
        """``polling`` (dev) или ``webhook`` (Callback API в prod)."""
        return _choice("VK_UPDATE_MODE", "polling", {"polling", "webhook"})

    @property
    def vk_callback_secret(self) -> str:
        return _stripped("VK_CALLBACK_SECRET")

    @property
    def vk_callback_url(self) -> str:
        """Явный URL или ``{UPLOAD_PUBLIC_BASE_URL}/vk/webhook``. Сервер в VK вручную."""
        raw = _stripped("VK_CALLBACK_URL")
        if raw:
            return raw
        base = self.upload_public_base_url.rstrip("/")
        if base:
            return f"{base}/vk/webhook"
        return ""

    @property
    def vk_callback_confirmation(self) -> str:
        return _stripped("VK_CALLBACK_CONFIRMATION")

    @property
    def vk_group_id(self) -> int:
        raw = _stripped("VK_GROUP_ID")
        if not raw:
            return 0
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError("VK_GROUP_ID должен быть целым числом") from exc
        if value < 0:
            raise ValueError("VK_GROUP_ID должен быть положительным")
        return value

    @property
    def vk_api_version(self) -> str:
        return _stripped("VK_API_VERSION", "5.199") or "5.199"

    @property
    def vk_api_rps(self) -> float:
        return _positive_float("VK_API_RPS", 20)

    @property
    def vk_video_as_doc(self) -> bool:
        """Ключ сообщества без права video: ролик сразу уходит документом."""
        return _strict_flag("VK_VIDEO_AS_DOC", False)

    @property
    def stream_edit_interval(self) -> float:
        """Пауза между правками стрима. Ниже 1.5 с VK легко ловит flood."""
        return max(1.5, _positive_float("STREAM_EDIT_INTERVAL", 2))

    @property
    def vk_allowed_user_ids(self) -> str:
        return getenv("VK_ALLOWED_USER_IDS", "") or ""

    @property
    def polza_user_hash_secret(self) -> str:
        return _stripped("POLZA_USER_HASH_SECRET")

    @property
    def upload_public_base_url(self) -> str:
        return _stripped("UPLOAD_PUBLIC_BASE_URL")

    @property
    def photo_router_fast_path(self) -> bool:
        return _strict_flag("PHOTO_ROUTER_FAST_PATH", False)

    @property
    def photo_confirm_mode(self) -> str:
        mode = _stripped("PHOTO_CONFIRM_MODE", "A").upper()
        return mode if mode in {"A", "C"} else "A"

    @property
    def photo_max_clarify_rounds(self) -> int:
        return _positive_int("PHOTO_MAX_CLARIFY_ROUNDS", 2)

    @property
    def album_debounce_seconds(self) -> float:
        return _positive_float("ALBUM_DEBOUNCE_SECONDS", 1.2)

    @property
    def max_album_items(self) -> int:
        return _positive_int("MAX_ALBUM_ITEMS", 5)

    @property
    def max_album_total_mb(self) -> int:
        return _positive_int("MAX_ALBUM_TOTAL_MB", 20)

    @property
    def photo_pending_ttl_seconds(self) -> int:
        return _positive_int("PHOTO_PENDING_TTL_SECONDS", 900)

    @property
    def health_bind(self) -> str | None:
        return getenv("HEALTH_BIND")

    @property
    def health_port(self) -> int:
        return _optional_int("HEALTH_PORT", 8086)

    @property
    def upload_max_mb(self) -> int:
        return max(1, _optional_int("UPLOAD_MAX_MB", 512))

    @property
    def upload_max_concurrent(self) -> int:
        return max(1, _optional_int("UPLOAD_MAX_CONCURRENT", 2))

    @property
    def signed_url_expires_in(self) -> int:
        return max(60, _optional_int("SIGNED_URL_EXPIRES_IN", 1800))

    @property
    def media_max_concurrent(self) -> int:
        return max(1, _optional_int("MEDIA_MAX_CONCURRENT", 2))

    @property
    def media_task_shutdown_timeout(self) -> float:
        return max(0.0, _optional_float("MEDIA_TASK_SHUTDOWN_TIMEOUT", 30.0))

    @property
    def openweather_api_key(self) -> str:
        return getenv("OPENWEATHER_API_KEY", "") or ""

    @property
    def exchangerate_api_key(self) -> str:
        return getenv("EXCHANGERATE_API_KEY", "") or ""

    @property
    def tavily_api_key(self) -> str:
        return getenv("TAVILY_API_KEY", "") or ""

    @property
    def proxyapi_api_key(self) -> str:
        return _stripped("PROXYAPI_API_KEY")

    @property
    def polza_api_key(self) -> str:
        return _stripped("POLZA_API_KEY")

    @property
    def proxyapi_base_url(self) -> str:
        return _stripped("PROXYAPI_BASE_URL") or "https://api.proxyapi.ru/v1"

    @property
    def polza_base_url(self) -> str:
        return (
            _stripped("POLZA_BASE_URL", "https://polza.ai/api")
            or "https://polza.ai/api"
        )

    @property
    def polza_chat_base_url(self) -> str:
        return (
            _stripped("POLZA_CHAT_BASE_URL", "https://polza.ai/api/v1")
            or "https://polza.ai/api/v1"
        )

    @property
    def polza_max_price_image_rub(self) -> float:
        return _optional_float("POLZA_MAX_PRICE_IMAGE_RUB", 12.0)

    @property
    def polza_allow_upstream_fallbacks(self) -> bool:
        return _strict_flag("POLZA_ALLOW_UPSTREAM_FALLBACKS", False)

    @property
    def polza_upstream_only(self) -> tuple[str, ...]:
        raw = _stripped("POLZA_UPSTREAM_ONLY", "OpenAI")
        parts = tuple(part.strip() for part in raw.split(",") if part.strip())
        return parts or ("OpenAI",)

    @property
    def text_provider(self) -> str:
        return _stripped("TEXT_PROVIDER", "polza") or "polza"

    @property
    def image_provider(self) -> str:
        return _stripped("IMAGE_PROVIDER", "polza") or "polza"

    @property
    def audio_provider(self) -> str:
        return _stripped("AUDIO_PROVIDER", "polza") or "polza"

    @property
    def video_provider(self) -> str:
        return _stripped("VIDEO_PROVIDER", "polza") or "polza"

    @property
    def text_provider_fallback(self) -> str:
        return _stripped("TEXT_PROVIDER_FALLBACK", "proxyapi")

    @property
    def image_provider_fallback(self) -> str:
        return _stripped("IMAGE_PROVIDER_FALLBACK", "proxyapi")

    @property
    def audio_provider_fallback(self) -> str:
        return _stripped("AUDIO_PROVIDER_FALLBACK", "proxyapi")

    @property
    def video_provider_fallback(self) -> str:
        return _stripped("VIDEO_PROVIDER_FALLBACK", "proxyapi")

    @property
    def tts_provider(self) -> str:
        return _stripped("TTS_PROVIDER").casefold()

    @property
    def speechkit_api_key(self) -> str:
        return _stripped("YC_SPEECHKIT_API_KEY")

    @property
    def speechkit_folder_id(self) -> str:
        return _stripped("YC_FOLDER_ID")

    @property
    def speechkit_voice(self) -> str:
        return _stripped("SPEECHKIT_VOICE", "marina") or "marina"

    @property
    def speechkit_role(self) -> str:
        return _stripped("SPEECHKIT_ROLE", "friendly")

    @property
    def speechkit_speed(self) -> float:
        raw = _stripped("SPEECHKIT_SPEED", "1.0") or "1.0"
        try:
            return float(raw)
        except ValueError:
            return 1.0

    @property
    def speechkit_url(self) -> str:
        return _stripped("SPEECHKIT_URL")

    @property
    def text_model(self) -> str:
        return _model("TEXT_MODEL", "deepseek/deepseek-v4.1-flash-1017")

    @property
    def transcribe_model(self) -> str:
        return _model("TRANSCRIBE_MODEL", "openai/whisper-large-v3")

    @property
    def tts_model(self) -> str:
        return _model("TTS_MODEL", "openai/gpt-4o-mini-tts")

    @property
    def tts_voice(self) -> str:
        return _model("TTS_VOICE", "alloy")

    @property
    def tts_format(self) -> str:
        return _model("TTS_FORMAT", "opus")

    @property
    def image_model(self) -> str:
        return _model("IMAGE_MODEL", "openai/gpt-image-2.6-flare")

    @property
    def image_edit_model(self) -> str:
        return _model("IMAGE_EDIT_MODEL", "openai/gpt-image-2.6-flare")

    @property
    def image_quality(self) -> str:
        return _choice(
            "IMAGE_QUALITY",
            "high",
            {"low", "medium", "high", "xhigh", "max", "auto"},
        )

    @property
    def image_edit_size_mode(self) -> str:
        return _choice("IMAGE_EDIT_SIZE_MODE", "source", {"source", "auto", "fixed"})

    @property
    def image_input_max_edge(self) -> int:
        return _non_negative_int("IMAGE_INPUT_MAX_EDGE", 1536)

    @property
    def image_legacy_aliases(self) -> bool:
        return _strict_flag("IMAGE_LEGACY_ALIASES", True)

    @property
    def image_bucket_capacity(self) -> float:
        """Запас token bucket генерации и, отдельно, правки картинок."""
        return _positive_float("IMAGE_BUCKET_CAPACITY", 15.0)

    @property
    def image_bucket_refill_per_min(self) -> float:
        """Скорость пополнения ведра, токенов в минуту. 0.5 ≈ 1 токен / 2 мин."""
        return _positive_float("IMAGE_BUCKET_REFILL_PER_MIN", 0.5)

    @property
    def image_max_concurrent_per_user(self) -> int:
        """Сколько генераций и правок одного пользователя идут одновременно."""
        return _positive_int("IMAGE_MAX_CONCURRENT_PER_USER", 3)

    @property
    def text_rate_limit(self) -> int:
        """Сколько текстовых ходов за ``text_rate_window_sec``."""
        return _int_at_least("TEXT_RATE_LIMIT", 10, 1)

    @property
    def text_rate_window_sec(self) -> int:
        return _int_at_least("TEXT_RATE_WINDOW_SEC", 60, 1)

    @property
    def media_hourly_limit(self) -> int:
        """STT, TTS и видео за час."""
        return _int_at_least("MEDIA_HOURLY_LIMIT", 10, 1)

    @property
    def power_limits_multiplier(self) -> float:
        """Множитель лимитов для ``POWER_USER_IDS``. 1.0 — как у остальных."""
        return _float_in("POWER_LIMITS_MULTIPLIER", 1.0, 1.0, 20.0)

    @property
    def power_user_ids(self) -> frozenset[int]:
        """Свои пользователи. Пусто — никого. Чужой id вне allowlist роняет старт."""
        raw = _stripped("POWER_USER_IDS")
        if not raw:
            return frozenset()
        from app.infra.access import parse_allowed_user_ids

        parsed = parse_allowed_user_ids(raw)
        allowed = parse_allowed_user_ids(self.vk_allowed_user_ids)
        extra = parsed - allowed
        if extra:
            logger.error("power_user_ids_outside_allowlist", ids=sorted(extra))
            raise SystemExit(1)
        return parsed

    @property
    def history_max_chars(self) -> int:
        """Потолок символов истории после обрезки по числу сообщений."""
        return _int_at_least("HISTORY_MAX_CHARS", 200_000, 2000)

    @property
    def turn_input_token_limit(self) -> int:
        """Оценка входа одного хода. Выше — история дорезается или ход отклоняется."""
        return _int_at_least("TURN_INPUT_TOKEN_LIMIT", 64_000, 1000)

    @property
    def chars_per_token(self) -> float:
        value = _positive_float("CHARS_PER_TOKEN", 2.5)
        if value > 6:
            raise ValueError(f"CHARS_PER_TOKEN={value} должен быть не больше 6")
        return value

    @property
    def image_token_estimate(self) -> int:
        """Фиксированная оценка одной картинки. Длина base64 не считается."""
        return _int_at_least("IMAGE_TOKEN_ESTIMATE", 1_200, 100)

    @property
    def text_legacy_aliases(self) -> bool:
        return _strict_flag("TEXT_LEGACY_ALIASES", True)

    @property
    def tts_legacy_aliases(self) -> bool:
        return _strict_flag("TTS_LEGACY_ALIASES", True)

    @property
    def video_model(self) -> str:
        return _model("VIDEO_MODEL", "bytedance/seedance-2.0")

    @property
    def photo_router_model(self) -> str:
        return _model("PHOTO_ROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")

    @property
    def photo_router_confidence(self) -> float:
        return _bounded_float("PHOTO_ROUTER_CONFIDENCE", 0.55)

    @property
    def photo_router_max_tokens(self) -> int:
        return _positive_int("PHOTO_ROUTER_MAX_TOKENS", 600)

    @property
    def polza_total_wait(self) -> float:
        return _positive_float("POLZA_TOTAL_WAIT", 240.0)

    @property
    def polza_total_wait_seconds(self) -> float:
        return _optional_float("POLZA_TOTAL_WAIT", 240.0)

    @property
    def polza_poll_interval(self) -> float:
        return _positive_float("POLZA_POLL_INTERVAL", 4.0)

    @property
    def yc_bucket_name(self) -> str:
        return _stripped("YC_BUCKET_NAME")

    @property
    def yc_access_key_id(self) -> str:
        return _stripped("YC_ACCESS_KEY_ID")

    @property
    def yc_secret_access_key(self) -> str:
        return _stripped("YC_SECRET_ACCESS_KEY")

    @property
    def yc_s3_endpoint(self) -> str:
        return _stripped("YC_S3_ENDPOINT")

    @property
    def yc_region(self) -> str:
        return _stripped("YC_REGION", "ru-central1") or "ru-central1"

    @property
    def upload_allowed_mime_types(self) -> str:
        return _stripped("UPLOAD_ALLOWED_MIME_TYPES")

    @property
    def trust_proxy(self) -> bool:
        return _strict_flag("TRUST_PROXY", False)

    @property
    def upload_legacy_presign(self) -> bool:
        """Старый флаг. Маршруты presign больше не отключает: страница сама
        пробует прямой PUT, а ``/file`` остаётся запасным путём."""
        return _strict_flag("UPLOAD_LEGACY_PRESIGN", False)

    @property
    def memory_enabled(self) -> bool:
        return _strict_flag("MEMORY_ENABLED", False)

    @property
    def memory_db_url(self) -> str:
        """Пустой URL вне production допустим. Включённая память в production — нет.

        Пустой пароль в том же режиме тоже роняет старт: без секрета Postgres
        в Compose нельзя отличить от забытого ``POSTGRES_PASSWORD``.
        """
        url = _stripped("MEMORY_DB_URL")
        if self.memory_enabled and self.is_production:
            from app.infra.db_url import memory_db_url_has_password

            if not url or not memory_db_url_has_password(url):
                logger.error("memory_db_required_in_production")
                raise SystemExit(1)
        return url

    @property
    def memory_embedding_model(self) -> str:
        return _model("MEMORY_EMBEDDING_MODEL", "baai/bge-m3")

    @property
    def memory_embedding_dim(self) -> int:
        return _int_between("MEMORY_EMBEDDING_DIM", 1024, 1, 4096)

    @property
    def memory_embedding_upstream_only(self) -> tuple[str, ...]:
        """Пусто — без пина. Иначе список провайдеров, как у ``POLZA_UPSTREAM_ONLY``."""
        raw = _stripped("MEMORY_EMBEDDING_UPSTREAM_ONLY")
        if not raw:
            return ()
        return tuple(part.strip() for part in raw.split(",") if part.strip())

    @property
    def memory_extractor_model(self) -> str:
        return _model("MEMORY_EXTRACTOR_MODEL", "deepseek/deepseek-v4.1-flash-1017")

    @property
    def memory_auto_extract(self) -> bool:
        return _strict_flag("MEMORY_AUTO_EXTRACT", True)

    @property
    def memory_extract_confidence(self) -> float:
        return _bounded_float("MEMORY_EXTRACT_CONFIDENCE", 0.7)

    @property
    def memory_dedup_cosine(self) -> float:
        return _bounded_float("MEMORY_DEDUP_COSINE", 0.97)

    @property
    def memory_extract_hourly_limit(self) -> int:
        return _int_at_least("MEMORY_EXTRACT_HOURLY_LIMIT", 30, 1)

    @property
    def memory_facts_limit(self) -> int:
        return _int_at_least("MEMORY_FACTS_LIMIT", 200, 10)

    @property
    def memory_top_k(self) -> int:
        return _int_between("MEMORY_TOP_K", 8, 1, 50)

    @property
    def memory_prompt_tokens(self) -> int:
        return _int_at_least("MEMORY_PROMPT_TOKENS", 600, 100)

    @property
    def memory_file_max_mb(self) -> int:
        """Потолок байтов файла памяти. Верх диапазона совпадает с ``UPLOAD_MAX_MB``.

        Дефолт меньше: вложение качается в память процесса, а не стримится на диск,
        как файл по одноразовой ссылке.
        """
        return _int_between("MEMORY_FILE_MAX_MB", 50, 1, 512)

    @property
    def memory_files_limit(self) -> int:
        return _int_at_least("MEMORY_FILES_LIMIT", 50, 1)

    @property
    def memory_ingest_hourly_limit(self) -> int:
        return _int_at_least("MEMORY_INGEST_HOURLY_LIMIT", 10, 1)

    @property
    def memory_ingest_max_concurrent(self) -> int:
        return _int_between("MEMORY_INGEST_MAX_CONCURRENT", 2, 1, 16)

    @property
    def memory_chunk_tokens(self) -> int:
        return _int_at_least("MEMORY_CHUNK_TOKENS", 600, 50)

    @property
    def memory_chunk_overlap(self) -> int:
        """Меньше длины чанка: иначе перекрытие съедает весь фрагмент."""
        overlap = _non_negative_int("MEMORY_CHUNK_OVERLAP", 100)
        if overlap >= self.memory_chunk_tokens:
            raise ValueError(
                "MEMORY_CHUNK_OVERLAP должен быть меньше MEMORY_CHUNK_TOKENS"
            )
        return overlap

    @property
    def memory_max_chunks_per_file(self) -> int:
        return _int_between("MEMORY_MAX_CHUNKS_PER_FILE", 400, 1, 2000)

    @property
    def memory_search_top_k(self) -> int:
        return _int_between("MEMORY_SEARCH_TOP_K", 6, 1, 50)

    @property
    def memory_search_min_score(self) -> float:
        raw = _stripped("MEMORY_SEARCH_MIN_SCORE")
        if not raw:
            return 0.01
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"MEMORY_SEARCH_MIN_SCORE={raw!r} не число") from exc
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"MEMORY_SEARCH_MIN_SCORE={value} должен быть от 0 до 1")
        return value

    @property
    def memory_search_max_tokens(self) -> int:
        return _int_at_least("MEMORY_SEARCH_MAX_TOKENS", 3000, 100)

    @property
    def memory_vision_max_pages(self) -> int:
        return _int_between("MEMORY_VISION_MAX_PAGES", 10, 1, 50)

    @property
    def memory_vision_caption_tokens(self) -> int:
        return _int_at_least("MEMORY_VISION_CAPTION_TOKENS", 400, 50)

    @property
    def memory_vision_model(self) -> str:
        return _model("MEMORY_VISION_MODEL", "google/gemini-3.8-flash")

    @property
    def memory_rerank_enabled(self) -> bool:
        return _strict_flag("MEMORY_RERANK_ENABLED", False)

    @property
    def memory_rerank_model(self) -> str:
        return _model("MEMORY_RERANK_MODEL", "deepseek/deepseek-v4.1-flash-1017")

    @property
    def memory_rerank_candidates(self) -> int:
        return _int_between("MEMORY_RERANK_CANDIDATES", 20, 1, 50)

    @property
    def memory_decay_enabled(self) -> bool:
        return _strict_flag("MEMORY_DECAY_ENABLED", True)

    @property
    def memory_fact_decay_days(self) -> int:
        return _int_at_least("MEMORY_FACT_DECAY_DAYS", 180, 1)

    @property
    def memory_superseded_keep_days(self) -> int:
        return _int_at_least("MEMORY_SUPERSEDED_KEEP_DAYS", 30, 1)

    @property
    def memory_failed_keep_days(self) -> int:
        return _int_at_least("MEMORY_FAILED_KEEP_DAYS", 7, 1)

    @property
    def memory_cleanup_cron_hour(self) -> int:
        """Час UTC. Ноль — полночь, его нельзя прогнать через проверку «больше нуля»."""
        raw = _stripped("MEMORY_CLEANUP_CRON_HOUR")
        if not raw:
            return 3
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"MEMORY_CLEANUP_CRON_HOUR={raw!r} не целое число"
            ) from exc
        if value < 0 or value > 23:
            raise ValueError(f"MEMORY_CLEANUP_CRON_HOUR={value} должен быть от 0 до 23")
        return value

    @property
    def memory_file_facts_enabled(self) -> bool:
        return _strict_flag("MEMORY_FILE_FACTS_ENABLED", True)

    @property
    def memory_file_facts_max_chunks(self) -> int:
        return _int_between("MEMORY_FILE_FACTS_MAX_CHUNKS", 60, 1, 400)

    @property
    def memory_file_facts_window_chars(self) -> int:
        return _int_between("MEMORY_FILE_FACTS_WINDOW_CHARS", 6000, 100, 50000)

    @property
    def memory_file_facts_limit(self) -> int:
        return _int_between("MEMORY_FILE_FACTS_LIMIT", 20, 1, 100)

    @property
    def memory_file_facts_hourly_limit(self) -> int:
        return _int_at_least("MEMORY_FILE_FACTS_HOURLY_LIMIT", 5, 1)


_SETTINGS = Settings()
_snapshot: dict[str, object] | None = None


def get_settings() -> Settings:
    """Общий объект настроек. После старта отдаёт замороженный снимок."""
    return _SETTINGS


def reset_settings_cache() -> None:
    """Сбрасывает снимок. Нужен тестам между проверками окружения."""
    global _snapshot
    _snapshot = None


def require_valid_settings() -> None:
    """Читает все настройки один раз. Опечатка завершает процесс до polling.

    Успешный проход замораживает значения: дальнейшие обращения не читают
    ``os.environ``.
    """
    global _snapshot
    previous = _snapshot
    _snapshot = None
    settings = get_settings()
    loaded: dict[str, object] = {}
    problems: list[str] = []
    for name, attr in vars(Settings).items():
        if not isinstance(attr, property):
            continue
        try:
            loaded[name] = getattr(settings, name)
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        _snapshot = previous
        for item in problems:
            logger.error("invalid_setting", error=item)
        raise SystemExit(1)
    _snapshot = loaded
