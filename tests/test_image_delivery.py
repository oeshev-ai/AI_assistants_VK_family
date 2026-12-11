"""Повторная доставка картинки с CDN Polza без новой генерации."""

from __future__ import annotations

import base64
import builtins
import json

import pytest
from redis.exceptions import RedisError, WatchError

from app.bot.file_retry import bind_file_delivery
from app.bot.image_retry import (
    IMAGE_EXPIRED_TEXT,
    IMAGE_KEEP_TEXT,
    IMAGE_LATE_CAPTION,
    IMAGE_RETRY_TEXT,
    bind_image_delivery,
    deliver_due,
    image_delivery_tick,
    telegram_photo_needs_document,
)
from app.bot.photo_flow import _deliver_images
from app.bot.runtime import _send_generated_image
from app.llm.errors import AssistAIError
from app.storage.file_delivery import InMemoryFileDeliveryStore
from app.storage.image_delivery import (
    IMAGE_DELIVERY_TTL_SECONDS,
    ImageDelivery,
    InMemoryImageDeliveryStore,
    RedisImageDeliveryStore,
    delivery_clock,
    retry_delay_seconds,
)
from app.vk.errors import SendMessage, VkBadRequest, VkNetworkError, VkRetryAfter


class _Chat:
    id = 5


class _User:
    id = 9


class _Message:
    chat = _Chat()
    from_user = _User()


class _Bot:
    def __init__(self) -> None:
        self.photos: list[tuple[int, str | None]] = []
        self.texts: list[str] = []

    async def send_photo(
        self,
        chat_id: int,
        photo: object,
        caption: str | None = None,
        request_timeout: int | None = None,
    ) -> None:
        self.photos.append((chat_id, caption))

    async def send_message(self, chat_id: int, text: str) -> None:
        self.texts.append(text)

    async def send_document(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("document")


class _Redis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.sets: dict[str, builtins.set[str]] = {}
        self.ttl: dict[str, int | None] = {}
        self.scans = 0

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.kv[key] = value
        self.ttl[key] = ex

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def delete(self, key: str) -> None:
        self.kv.pop(key, None)

    async def sadd(self, key: str, member: str) -> None:
        self.sets.setdefault(key, set()).add(member)

    async def srem(self, key: str, member: str) -> None:
        self.sets.get(key, set()).discard(member)

    async def smembers(self, key: str) -> builtins.set[str]:
        self.scans += 1
        return set(self.sets.get(key, set()))

    async def expire(self, key: str, seconds: int) -> None:
        self.ttl[key] = seconds

    def pipeline(self, transaction: bool = True) -> _Pipe:
        return _Pipe(self)


class _Pipe:
    def __init__(self, redis: _Redis) -> None:
        self._redis = redis
        self._watched: str | None = None
        self._snapshot: str | None = None
        self._ops: list[tuple[object, ...]] = []

    async def __aenter__(self) -> _Pipe:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def watch(self, key: str) -> None:
        self._watched = key
        self._snapshot = self._redis.kv.get(key)

    async def unwatch(self) -> None:
        self._watched = None

    async def get(self, key: str) -> str | None:
        return self._redis.kv.get(key)

    def multi(self) -> None:
        self._ops = []

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self._ops.append(("set", key, value, ex))

    def sadd(self, key: str, member: str) -> None:
        self._ops.append(("sadd", key, member))

    def expire(self, key: str, seconds: int) -> None:
        self._ops.append(("expire", key, seconds))

    async def execute(self) -> None:
        if (
            self._watched is not None
            and self._redis.kv.get(self._watched) != self._snapshot
        ):
            raise WatchError()
        for op in self._ops:
            kind = op[0]
            if kind == "set":
                _, key, value, ex = op
                assert isinstance(key, str)
                assert isinstance(value, str)
                assert isinstance(ex, int)
                await self._redis.set(key, value, ex=ex)
            elif kind == "sadd":
                _, key, member = op
                assert isinstance(key, str)
                assert isinstance(member, str)
                await self._redis.sadd(key, member)
            elif kind == "expire":
                _, key, seconds = op
                assert isinstance(key, str)
                assert isinstance(seconds, int)
                await self._redis.expire(key, seconds)
        self._ops = []


def test_retry_copy_promises_repeats_without_a_new_generation() -> None:
    for text in (IMAGE_RETRY_TEXT, IMAGE_EXPIRED_TEXT, IMAGE_LATE_CAPTION):
        assert "://" not in text
        assert "{" not in text
    assert "будут повторяться" in IMAGE_RETRY_TEXT
    assert "не запускается" in IMAGE_RETRY_TEXT
    assert "7 дней" in IMAGE_RETRY_TEXT
    assert IMAGE_DELIVERY_TTL_SECONDS == 7 * 24 * 3600
    assert retry_delay_seconds(0) == 60
    assert retry_delay_seconds(10) == 1800


@pytest.mark.asyncio
async def test_public_https_is_kept_and_private_hosts_are_not() -> None:
    store = InMemoryImageDeliveryStore()
    assert await store.add(1, 2, "https://s3.polza.ai/a.png", "image.png", now=10)
    assert await store.add(1, 2, "https://cdn.example/a.png", "image.png", now=10)
    assert (
        await store.add(1, 2, "http://s3.polza.ai/a.png", "image.png", now=10) is False
    )
    assert (
        await store.add(1, 2, "https://127.0.0.1/a.png", "image.png", now=10) is False
    )
    record = (await store.due(70))[0]
    assert record.urls == [
        "https://s3.polza.ai/a.png",
        "https://cdn.example/a.png",
    ]
    assert record.created_at == 10
    assert record.not_before == 70


@pytest.mark.asyncio
async def test_send_failure_schedules_the_same_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryImageDeliveryStore()
    bind_image_delivery(store)

    async def _boom(_url: str) -> bytes:
        raise AssistAIError("Не удалось скачать изображение с CDN провайдера.")

    monkeypatch.setattr("app.bot.outbound_media._download_image_url", _boom)
    try:
        with pytest.raises(AssistAIError) as info:
            await _send_generated_image(
                _Message(),  # type: ignore[arg-type]
                "https://s3.polza.ai/paid.png",
                0,
            )
    finally:
        bind_image_delivery(None)
    assert info.value.message == IMAGE_RETRY_TEXT
    waiting = await store.due(10**12)
    assert waiting[0].chat_id == 5
    assert waiting[0].urls == ["https://s3.polza.ai/paid.png"]
    assert waiting[0].filenames == ["image.png"]


class _FileBot(_Bot):
    def __init__(self) -> None:
        super().__init__()
        self.documents: list[tuple[int, str | None]] = []

    async def send_document(self, *args: object, **kwargs: object) -> None:
        chat_id = kwargs.get("chat_id", args[0] if args else 0)
        caption = kwargs.get("caption")
        if not isinstance(chat_id, int):
            chat_id = 0
        if caption is not None and not isinstance(caption, str):
            caption = str(caption)
        self.documents.append((chat_id, caption))


@pytest.mark.asyncio
async def test_due_download_sends_a_saved_file_choice() -> None:
    store = InMemoryImageDeliveryStore()
    await store.add(
        5,
        9,
        "https://s3-alt.polza.ai/b.png",
        "image.png",
        now=0,
        as_file=True,
    )
    bot = _FileBot()

    async def _ok(_url: str) -> bytes:
        return b"png"

    await deliver_due(bot, store, _ok, now=60)  # type: ignore[arg-type]
    assert bot.photos == []
    assert bot.documents == [(5, IMAGE_LATE_CAPTION)]


@pytest.mark.asyncio
async def test_due_download_sends_photo_and_drops_the_record() -> None:
    store = InMemoryImageDeliveryStore()
    await store.add(5, 9, "https://s3-alt.polza.ai/b.png", "image_2.png", now=0)
    bot = _Bot()

    async def _ok(_url: str) -> bytes:
        return b"png"

    await deliver_due(bot, store, _ok, now=60)  # type: ignore[arg-type]
    assert bot.photos == [(5, IMAGE_LATE_CAPTION)]
    assert await store.due(10**12) == []


@pytest.mark.asyncio
async def test_expired_delivery_tells_the_user_and_stops() -> None:
    store = InMemoryImageDeliveryStore()
    await store.add(5, 9, "https://s3.polza.ai/old.png", "image.png", now=0)
    bot = _Bot()

    async def _unused(_url: str) -> bytes:
        raise AssertionError("download")

    await deliver_due(
        bot,  # type: ignore[arg-type]
        store,
        _unused,
        now=IMAGE_DELIVERY_TTL_SECONDS,
    )
    assert bot.texts == [IMAGE_EXPIRED_TEXT]
    assert bot.photos == []
    assert await store.due(IMAGE_DELIVERY_TTL_SECONDS + 1) == []


@pytest.mark.asyncio
async def test_redis_roundtrip_keeps_ttl_from_the_first_save() -> None:
    redis = _Redis()
    store = RedisImageDeliveryStore(redis)  # type: ignore[arg-type]
    assert await store.add(3, 4, "https://s3.polza.ai/a.png", "image.png", now=100)
    assert await store.add(3, 4, "https://s3.polza.ai/b.png", "image_2.png", now=200)
    record = (await store.due(100 + 60))[0]
    assert record.created_at == 100
    assert record.urls == [
        "https://s3.polza.ai/a.png",
        "https://s3.polza.ai/b.png",
    ]
    assert redis.ttl["image_delivery:3:4"] == IMAGE_DELIVERY_TTL_SECONDS - 100
    assert redis.ttl["image_delivery:index"] == IMAGE_DELIVERY_TTL_SECONDS
    await store.delete(3, 4)
    assert await store.due(10**12) == []


@pytest.mark.asyncio
async def test_add_retries_when_the_record_changes_under_watch() -> None:
    redis = _Redis()
    store = RedisImageDeliveryStore(redis)  # type: ignore[arg-type]
    await store.add(3, 4, "https://s3.polza.ai/a.png", "image.png", now=100)
    real_pipeline = redis.pipeline
    raced = False

    def pipeline(transaction: bool = True) -> _Pipe:
        pipe = real_pipeline(transaction)
        real_get = pipe.get

        async def get(key: str) -> str | None:
            nonlocal raced
            value = await real_get(key)
            if raced or not value or "b.png" in value:
                return value
            raced = True
            payload = json.loads(value)
            payload["urls"].append("https://s3.polza.ai/c.png")
            payload["filenames"].append("image_3.png")
            payload["as_files"].append(False)
            redis.kv[key] = json.dumps(payload, ensure_ascii=False)
            return value

        pipe.get = get  # type: ignore[method-assign]
        return pipe

    redis.pipeline = pipeline  # type: ignore[method-assign]
    assert await store.add(3, 4, "https://s3.polza.ai/b.png", "image_2.png", now=120)
    record = (await store.due(160))[0]
    assert record.urls == [
        "https://s3.polza.ai/a.png",
        "https://s3.polza.ai/c.png",
        "https://s3.polza.ai/b.png",
    ]


def _network_error() -> VkNetworkError:
    return VkNetworkError(
        method=SendMessage(chat_id=1, text="x"),
        message="HTTP Client says - ServerDisconnectedError: Server disconnected",
    )


class _PhotoMessage(_Message):
    def __init__(self, *, fail_photos: int) -> None:
        self.fail_photos = fail_photos
        self.photos = 0
        self.documents = 0
        self.sent = object()

    async def answer_photo(self, **_kwargs: object) -> object:
        self.photos += 1
        if self.photos <= self.fail_photos:
            raise _network_error()
        return self.sent

    async def answer_document(self, **_kwargs: object) -> object:
        self.documents += 1
        raise _network_error()


@pytest.mark.asyncio
async def test_telegram_disconnect_retries_photo_then_keeps_the_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Обрыв sendPhoto не молчит: файл ставится в повторную доставку."""
    store = InMemoryImageDeliveryStore()
    bind_image_delivery(store)
    message = _PhotoMessage(fail_photos=10)

    async def _png(_url: str) -> bytes:
        return b"png"

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.bot.outbound_media._download_image_url", _png)
    monkeypatch.setattr("app.bot.outbound_media.asyncio.sleep", _no_sleep)
    try:
        with pytest.raises(AssistAIError) as info:
            await _send_generated_image(
                message,  # type: ignore[arg-type]
                "https://s3-alt.polza.ai/paid.png",
                0,
            )
    finally:
        bind_image_delivery(None)
    assert info.value.message == IMAGE_KEEP_TEXT
    assert message.photos == 4
    assert message.documents == 1
    waiting = await store.due(10**12)
    assert waiting[0].urls == ["https://s3-alt.polza.ai/paid.png"]


@pytest.mark.asyncio
async def test_messenger_rejection_keeps_the_paid_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Отказ мессенджера после скачивания не теряет уже оплаченный файл."""
    store = InMemoryImageDeliveryStore()
    bind_image_delivery(store)

    class _Rejected(_Message):
        def __init__(self) -> None:
            self.photos = 0

        async def answer_photo(self, **_kwargs: object) -> object:
            self.photos += 1
            raise VkBadRequest("upload token missing", code="upload.token")

    message = _Rejected()

    async def _png(_url: str) -> bytes:
        return b"png"

    monkeypatch.setattr("app.bot.outbound_media._download_image_url", _png)
    try:
        with pytest.raises(AssistAIError) as info:
            await _send_generated_image(
                message,  # type: ignore[arg-type]
                "https://s3-alt.polza.ai/paid.png",
                0,
            )
    finally:
        bind_image_delivery(None)
    assert info.value.message == IMAGE_KEEP_TEXT
    assert message.photos == 1
    waiting = await store.due(10**12)
    assert waiting[0].urls == ["https://s3-alt.polza.ai/paid.png"]


@pytest.mark.asyncio
async def test_telegram_disconnect_photo_succeeds_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = _PhotoMessage(fail_photos=2)

    async def _png(_url: str) -> bytes:
        return b"png"

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.bot.outbound_media._download_image_url", _png)
    monkeypatch.setattr("app.bot.outbound_media.asyncio.sleep", _no_sleep)
    sent = await _send_generated_image(
        message,  # type: ignore[arg-type]
        "https://s3-alt.polza.ai/paid.png",
        0,
    )
    assert sent is message.sent
    assert message.photos == 3
    assert message.documents == 0


def test_photo_size_and_type_errors_fall_back_to_document() -> None:
    assert telegram_photo_needs_document(RuntimeError("IMAGE_PROCESS_FAILED"))
    assert telegram_photo_needs_document(RuntimeError("PHOTO_INVALID_DIMENSIONS"))
    assert telegram_photo_needs_document(RuntimeError("file is too big"))
    assert telegram_photo_needs_document(RuntimeError("photo is undefined"))
    assert not telegram_photo_needs_document(
        RuntimeError("bot was blocked by the user")
    )


class _DeliveryBot:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.payloads: list[bytes] = []
        self.captions: list[str | None] = []
        self.texts: list[str] = []

    async def send_photo(
        self,
        chat_id: int,
        photo: object,
        caption: str | None = None,
        request_timeout: int | None = None,
    ) -> None:
        del chat_id, request_timeout
        if self.fail:
            raise VkNetworkError(
                method=SendMessage(chat_id=1, text="x"),
                message="Server disconnected",
            )
        data = getattr(photo, "data", None)
        assert isinstance(data, (bytes, bytearray))
        self.payloads.append(bytes(data))
        self.captions.append(caption)

    async def send_document(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("document")

    async def send_message(self, chat_id: int, text: str) -> None:
        del chat_id
        self.texts.append(text)


class _Bucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def upload_bytes(
        self, *, object_key: str, data: bytes, content_type: str
    ) -> None:
        del content_type
        self.objects[object_key] = data

    async def download_bytes(
        self, object_key: str, *, max_bytes: int | None = None
    ) -> bytes:
        del max_bytes
        return self.objects[object_key]

    async def delete_object(self, object_key: str) -> None:
        self.objects.pop(object_key, None)


async def _unused_download(_url: str) -> bytes:
    raise AssertionError("url download")


@pytest.mark.asyncio
async def test_tick_reads_the_index_once() -> None:
    redis = _Redis()
    store = RedisImageDeliveryStore(redis)  # type: ignore[arg-type]
    await store.add(61, 2, "https://s3.polza.ai/a.png", "image.png", now=0)
    redis.scans = 0

    async def _png(_url: str) -> bytes:
        return b"png"

    bot = _Bot()
    await image_delivery_tick(bot, store, _png, now=60)  # type: ignore[arg-type]
    assert redis.scans == 1
    assert bot.photos == [(61, IMAGE_LATE_CAPTION)]
    assert "image_delivery:61:2" not in redis.kv


@pytest.mark.asyncio
async def test_provider_job_bytes_are_sent_on_the_delivery_tick() -> None:
    raw = b"png-bytes"
    store = InMemoryImageDeliveryStore()
    now = delivery_clock()
    await store.add_job(41, 42, "proxyapi", "jobhex", now=now)
    due = now + retry_delay_seconds(0)
    bot = _DeliveryBot()

    async def _resume(provider: str, job_id: str) -> bytes:
        assert provider == "proxyapi"
        assert job_id == "jobhex"
        return raw

    await image_delivery_tick(bot, store, _unused_download, resume=_resume, now=due)  # type: ignore[arg-type]
    assert bot.payloads == [raw]
    assert bot.captions == [IMAGE_LATE_CAPTION]
    assert bot.texts == []
    assert await store.active(now) == []


@pytest.mark.asyncio
async def test_send_failure_keeps_the_provider_job() -> None:
    store = InMemoryImageDeliveryStore()
    now = delivery_clock()
    await store.add_job(47, 42, "polza", "jobhex", now=now)
    due = now + retry_delay_seconds(0)
    bot = _DeliveryBot(fail=True)

    async def _resume(_provider: str, _job_id: str) -> bytes:
        return b"png-bytes"

    await deliver_due(bot, store, _unused_download, resume=_resume, now=due)  # type: ignore[arg-type]
    assert bot.payloads == []
    assert bot.texts == []
    record = (await store.active(due))[0]
    assert record.jobs == [{"provider": "polza", "id": "jobhex"}]
    assert record.urls == []


@pytest.mark.asyncio
async def test_resume_error_keeps_the_paid_image_job() -> None:
    store = InMemoryImageDeliveryStore()
    now = delivery_clock()
    await store.add_job(51, 42, "polza", "jobhex", now=now)
    due = now + retry_delay_seconds(0)
    bot = _DeliveryBot()

    async def _resume(_provider: str, _job_id: str) -> bytes:
        raise RedisError("connection reset")

    with pytest.raises(RedisError):
        await deliver_due(bot, store, _unused_download, resume=_resume, now=due)  # type: ignore[arg-type]
    assert bot.texts == []
    record = (await store.active(due))[0]
    assert record.jobs == [{"provider": "polza", "id": "jobhex"}]


@pytest.mark.asyncio
async def test_failed_provider_job_stops_delivery() -> None:
    store = InMemoryImageDeliveryStore()
    now = delivery_clock()
    await store.add_job(49, 42, "polza", "jobhex", now=now)
    due = now + retry_delay_seconds(0)
    bot = _DeliveryBot()

    async def _resume(_provider: str, _job_id: str) -> bytes:
        raise AssistAIError("Картинка не получилась.", error_code="FAILED")

    await deliver_due(bot, store, _unused_download, resume=_resume, now=due)  # type: ignore[arg-type]
    assert bot.texts == ["Картинка не получилась."]
    assert bot.payloads == []
    assert await store.active(now) == []


def test_sent_prefix_survives_reload_and_drops_garbage() -> None:
    record = ImageDelivery.from_json(
        json.dumps(
            {
                "chat_id": 1,
                "user_id": 2,
                "urls": [],
                "filenames": [],
                "created_at": 1,
                "jobs": [
                    {"provider": "polza", "id": "jobhex", "sent": "2"},
                    {"provider": "polza", "id": "otherhex", "sent": "0"},
                    {"provider": "polza", "id": "thirdhex", "sent": "nope"},
                ],
            }
        )
    )
    assert record is not None
    assert record.jobs == [
        {"provider": "polza", "id": "jobhex", "sent": "2"},
        {"provider": "polza", "id": "otherhex"},
        {"provider": "polza", "id": "thirdhex"},
    ]


class _Frame:
    def __init__(self, file_id: str) -> None:
        self.file_id = file_id


class _SentFrame:
    def __init__(self, file_id: str) -> None:
        self.photo = [_Frame(file_id)]


class _FloodChat:
    id = 81


class _FloodAlbum:
    def __init__(self) -> None:
        self.chat = _FloodChat()
        self.from_user = _User()
        self.calls = 0

    async def answer_photo(self, **_kwargs: object) -> _SentFrame:
        self.calls += 1
        if self.calls == 1:
            raise VkRetryAfter(
                method=SendMessage(chat_id=self.chat.id, text="x"),
                message="flood",
                retry_after=45,
            )
        return _SentFrame("second")

    async def answer_document(self, **_kwargs: object) -> None:
        raise AssertionError("document")


@pytest.mark.asyncio
async def test_long_flood_keeps_the_frame_and_sends_the_next() -> None:
    first = base64.b64encode(b"frame-one").decode("ascii")
    second = base64.b64encode(b"frame-two").decode("ascii")
    file_store = InMemoryFileDeliveryStore()
    bucket = _Bucket()
    bind_file_delivery(file_store, bucket)  # type: ignore[arg-type]
    message = _FloodAlbum()
    try:
        kept, error = await _deliver_images(message, [first, second], as_file=False)
    finally:
        bind_file_delivery(None)
    assert error is None
    assert kept == "second"
    assert message.calls == 2
    assert list(bucket.objects.values()) == [b"frame-one"]
    waiting = await file_store.due(10**12)
    assert waiting[0].files[0].filename == "image.png"
    assert waiting[0].files[0].kind == "document"
    assert waiting[0].files[0].mime == "image/png"
