"""Сообщения, кнопки и бот поверх клиента VK."""

from __future__ import annotations

import io
import json
import re
from typing import Any, TypeGuard
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import structlog

from app.vk.client import VkClient
from app.vk.errors import (
    VkAuthError,
    VkBadRequest,
    VkKeyboardError,
    VkNetworkError,
    VkPermissionError,
)
from app.vk.plain import to_plain

logger = structlog.get_logger("vk.types")

# video.save с ключом сообщества стабильно отвечает кодом 5. После первого
# такого отказа следующие ролики сразу уходят документом.
_VIDEO_SAVE_DENIED = False

_UNSET = object()
_MAX_BUTTONS = 10
_MAX_ROWS = 6
_MAX_PER_ROW = 5
_LABEL_LIMIT = 40
_SNACKBAR_LIMIT = 90
_EDIT_LIMIT = 4096
_SEND_LIMIT = 9000

MessageId = str | int


def is_message_id(value: object) -> TypeGuard[MessageId]:
    """Id сообщения: положительное число или непустая строка."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, str) and bool(value)


class VkObject:
    """База событий для middleware."""


class User:
    def __init__(
        self,
        id: int,
        *,
        first_name: str = "",
        is_bot: bool = False,
        username: str | None = None,
    ) -> None:
        self.id = id
        self.first_name = first_name
        self.is_bot = is_bot
        self.username = username


class Chat:
    def __init__(self, id: int, type: str = "dialog") -> None:
        self.id = id
        self.type = type


class File:
    """Вложение. ``file_id`` — URL, по которому бот скачивает байты."""

    def __init__(
        self,
        file_id: str,
        *,
        file_unique_id: str = "",
        file_size: int | None = None,
        file_name: str | None = None,
        mime_type: str | None = None,
        duration: int | None = None,
        width: int | None = None,
        height: int | None = None,
        length: int | None = None,
        doc_ref: str = "",
        peer_id: int = 0,
        cmid: int = 0,
    ) -> None:
        self.file_id = file_id
        self.file_unique_id = file_unique_id
        self.file_size = file_size
        self.file_name = file_name
        self.mime_type = mime_type
        self.duration = duration
        self.width = width
        self.height = height
        self.length = length
        # ``owner_id_id`` или с access_key: запасной путь через docs.getById.
        self.doc_ref = doc_ref
        self.peer_id = int(peer_id or 0)
        self.cmid = int(cmid or 0)


class BufferedInputFile:
    def __init__(self, file: bytes, filename: str) -> None:
        self.data = file
        self.filename = filename


class InlineKeyboardButton:
    def __init__(
        self,
        text: str,
        callback_data: str | None = None,
        style: str | None = None,
        **_kwargs: object,
    ) -> None:
        self.text = text
        self.callback_data = callback_data
        self.style = style


class InlineKeyboardMarkup:
    def __init__(
        self,
        inline_keyboard: list[list[InlineKeyboardButton]],
        *,
        persistent: bool = False,
    ) -> None:
        self.inline_keyboard = inline_keyboard
        self.persistent = persistent
        _check_keyboard(inline_keyboard)


class KeyboardButton:
    def __init__(self, text: str, **_kwargs: object) -> None:
        self.text = text


class ReplyKeyboardMarkup:
    """Сохранён как тип. В VK уходит inline-кнопками с callback = текст."""

    def __init__(
        self,
        keyboard: list[list[KeyboardButton]],
        resize_keyboard: bool = True,
        is_persistent: bool = True,
        **_kwargs: object,
    ) -> None:
        self.keyboard = keyboard
        self.resize_keyboard = resize_keyboard
        self.is_persistent = is_persistent


class BotCommand:
    def __init__(self, command: str, description: str) -> None:
        self.command = command
        self.description = description


_STYLE_COLOR = {
    "success": "positive",
    "positive": "positive",
    "danger": "negative",
    "negative": "negative",
}


def _label(text: str) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= _LABEL_LIMIT:
        return cleaned
    return cleaned[: _LABEL_LIMIT - 1] + "…"


def _color(style: str | None) -> str:
    if not style:
        return "secondary"
    return _STYLE_COLOR.get(style.strip().lower(), "secondary")


def _check_keyboard(rows: list[list[Any]]) -> None:
    """Лимиты inline: 10 кнопок, 6 рядов, 5 в ряду. Иначе исключение."""
    if len(rows) > _MAX_ROWS:
        raise VkKeyboardError(
            f"keyboard has {len(rows)} rows, limit {_MAX_ROWS}",
            code="keyboard.rows",
        )
    total = 0
    for row in rows:
        if len(row) > _MAX_PER_ROW:
            raise VkKeyboardError(
                f"keyboard row has {len(row)} buttons, limit {_MAX_PER_ROW}",
                code="keyboard.row",
            )
        total += len(row)
    if total > _MAX_BUTTONS:
        raise VkKeyboardError(
            f"keyboard has {total} buttons, limit {_MAX_BUTTONS}",
            code="keyboard.buttons",
        )


def keyboard_attachment(markup: object | None) -> dict[str, Any] | None:
    """JSON клавиатуры VK. Пустая клавиатура — ``None``.

    ``callback_data`` кладётся в ``payload.d`` как есть: фильтры ``F.data``
    читают это поле без правок.
    """
    rows: list[list[dict[str, Any]]] = []
    if isinstance(markup, InlineKeyboardMarkup):
        source = markup.inline_keyboard
        for inline_row in source:
            buttons: list[dict[str, Any]] = []
            for button in inline_row:
                label = _label(button.text or "")
                payload = button.callback_data or ""
                if not label or not payload:
                    continue
                buttons.append(
                    {
                        "action": {
                            "type": "callback",
                            "label": label,
                            "payload": json.dumps({"d": payload}, ensure_ascii=False),
                        },
                        "color": _color(getattr(button, "style", None)),
                    }
                )
            if buttons:
                rows.append(buttons)
    elif isinstance(markup, ReplyKeyboardMarkup):
        for reply_buttons in markup.keyboard:
            reply_row: list[dict[str, Any]] = []
            for reply_button in reply_buttons:
                label = _label(reply_button.text or "")
                if not label:
                    continue
                reply_row.append(
                    {
                        "action": {
                            "type": "callback",
                            "label": label,
                            "payload": json.dumps({"d": label}, ensure_ascii=False),
                        },
                        "color": "secondary",
                    }
                )
            if reply_row:
                rows.append(reply_row)
    if not rows:
        return None
    _check_keyboard(rows)
    persistent = bool(getattr(markup, "persistent", False))
    keyboard: dict[str, Any] = {"inline": not persistent, "buttons": rows}
    if persistent:
        keyboard["one_time"] = False
    return keyboard


class Message(VkObject):
    def __init__(
        self,
        *,
        message_id: str | int = "",
        chat: Chat | None = None,
        from_user: User | None = None,
        text: str | None = None,
        caption: str | None = None,
        photo: list[File] | None = None,
        voice: File | None = None,
        audio: File | None = None,
        video: File | None = None,
        video_note: File | None = None,
        document: File | None = None,
        documents: list[File] | None = None,
        media_group_id: str | None = None,
        bot: Bot | None = None,
        date: object = None,
        conversation_message_id: int | None = None,
        unsupported: str | None = None,
    ) -> None:
        self.message_id = message_id
        self.chat = chat or Chat(id=0)
        self.from_user = from_user
        self.text = text
        self.caption = caption
        self.photo = photo
        self.voice = voice
        self.audio = audio
        self.video = video
        self.video_note = video_note
        self.document = document
        self.documents = (
            list(documents) if documents else ([document] if document else [])
        )
        self.media_group_id = media_group_id
        self.bot = bot
        self.date = date
        self.conversation_message_id = (
            int(conversation_message_id)
            if isinstance(conversation_message_id, int)
            else positive_int(message_id)
        )
        self.unsupported = unsupported

    @classmethod
    def model_validate(cls, data: dict[str, Any]) -> Message:
        """Собирает сообщение из словаря (тесты и разбор апдейта)."""
        chat_raw = data.get("chat") or {"id": 0, "type": "dialog"}
        chat = (
            chat_raw
            if isinstance(chat_raw, Chat)
            else Chat(
                id=int(chat_raw["id"]), type=str(chat_raw.get("type") or "dialog")
            )
        )
        user_raw = data.get("from_user") or data.get("from")
        user = _user(user_raw)
        photos = data.get("photo")
        photo = None
        if isinstance(photos, list):
            photo = [
                item for item in (_file(raw) for raw in photos) if item is not None
            ]
        cmid = data.get("conversation_message_id")
        return cls(
            message_id=data.get("message_id", ""),
            chat=chat,
            from_user=user,
            text=data.get("text"),
            caption=data.get("caption"),
            photo=photo,
            voice=_file(data.get("voice")),
            audio=_file(data.get("audio")),
            video=_file(data.get("video")),
            video_note=_file(data.get("video_note")),
            document=_file(data.get("document")),
            media_group_id=data.get("media_group_id"),
            date=data.get("date"),
            conversation_message_id=int(cmid) if isinstance(cmid, int) else None,
        )

    async def answer(
        self,
        text: str,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._bot().send_message(
            self.chat.id, text, reply_markup=reply_markup
        )

    async def edit_text(
        self,
        text: str,
        reply_markup: object = _UNSET,
        **_kwargs: object,
    ) -> Message:
        return await self._bot().edit_message_text(
            chat_id=self.chat.id,
            message_id=self.conversation_message_id or self.message_id,
            text=text,
            reply_markup=reply_markup,
        )

    async def edit_reply_markup(self, reply_markup: object | None = None) -> None:
        await self._bot().edit_message_reply_markup(
            chat_id=self.chat.id,
            message_id=self.conversation_message_id or self.message_id,
            reply_markup=reply_markup,
        )

    async def delete(self) -> None:
        await self._bot().delete_message(
            chat_id=self.chat.id,
            message_id=self.conversation_message_id or self.message_id,
        )

    async def answer_photo(
        self,
        photo: object = None,
        caption: str | None = None,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._bot().send_photo(
            self.chat.id, photo, caption=caption, reply_markup=reply_markup
        )

    async def answer_document(
        self,
        document: object = None,
        caption: str | None = None,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._bot().send_document(
            self.chat.id, document, caption=caption, reply_markup=reply_markup
        )

    async def answer_video(
        self,
        video: object = None,
        caption: str | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._bot().send_video(self.chat.id, video, caption=caption)

    async def answer_voice(self, voice: object = None, **_kwargs: object) -> Message:
        return await self._bot().send_audio(self.chat.id, voice, as_voice=True)

    async def answer_audio(self, audio: object = None, **_kwargs: object) -> Message:
        return await self._bot().send_audio(self.chat.id, audio, as_voice=False)

    def _bot(self) -> Bot:
        if self.bot is None:
            raise RuntimeError("bot is not attached")
        return self.bot


class CallbackQuery(VkObject):
    def __init__(
        self,
        *,
        id: str,
        data: str,
        from_user: User,
        message: Message | None,
        bot: Bot | None,
    ) -> None:
        self.id = id
        self.data = data
        self.from_user = from_user
        self.message = message
        self.bot = bot

    async def answer(
        self,
        text: str | None = None,
        show_alert: bool = False,
        **_kwargs: object,
    ) -> None:
        del show_alert
        if self.bot is None:
            return
        peer_id = (
            self.message.chat.id if self.message is not None else self.from_user.id
        )
        await self.bot.answer_callback(self.id, self.from_user.id, peer_id, text=text)


class Bot:
    """Отправка в диалог сообщества."""

    def __init__(self, client: VkClient, *, group_id: int | None = None) -> None:
        self.client = client
        self.group_id = (
            int(group_id)
            if group_id is not None
            else int(getattr(client, "group_id", 0) or 0)
        )
        self.stopped: set[int] = set()

    async def send_message(
        self,
        chat_id: int,
        text: str,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        if int(chat_id) in self.stopped:
            logger.info("vk_send_skipped", chat_id=chat_id, reason="dialog_stopped")
            return Message(
                message_id="", chat=Chat(id=int(chat_id)), text=text, bot=self
            )
        plain = to_plain(text)[:_SEND_LIMIT]
        body: dict[str, Any] = {"text": plain}
        attachment = keyboard_attachment(reply_markup)
        if attachment is not None:
            body["keyboard"] = json.dumps(attachment, ensure_ascii=False)
        try:
            raw = await self.client.send_message(int(chat_id), body)
        except VkPermissionError as exc:
            self._remember_denied(int(chat_id), exc)
            logger.info(
                "vk_permission_drop",
                chat_id=chat_id,
                error_code=exc.error_code,
                error=str(exc),
            )
            return Message(
                message_id="", chat=Chat(id=int(chat_id)), text=plain, bot=self
            )
        return message_from_api(raw, self)

    async def edit_message_text(
        self,
        text: str,
        *,
        chat_id: int,
        message_id: str | int,
        reply_markup: object = _UNSET,
    ) -> Message:
        plain = to_plain(text)[:_EDIT_LIMIT]
        body: dict[str, Any] = {"text": plain}
        if reply_markup is not _UNSET:
            attachment = keyboard_attachment(reply_markup)
            body["keyboard"] = (
                json.dumps(attachment, ensure_ascii=False) if attachment else ""
            )
        cmid = positive_int(message_id)
        try:
            await self.client.edit_message(int(chat_id), cmid, body)
        except VkPermissionError as exc:
            logger.info(
                "vk_permission_drop",
                chat_id=chat_id,
                error_code=exc.error_code,
                error=str(exc),
            )
        return Message(
            message_id=message_id,
            conversation_message_id=cmid or None,
            chat=Chat(id=int(chat_id)),
            text=plain,
            bot=self,
        )

    async def edit_message_reply_markup(
        self,
        *,
        chat_id: int,
        message_id: str | int,
        reply_markup: object | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, str] | None:
        attachment = keyboard_attachment(reply_markup)
        body: dict[str, Any] = {
            "keyboard": json.dumps(attachment, ensure_ascii=False) if attachment else ""
        }
        # messages.edit требует текст или вложение. Снимок из Redis позволяет
        # не запрашивать сообщение заново на каждый клик.
        used = _snapshot_fields(snapshot)
        if used is None:
            current = await self._message_by_cmid(
                int(chat_id), positive_int(message_id)
            )
            used = {"text": "", "attachment": ""}
            if current is not None:
                text = current.get("text")
                if isinstance(text, str):
                    used["text"] = text[:_EDIT_LIMIT]
                used["attachment"] = _edit_attachment_tokens(current)
        if used["text"]:
            body["text"] = used["text"][:_EDIT_LIMIT]
        if used["attachment"]:
            body["attachment"] = used["attachment"]
        if used["text"] or used["attachment"]:
            body["keep_snippets"] = 1
        try:
            await self.client.edit_message(int(chat_id), positive_int(message_id), body)
        except VkPermissionError as exc:
            logger.info("vk_permission_drop", chat_id=chat_id, error=str(exc))
            return None
        return used

    async def _message_by_cmid(self, chat_id: int, cmid: int) -> dict[str, Any] | None:
        if cmid <= 0:
            return None
        group_id = getattr(self.client, "group_id", None) or None
        try:
            raw = await self.client.call(
                "messages.getByConversationMessageId",
                peer_id=int(chat_id),
                conversation_message_ids=str(cmid),
                group_id=group_id,
            )
        except (VkBadRequest, VkNetworkError, VkPermissionError):
            return None
        return _message_with_cmid(raw, cmid)

    async def delete_message(self, *, chat_id: int, message_id: str | int) -> None:
        if not is_message_id(message_id):
            return
        cmid = positive_int(message_id)
        if cmid <= 0:
            return
        try:
            await self.client.delete_messages(int(chat_id), [cmid])
        except (VkBadRequest, VkNetworkError, VkPermissionError) as exc:
            logger.info("vk_delete_skipped", chat_id=chat_id, error=str(exc))

    async def send_chat_action(self, *, chat_id: int, action: str = "typing") -> None:
        name = "typing" if action in {"typing", "typing_on"} else action
        try:
            await self.client.set_activity(int(chat_id), name)
        except (VkBadRequest, VkNetworkError, VkPermissionError):
            logger.debug("typing_failed", chat_id=chat_id)

    async def send_photo(
        self,
        chat_id: int,
        photo: object,
        caption: str | None = None,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._send_bytes(
            chat_id,
            kind="image",
            payload=photo,
            filename="photo.jpg",
            caption=caption,
            reply_markup=reply_markup,
        )

    async def send_document(
        self,
        chat_id: int,
        document: object = None,
        caption: str | None = None,
        reply_markup: object | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._send_bytes(
            chat_id,
            kind="file",
            payload=document,
            filename="file.bin",
            caption=caption,
            reply_markup=reply_markup,
        )

    async def send_video(
        self,
        chat_id: int,
        video: object,
        caption: str | None = None,
        **_kwargs: object,
    ) -> Message:
        return await self._send_bytes(
            chat_id,
            kind="video",
            payload=video,
            filename="video.mp4",
            caption=caption,
            reply_markup=None,
        )

    async def send_voice(
        self, chat_id: int, voice: object, **_kwargs: object
    ) -> Message:
        return await self.send_audio(chat_id, voice, as_voice=True)

    async def send_audio(
        self,
        chat_id: int,
        audio: object,
        *,
        as_voice: bool = False,
        **_kwargs: object,
    ) -> Message:
        return await self._send_bytes(
            chat_id,
            kind="audio" if as_voice else "file",
            payload=audio,
            filename="audio.ogg" if as_voice else "audio.bin",
            caption=None,
            reply_markup=None,
        )

    async def _send_bytes(
        self,
        chat_id: int,
        *,
        kind: str,
        payload: object,
        filename: str,
        caption: str | None,
        reply_markup: object | None,
    ) -> Message:
        data, name = _bytes_of(payload, filename)
        if kind == "image":
            token = await self.client.upload_photo(int(chat_id), data, name)
        elif kind == "video":
            token = await self._video_or_doc(int(chat_id), data, name)
        elif kind == "audio":
            token, caption = await self._voice_or_doc(int(chat_id), data, name, caption)
        else:
            token = await self.client.upload_doc(int(chat_id), data, name)
        return await self._send_attachment(
            chat_id, token, caption=caption, reply_markup=reply_markup
        )

    async def _video_or_doc(self, chat_id: int, data: bytes, name: str) -> str:
        import asyncio

        from app.infra.settings import get_settings
        from app.vk.uploads import VIDEO_PROCESS_PAUSE

        global _VIDEO_SAVE_DENIED
        doc_name = name if name.lower().endswith(".mp4") else "video.mp4"
        if _VIDEO_SAVE_DENIED or get_settings().vk_video_as_doc:
            return await self.client.upload_doc(chat_id, data, doc_name)
        try:
            token = await self.client.upload_video(data, name)
            await asyncio.sleep(VIDEO_PROCESS_PAUSE)
            return token
        except VkAuthError as exc:
            if exc.error_code == 5:
                _VIDEO_SAVE_DENIED = True
            logger.info("vk_video_doc_fallback", chat_id=chat_id, error=str(exc))
            return await self.client.upload_doc(chat_id, data, doc_name)
        except (TimeoutError, VkBadRequest, VkNetworkError) as exc:
            logger.info("vk_video_doc_fallback", chat_id=chat_id, error=str(exc))
            return await self.client.upload_doc(chat_id, data, doc_name)

    async def _voice_or_doc(
        self, chat_id: int, data: bytes, name: str, caption: str | None
    ) -> tuple[str, str | None]:
        opus: bytes | None = None
        try:
            from app.media.media_utils import to_opus_ogg

            opus = await to_opus_ogg(data)
            token = await self.client.upload_audio_message(chat_id, opus, "voice.ogg")
            return token, caption
        except Exception as exc:
            logger.info("vk_voice_doc_fallback", chat_id=chat_id, error=str(exc))
            payload = opus if opus else data
            fallback = _voice_doc_name(name, payload)
            token = await self.client.upload_doc(chat_id, payload, fallback)
            note = "Голос не удалось отправить записью, файл ниже."
            return token, note if not caption else f"{note}\n{caption}"

    async def download(
        self,
        file: object,
        destination: io.BytesIO | None = None,
        *,
        max_bytes: int | None = None,
    ) -> io.BytesIO:
        file_id = (
            file if isinstance(file, str) else str(getattr(file, "file_id", "") or "")
        )
        known = getattr(file, "file_size", None)
        limit = max_bytes
        if limit is None and isinstance(known, int) and known > 0:
            limit = known
        buffer = destination if destination is not None else io.BytesIO()
        queue: list[str] = []
        seen: set[str] = set()
        asked_api = False
        last = "html"

        def push(url: str) -> None:
            cleaned = _force_download_url(url)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                queue.append(cleaned)

        push(file_id)
        while queue:
            url = queue.pop(0)
            buffer.seek(0)
            buffer.truncate(0)
            try:
                await self.client.download(url, buffer, max_bytes=limit)
            except VkBadRequest as exc:
                if exc.code in {
                    "attachment.too_large",
                    "attachment.url",
                    "attachment.limit",
                }:
                    raise
                logger.info("vk_doc_download_skipped", code=exc.code)
                continue
            data = buffer.getvalue()
            problem = _payload_problem(data, file)
            if not problem:
                if url != _force_download_url(file_id):
                    logger.info("vk_doc_redownload", host=urlparse(url).netloc)
                return buffer
            last = problem
            if problem == "html":
                for extra in _cdn_urls(data):
                    push(extra)
            if not asked_api:
                asked_api = True
                for extra in await self._api_doc_urls(file):
                    push(extra)
        code = last if last in _PAYLOAD_TEXT else "html"
        raise VkBadRequest(_PAYLOAD_TEXT[code], code=f"attachment.{code}")

    async def _api_doc_urls(self, file: object) -> list[str]:
        """Прямые ссылки: сначала из сообщения, потом docs.getById.

        У ключа сообщества часто нет права docs, а messages — есть.
        """
        urls: list[str] = []
        peer = int(getattr(file, "peer_id", 0) or 0)
        cmid = int(getattr(file, "cmid", 0) or 0)
        if peer and cmid:
            try:
                raw = await self.client.call(
                    "messages.getByConversationMessageId",
                    peer_id=peer,
                    conversation_message_ids=str(cmid),
                    group_id=getattr(self.client, "group_id", None) or None,
                )
            except (VkBadRequest, VkNetworkError, VkPermissionError) as exc:
                logger.info("vk_doc_message_refresh_failed", error=str(exc))
            else:
                urls.extend(_doc_urls_from_messages(raw, file))
        ref = str(getattr(file, "doc_ref", "") or "")
        if ref:
            fresh = await self._fresh_doc_url(ref)
            if fresh:
                urls.append(fresh)
        return urls

    async def _fresh_doc_url(self, ref: str) -> str:
        try:
            raw = await self.client.call("docs.getById", docs=ref)
        except (VkBadRequest, VkNetworkError, VkPermissionError) as exc:
            logger.info("vk_doc_refresh_failed", error=str(exc))
            return ""
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            return str(raw[0].get("url") or "")
        return ""

    async def set_my_commands(self, commands: list[BotCommand]) -> None:
        """У VK нет меню команд. Вызов ничего не отправляет."""
        logger.debug("vk_set_my_commands_noop", count=len(commands))

    async def answer_callback(
        self,
        callback_id: str,
        user_id: int,
        peer_id: int,
        text: str | None = None,
    ) -> None:
        if text:
            event_data = json.dumps(
                {"type": "show_snackbar", "text": text[:_SNACKBAR_LIMIT]},
                ensure_ascii=False,
            )
        else:
            event_data = "{}"
        try:
            await self.client.send_message_event_answer(
                callback_id, int(user_id), int(peer_id), event_data
            )
        except (VkBadRequest, VkNetworkError, VkPermissionError) as exc:
            logger.debug("callback_answer_failed", error=str(exc))

    async def _send_attachment(
        self,
        chat_id: int,
        attachment: str,
        *,
        caption: str | None,
        reply_markup: object | None = None,
    ) -> Message:
        if int(chat_id) in self.stopped:
            logger.info("vk_send_skipped", chat_id=chat_id, reason="dialog_stopped")
            return Message(message_id="", chat=Chat(id=int(chat_id)), bot=self)
        body: dict[str, Any] = {"attachment": attachment}
        if caption:
            body["text"] = to_plain(caption)[:_SEND_LIMIT]
        keyboard = keyboard_attachment(reply_markup)
        if keyboard is not None:
            body["keyboard"] = json.dumps(keyboard, ensure_ascii=False)
        try:
            raw = await self.client.send_message(int(chat_id), body)
        except VkPermissionError as exc:
            self._remember_denied(int(chat_id), exc)
            logger.info("vk_permission_drop", chat_id=chat_id, error=str(exc))
            return Message(message_id="", chat=Chat(id=int(chat_id)), bot=self)
        return message_from_api(raw, self)

    def _remember_denied(self, chat_id: int, exc: VkPermissionError) -> None:
        """901: пользователю нельзя написать, пока он снова не разрешит сообщения."""
        if exc.error_code == 901:
            self.stopped.add(int(chat_id))


def _voice_doc_name(name: str, data: bytes) -> str:
    """Имя файла, если голосовое не удалось отправить пузырём.

    OGG Opus нельзя называть ``.mp3``: сервер загрузки отвечает ``wrong_music_file``.
    """
    lowered = (name or "").lower()
    if data.startswith(b"OggS") or lowered.endswith((".ogg", ".opus")):
        return "voice.ogg"
    if lowered.endswith(".mp3") or data.startswith(b"ID3"):
        return name if lowered.endswith(".mp3") else "voice.mp3"
    return name or "voice.bin"


def _bytes_of(payload: object, fallback: str) -> tuple[bytes, str]:
    if isinstance(payload, BufferedInputFile):
        return payload.data, payload.filename or fallback
    data = getattr(payload, "data", None)
    name = getattr(payload, "filename", None) or fallback
    if isinstance(data, bytes):
        return data, str(name)
    raise VkBadRequest("media payload has no bytes")


def _snapshot_fields(snapshot: dict[str, Any] | None) -> dict[str, str] | None:
    """Текст и вложение из кэша. Пустой снимок значит «надо спросить VK»."""
    if not isinstance(snapshot, dict):
        return None
    text = snapshot.get("text")
    media = snapshot.get("attachment")
    text_s = text[:_EDIT_LIMIT] if isinstance(text, str) else ""
    media_s = media if isinstance(media, str) else ""
    if not text_s and not media_s:
        return None
    return {"text": text_s, "attachment": media_s}


def _edit_attachment_tokens(message: dict[str, Any]) -> str:
    """Вложения в формате messages.edit, чтобы правка не стёрла файл."""
    parts: list[str] = []
    for item in message.get("attachments") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        obj = item.get(kind) if isinstance(kind, str) else None
        if not isinstance(kind, str) or not isinstance(obj, dict):
            continue
        owner = obj.get("owner_id")
        media = obj.get("id")
        if not isinstance(owner, int) or isinstance(owner, bool):
            continue
        if not isinstance(media, int) or isinstance(media, bool):
            continue
        token = f"{kind}{owner}_{media}"
        access = obj.get("access_key")
        if isinstance(access, str) and access:
            token = f"{token}_{access}"
        parts.append(token)
    return ",".join(parts)


def _message_with_cmid(raw: object, cmid: int) -> dict[str, Any] | None:
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return None
    found: dict[str, Any] | None = None
    for item in items:
        if not isinstance(item, dict):
            continue
        message = item.get("message")
        message = message if isinstance(message, dict) else item
        found = message
        if message.get("conversation_message_id") == cmid:
            return message
    return found


def latest_outgoing_cmid(raw: object, skip: set[int] | None = None) -> int | None:
    """Cmid последнего сообщения сообщества, которое ещё можно править.

    ``messages.getHistory`` не возвращает клавиатуру, поэтому ищем само
    сообщение. ``skip`` — экран с inline-кнопками и служебные реплики,
    которые удалятся в этом же ходе.
    """
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return None
    ignored = skip or set()
    for item in items:
        if not isinstance(item, dict):
            continue
        message = item.get("message")
        message = message if isinstance(message, dict) else item
        from_id = message.get("from_id")
        if not isinstance(from_id, int) or isinstance(from_id, bool) or from_id >= 0:
            continue
        cmid = message.get("conversation_message_id")
        if not isinstance(cmid, int) or isinstance(cmid, bool) or cmid <= 0:
            continue
        if cmid in ignored:
            continue
        return cmid
    return None


def positive_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value > 0 else 0
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0


def _user(raw: object) -> User | None:
    if isinstance(raw, User):
        return raw
    if not isinstance(raw, dict):
        return None
    user_id = raw.get("user_id", raw.get("id", raw.get("from_id")))
    if user_id is None:
        return None
    return User(
        id=int(user_id),
        first_name=str(raw.get("first_name") or raw.get("name") or ""),
        is_bot=bool(raw.get("is_bot") or False),
        username=raw.get("username"),
    )


_PAYLOAD_TEXT = {
    "html": "VK отдал страницу вместо файла. Пришлите видео ещё раз.",
    "truncated": "Файл скачался не целиком. Пришлите его ещё раз.",
    "broken": "Файл MP4 повреждён: нет заголовка. Пришлите его ещё раз.",
}


def _doc_ref(doc: dict[str, Any]) -> str:
    owner = doc.get("owner_id")
    media = doc.get("id")
    if isinstance(owner, bool) or isinstance(media, bool):
        return ""
    if not isinstance(owner, int) or not isinstance(media, int):
        return ""
    ref = f"{int(owner)}_{int(media)}"
    key = doc.get("access_key")
    if isinstance(key, str) and key.strip():
        return f"{ref}_{key.strip()}"
    return ref


def _payload_problem(data: bytes, file: object) -> str:
    """Пустая строка, если байты похожи на запрошенный файл."""
    if _looks_like_html(data):
        return "html"
    declared = getattr(file, "file_size", None)
    if (
        isinstance(declared, int)
        and declared > len(data) + 4096
        and len(data) < int(declared * 0.9)
    ):
        return "truncated"
    name = str(getattr(file, "file_name", "") or "").lower()
    if name.endswith((".mp4", ".m4v", ".mov", ".m4a", ".3gp")) and (
        b"ftyp" not in data[:64]
    ):
        return "broken"
    return ""


def _looks_like_html(data: bytes) -> bool:
    head = data[:256].lstrip().lower()
    return head.startswith((b"<html", b"<!doctype", b"<head", b"<body"))


def _force_download_url(url: str) -> str:
    """Страница vk.com/doc без ``dl=1`` — просмотрщик, не файл."""
    raw = (url or "").strip()
    if not raw.startswith(("http://", "https://")):
        return ""
    parts = urlparse(raw)
    host = parts.netloc.lower()
    if host not in {"vk.com", "m.vk.com", "vk.ru", "m.vk.ru"}:
        return raw
    if not parts.path.startswith("/doc"):
        return raw
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["dl"] = "1"
    return urlunparse(parts._replace(query=urlencode(query)))


_CDN_SUFFIXES = (
    "userapi.com",
    "vkuser.net",
    "vkuservideo.net",
    "vkuseraudio.net",
)
_CDN_URL = re.compile(r"https://[^\s\"'<>\\]+")


def _cdn_urls(data: bytes) -> list[str]:
    """Прямые адреса из HTML просмотрщика VK."""
    text = data.decode("utf-8", errors="ignore").replace("\\/", "/")
    text = text.replace("\\u0026", "&")
    found: list[str] = []
    for match in _CDN_URL.findall(text):
        host = urlparse(match).netloc.lower()
        if not any(
            host == suffix or host.endswith("." + suffix) for suffix in _CDN_SUFFIXES
        ):
            continue
        if match not in found:
            found.append(match)
        if len(found) >= 5:
            break
    return found


def _doc_urls_from_messages(raw: object, file: object) -> list[str]:
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    wanted = str(getattr(file, "file_name", "") or "")
    matched: list[str] = []
    rest: list[str] = []
    for item in items:
        message = item
        if isinstance(item, dict) and isinstance(item.get("message"), dict):
            message = item["message"]
        if not isinstance(message, dict):
            continue
        for attachment in message.get("attachments") or []:
            if not isinstance(attachment, dict) or attachment.get("type") != "doc":
                continue
            doc = attachment.get("doc")
            if not isinstance(doc, dict):
                continue
            url = str(doc.get("url") or "")
            if not url:
                continue
            title = str(doc.get("title") or "")
            if wanted and title == wanted:
                matched.append(url)
            else:
                rest.append(url)
    return matched or rest


def _file(raw: object) -> File | None:
    if isinstance(raw, File):
        return raw
    if not isinstance(raw, dict):
        return None
    file_id = raw.get("file_id") or raw.get("url") or ""
    size = raw.get("file_size", raw.get("size"))
    return File(
        file_id=str(file_id),
        file_unique_id=str(raw.get("file_unique_id") or ""),
        file_size=int(size) if isinstance(size, int) else None,
        file_name=raw.get("file_name") or raw.get("filename"),
        doc_ref=str(raw.get("doc_ref") or ""),
        mime_type=raw.get("mime_type"),
        duration=raw.get("duration") if isinstance(raw.get("duration"), int) else None,
        width=raw.get("width") if isinstance(raw.get("width"), int) else None,
        height=raw.get("height") if isinstance(raw.get("height"), int) else None,
        length=raw.get("length") if isinstance(raw.get("length"), int) else None,
    )


def _largest_photo_url(photo: dict[str, Any]) -> str:
    sizes = photo.get("sizes")
    if not isinstance(sizes, list) or not sizes:
        return str(photo.get("url") or "")
    best = ""
    best_area = -1
    for item in sizes:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "")
        if not url:
            continue
        raw_width = item.get("width")
        raw_height = item.get("height")
        width = raw_width if isinstance(raw_width, int) else 0
        height = raw_height if isinstance(raw_height, int) else 0
        area = width * height
        if area >= best_area:
            best_area = area
            best = url
    return best


def _mime_from_name(name: str) -> str:
    lower = name.casefold()
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith((".mp4", ".m4v")):
        return "video/mp4"
    if lower.endswith(".webm"):
        return "video/webm"
    if lower.endswith(".mp3"):
        return "audio/mpeg"
    if lower.endswith((".ogg", ".oga", ".opus")):
        return "audio/ogg"
    if lower.endswith(".wav"):
        return "audio/wav"
    return "application/octet-stream"


_HINT_VIDEO = "Видео из VK нельзя скачать. Пришлите его файлом (документом)."
_HINT_AUDIO = "Музыку из VK нельзя скачать. Пришлите запись файлом (документом)."
_HINT_OTHER = "Такое вложение не поддерживается. Пришлите фото, голос или файл."


def message_from_api(raw: dict[str, Any], bot: Bot) -> Message:
    """Сообщение из ответа ``messages.send`` или объекта ``message_new``."""
    if (
        "attachments" not in raw
        and "from_id" not in raw
        and ("conversation_message_id" in raw or "message_id" in raw)
    ):
        cmid = int(raw.get("conversation_message_id") or raw.get("message_id") or 0)
        text = raw.get("text")
        text = text if isinstance(text, str) else None
        # Правка и удаление в VK идут по conversation_message_id, не по message_id.
        return Message(
            message_id=cmid or raw.get("message_id") or "",
            conversation_message_id=cmid or None,
            chat=Chat(id=int(raw.get("peer_id") or 0)),
            text=text,
            caption=text,
            bot=bot,
        )
    peer_id = int(raw.get("peer_id") or 0)
    from_id = raw.get("from_id")
    user = User(id=int(from_id)) if isinstance(from_id, int) and from_id > 0 else None
    text = raw.get("text")
    text = text if isinstance(text, str) else None
    payload = _payload(raw.get("payload"))
    if payload.get("command") == "start" or (text or "").strip().casefold() == "начать":
        text = "/start"
    photos: list[File] = []
    voice: File | None = None
    audio: File | None = None
    video: File | None = None
    documents: list[File] = []
    unsupported: str | None = None
    for attachment in raw.get("attachments") or []:
        if not isinstance(attachment, dict):
            continue
        kind = attachment.get("type")
        if kind == "photo":
            photo = attachment.get("photo") or {}
            if isinstance(photo, dict):
                photos.append(
                    File(
                        file_id=_largest_photo_url(photo),
                        mime_type="image/jpeg",
                        file_name="photo.jpg",
                    )
                )
        elif kind == "doc":
            doc = attachment.get("doc") or {}
            if isinstance(doc, dict):
                title = str(doc.get("title") or "file.bin")
                documents.append(
                    File(
                        file_id=str(doc.get("url") or ""),
                        file_name=title,
                        file_size=doc.get("size")
                        if isinstance(doc.get("size"), int)
                        else None,
                        mime_type=_mime_from_name(title),
                        doc_ref=_doc_ref(doc),
                    )
                )
        elif kind == "audio_message":
            note = attachment.get("audio_message") or {}
            if isinstance(note, dict):
                voice = File(
                    file_id=str(note.get("link_ogg") or note.get("link_mp3") or ""),
                    mime_type="audio/ogg",
                    file_name="voice.ogg",
                    duration=note.get("duration")
                    if isinstance(note.get("duration"), int)
                    else None,
                )
        elif kind == "video":
            video = File(
                file_id="",
                mime_type="video/vk-player",
                file_name="video.mp4",
            )
            unsupported = _HINT_VIDEO
        elif kind == "audio":
            audio = File(file_id="", mime_type="audio/mpeg", file_name="audio.mp3")
            unsupported = _HINT_AUDIO
        elif kind in {"sticker", "geo", "wall", "graffiti", "link"}:
            unsupported = unsupported or _HINT_OTHER
    raw_cmid = raw.get("conversation_message_id")
    cmid_int = raw_cmid if isinstance(raw_cmid, int) else positive_int(raw_cmid)
    for item in documents:
        item.peer_id = peer_id
        item.cmid = cmid_int or 0
    document = documents[0] if documents else None
    has_media = bool(photos or voice or video or document or audio)
    group_id = str(cmid_int) if photos and len(photos) > 1 and cmid_int else None
    return Message(
        message_id=raw.get("id") or raw.get("message_id") or cmid_int,
        conversation_message_id=cmid_int or None,
        chat=Chat(id=peer_id, type="dialog"),
        from_user=user,
        text=text,
        caption=text if has_media else None,
        photo=photos or None,
        voice=voice,
        audio=audio,
        video=video,
        document=document,
        documents=documents,
        media_group_id=group_id,
        bot=bot,
        unsupported=unsupported,
        date=raw.get("date"),
    )


def callback_from_api(update: dict[str, Any], bot: Bot) -> CallbackQuery:
    obj = update.get("object") if isinstance(update.get("object"), dict) else update
    if not isinstance(obj, dict):
        obj = {}
    payload = _payload(obj.get("payload"))
    data = payload.get("d")
    if data is None:
        data = obj.get("payload") if isinstance(obj.get("payload"), str) else ""
    peer_id = int(obj.get("peer_id") or 0)
    user_id = int(obj.get("user_id") or 0)
    cmid = obj.get("conversation_message_id")
    cmid_int = int(cmid) if isinstance(cmid, int) else positive_int(cmid)
    message = Message(
        message_id=cmid_int or "",
        conversation_message_id=cmid_int or None,
        chat=Chat(id=peer_id),
        bot=bot,
    )
    return CallbackQuery(
        id=str(obj.get("event_id") or ""),
        data=str(data or ""),
        from_user=User(id=user_id),
        message=message,
        bot=bot,
    )


def _payload(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(loaded, dict):
            return loaded
    return {}


# Реэкспорт, чтобы правки стрима ловили классы, не импортируя их в каждом файле.
__all__ = [
    "Bot",
    "BotCommand",
    "BufferedInputFile",
    "CallbackQuery",
    "Chat",
    "File",
    "InlineKeyboardButton",
    "InlineKeyboardMarkup",
    "KeyboardButton",
    "Message",
    "MessageId",
    "ReplyKeyboardMarkup",
    "User",
    "VkObject",
    "callback_from_api",
    "is_message_id",
    "keyboard_attachment",
    "message_from_api",
]
