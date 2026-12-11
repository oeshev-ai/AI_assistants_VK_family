"""Вкладка файлов и кнопка «Сохранить в память».

Удаление и «Забудь всё» сносят и строку, и объект в S3.
Callback чужого пользователя файл не трогает.
"""

from __future__ import annotations

import uuid

import app.bot.screens as screens
from app.bot import runtime as R
from app.bot.constants import (
    _SCREEN_MEMORY,
    CallbackQuery,
    FSMContext,
    Message,
    logger,
)
from app.bot.handlers.memory import _OFF, _actor, _ready, _show
from app.bot.models import _cancel_keyboard
from app.bot.screens.memory import MEMORY_PAGE_SIZE
from app.bot.states import MemoryFileSG
from app.infra.settings import get_settings
from app.llm.assist_ai import AssistAIClient
from app.memory.file_storage import FileStore
from app.memory.save_flow import _SAVING, SAVING_PROGRESS, accept_save
from app.memory.storage import FactStore
from app.storage.s3_storage import S3Storage

_DB = "Не удалось изменить память. Попробуйте позже."
_ADD_PROMPT = "Пришлите PDF, DOCX, текст или изображение. Сохраню его в память."
_FILE_CANCEL = "mem:file:cancel"
_FACTS_CANCEL = "mem:facts:cancel"
_ASK_NUMBER = "Напишите номер файла из списка."
_BAD_FILE = (
    "Такой файл в память не сохраняю. Пришлите PDF, DOCX, текст или изображение."
)
_BAD_NUMBER = "Такого номера в списке нет."
_NOT_READY = "Файл ещё не готов."


async def _files_screen(
    message: Message,
    memory_files: FileStore,
    user_id: int,
    page: int,
) -> None:
    try:
        files = await memory_files.list_files(user_id)
    except Exception as exc:
        logger.warning("memory_files_screen_failed", error=type(exc).__name__)
        await message.answer(_DB)
        return
    limit = get_settings().memory_files_limit
    text, markup = screens._files_markup(files, page, limit=limit)
    await R._edit_inline(message, text, markup)


async def on_memory_files_tab(
    query: CallbackQuery,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    message = R._query_message(query)
    if message is None or not _ready(memory_store) or memory_files is None:
        await query.answer()
        return
    await query.answer()
    await _files_screen(message, memory_files, query.from_user.id, 0)


async def on_memory_stats_tab(
    query: CallbackQuery,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    message = R._query_message(query)
    if message is None or not _ready(memory_store) or memory_store is None:
        await query.answer()
        return
    if memory_files is None:
        await query.answer()
        return
    await query.answer()
    user_id = query.from_user.id
    try:
        active, superseded = await memory_store.summary(user_id)
        counts, size_bytes, chunks = await memory_files.summary(user_id)
    except Exception as exc:
        logger.warning("memory_stats_failed", error=type(exc).__name__)
        await message.answer(_DB)
        return
    from app.memory.cleanup import displayed_cleanup_at

    moment = await displayed_cleanup_at()
    cleaned = "ещё не было" if moment is None else moment.strftime("%d.%m.%Y %H:%M UTC")
    text, markup = screens._stats_markup(
        active=active,
        superseded=superseded,
        files_by_status=counts,
        size_bytes=size_bytes,
        chunks=chunks,
        cleaned=cleaned,
    )
    await R._edit_inline(message, text, markup)


async def on_memory_facts_tab(
    query: CallbackQuery,
    memory_store: FactStore | None = None,
) -> None:
    message = R._query_message(query)
    if message is None or not _ready(memory_store) or memory_store is None:
        await query.answer()
        return
    await query.answer()
    await _show(message, memory_store, query.from_user.id, 0)


async def on_memory_files_page(
    query: CallbackQuery,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    message = R._query_message(query)
    if message is None or not _ready(memory_store) or memory_files is None:
        await query.answer()
        return
    raw = (query.data or "").removeprefix("mem:fpage:")
    if not raw.isdigit():
        await query.answer("Неверная страница", show_alert=True)
        return
    await query.answer()
    await _files_screen(message, memory_files, query.from_user.id, int(raw))


def _file_target(data: str) -> tuple[int, str] | None:
    rest = data.removeprefix("mem:fdel:")
    page_raw, sep, file_id = rest.partition(":")
    if not sep or not page_raw.isdigit():
        return None
    try:
        uuid.UUID(file_id)
    except ValueError:
        return None
    return int(page_raw), file_id


async def on_memory_file_delete_ask(
    query: CallbackQuery,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    """Спрашивает подтверждение. Файл ещё не удаляет."""
    message = R._query_message(query)
    if message is None or not _ready(memory_store) or memory_files is None:
        await query.answer()
        return
    target = _file_target((query.data or "").replace("mem:askfdel:", "mem:fdel:", 1))
    if target is None:
        await query.answer("Файл не найден.", show_alert=True)
        return
    page, file_id = target
    await query.answer()
    text, markup = screens._delete_confirm_markup(
        "Удалить этот файл?",
        f"mem:fdel:{page}:{file_id}",
        f"mem:fpage:{page}",
    )
    await R._edit_inline(message, text, markup)


async def on_memory_file_delete(
    query: CallbackQuery,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
    s3_storage: S3Storage | None = None,
) -> None:
    message = R._query_message(query)
    if message is None or not _ready(memory_store) or memory_files is None:
        await query.answer()
        return
    target = _file_target(query.data or "")
    if target is None:
        await query.answer("Файл не найден.", show_alert=True)
        return
    page, file_id = target
    user_id = query.from_user.id
    try:
        removed = await memory_files.delete(user_id, file_id)
    except Exception as exc:
        logger.warning("memory_file_delete_failed", error=type(exc).__name__)
        await query.answer()
        await message.answer(_DB)
        return
    if removed is None:
        await query.answer("Файл не найден.", show_alert=True)
        return
    if s3_storage is not None:
        await s3_storage.delete_object(removed.s3_key)
    await query.answer()
    logger.info("memory_file_deleted", user_id=user_id)
    await _files_screen(message, memory_files, user_id, page)


async def on_memory_save(
    query: CallbackQuery,
    assistant: AssistAIClient | None = None,
    memory_files: FileStore | None = None,
    s3_storage: S3Storage | None = None,
) -> None:
    """Сохраняет файл того, кто нажал кнопку. Чужой токен отклоняется."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    if not get_settings().memory_enabled:
        await query.answer("Память выключена.", show_alert=True)
        return
    # Ответ на callback до загрузки: иначе кнопка молчит, пока файл едет в хранилище.
    await query.answer()
    token = (query.data or "").removeprefix("mem:save:")
    user_id = query.from_user.id if query.from_user else _actor(message)

    async def _progress() -> None:
        await message.answer(SAVING_PROGRESS)

    text = await accept_save(
        token,
        user_id,
        storage=s3_storage,
        store=memory_files,
        assistant=assistant,
        on_accepted=_progress,
    )
    if text == _SAVING:
        return
    await message.answer(text)


async def open_files(
    message: Message,
    state: FSMContext,
    memory_files: FileStore,
    *,
    user_id: int,
    page: int = 0,
) -> None:
    """Список файлов на экране памяти. Сбой базы остаётся текстом в чате."""
    try:
        files = await memory_files.list_files(user_id)
    except Exception as exc:
        logger.warning("memory_files_screen_failed", error=type(exc).__name__)
        await message.answer(_DB)
        return
    limit = get_settings().memory_files_limit
    text, markup = screens._files_markup(files, page, limit=limit)
    await R._upsert_screen(message, state, _SCREEN_MEMORY, text, markup)


async def on_memory_add_file(
    query: CallbackQuery,
    state: FSMContext,
    memory_store: FactStore | None = None,
) -> None:
    """Ждёт следующий документ и кладёт его в память."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    if not _ready(memory_store):
        await query.answer(_OFF, show_alert=True)
        return
    await R._drop_flow(state)
    await state.set_state(MemoryFileSG.upload)
    await state.update_data({_SCREEN_MEMORY: message.message_id})
    await query.answer()
    await R._edit_inline(message, _ADD_PROMPT, _cancel_keyboard(_FILE_CANCEL))


async def on_memory_file_cancel(
    query: CallbackQuery,
    state: FSMContext,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    """Отмена загрузки возвращает список файлов."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    await query.answer()
    await R._drop_flow(state)
    if not _ready(memory_store) or memory_files is None:
        await message.answer(_OFF)
        return
    await _files_screen(message, memory_files, query.from_user.id, 0)


async def on_memory_facts_ask(
    query: CallbackQuery,
    state: FSMContext,
    memory_store: FactStore | None = None,
) -> None:
    """Просит номер файла со страницы и выделяет факты только из него."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    if not _ready(memory_store) or not get_settings().memory_file_facts_enabled:
        await query.answer("Выделение фактов выключено.", show_alert=True)
        return
    raw = (query.data or "").removeprefix("mem:facts:ask:")
    page = int(raw) if raw.isdigit() else 0
    await R._drop_flow(state)
    await state.set_state(MemoryFileSG.facts_number)
    await state.update_data(
        {_SCREEN_MEMORY: message.message_id, "memory_files_page": page}
    )
    await query.answer()
    await R._edit_inline(message, _ASK_NUMBER, _cancel_keyboard(_FACTS_CANCEL))


async def on_memory_facts_cancel(
    query: CallbackQuery,
    state: FSMContext,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    """Отмена номера возвращает список файлов на той же странице."""
    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    data = await state.get_data()
    page_raw = data.get("memory_files_page", 0)
    page = page_raw if isinstance(page_raw, int) else 0
    await query.answer()
    await R._drop_flow(state)
    if not _ready(memory_store) or memory_files is None:
        await message.answer(_OFF)
        return
    await _files_screen(message, memory_files, query.from_user.id, page)


async def sg_memory_file_wait(message: Message) -> None:
    """Текст вместо файла на шаге «Добавить файл»."""
    await message.answer(_BAD_FILE)


async def sg_memory_facts_number(
    message: Message,
    state: FSMContext,
    assistant: AssistAIClient | None = None,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    """Номер из списка файлов запускает выделение фактов."""
    from app.memory.extract_jobs import current_fact_store
    from app.memory.file_facts import request_file_facts

    if memory_files is None or not _ready(memory_store):
        await R._reset_flow(state)
        await message.answer(_OFF)
        return
    raw = (message.text or "").strip()
    if not raw.isdigit():
        await message.answer(_ASK_NUMBER, reply_markup=_cancel_keyboard(_FACTS_CANCEL))
        return
    number = int(raw)
    data = await state.get_data()
    page_raw = data.get("memory_files_page", 0)
    page = page_raw if isinstance(page_raw, int) else 0
    user_id = _actor(message)
    try:
        files = await memory_files.list_files(user_id)
    except Exception as exc:
        logger.warning("memory_files_screen_failed", error=type(exc).__name__)
        await message.answer(_DB)
        return
    index = page * MEMORY_PAGE_SIZE + number - 1
    if number < 1 or number > MEMORY_PAGE_SIZE or index >= len(files):
        await message.answer(_BAD_NUMBER)
        return
    row = files[index]
    if str(getattr(row, "status", "")) != "ready":
        await message.answer(_NOT_READY)
        return
    facts = memory_store if memory_store is not None else current_fact_store()
    text = await request_file_facts(
        user_id,
        str(row.id),
        files=memory_files,
        facts=facts,
        assistant=assistant,
        chat_id=message.chat.id,
    )
    await R._reset_flow(state)
    await message.answer(text)


async def accept_memory_upload(
    message: Message,
    state: FSMContext,
    assistant: AssistAIClient | None,
    storage: object | None,
    memory_files: FileStore | None,
) -> None:
    """Документ или картинка на шаге «Добавить файл» сохраняется сразу."""
    from app.bot.constants import VisionError
    from app.bot.upload_flow import download_attachment
    from app.memory.parse import (
        is_docx_document,
        is_image_document,
        is_pdf_document,
        is_text_document,
    )

    document = message.document
    bot = message.bot
    if document is None or bot is None or memory_files is None:
        await message.answer(_BAD_FILE)
        return
    limit = get_settings().memory_file_max_mb * 1024 * 1024
    if document.file_size is not None and document.file_size > limit:
        await message.answer(f"Файл больше {get_settings().memory_file_max_mb} МБ.")
        await _leave_file_step(message, state, memory_files)
        return
    try:
        data = await download_attachment(bot, document.file_id, max_bytes=limit)
    except VisionError as exc:
        await message.answer(exc.message)
        await _leave_file_step(message, state, memory_files)
        return
    filename = document.file_name or "document"
    mime = document.mime_type or ""
    if is_docx_document(mime, filename):
        kind = "docx"
    elif is_pdf_document(mime, filename):
        kind = "pdf"
    elif is_text_document(mime, filename):
        kind = "text"
    elif is_image_document(mime, filename):
        kind = "vision"
    else:
        await message.answer(_BAD_FILE)
        return
    await _commit_memory_bytes(
        message,
        state,
        assistant,
        storage,
        memory_files,
        filename=filename,
        mime=mime,
        kind=kind,
        data=data,
    )


async def accept_memory_photos(
    message: Message,
    state: FSMContext,
    assistant: AssistAIClient | None,
    storage: object | None,
    memory_files: FileStore | None,
) -> None:
    """Фото на шаге «Добавить файл» идёт в то же сохранение, что кнопка памяти."""
    from app.bot.constants import VisionError
    from app.bot.handlers.photo import incoming_photos_from_message
    from app.bot.upload_flow import download_attachment

    photos = incoming_photos_from_message(message)
    bot = message.bot
    if not photos or bot is None or memory_files is None:
        await message.answer(_BAD_FILE)
        return
    limit = get_settings().memory_file_max_mb * 1024 * 1024
    finished = False
    failed = False
    for photo in photos:
        if photo.size > limit:
            await message.answer(f"Файл больше {get_settings().memory_file_max_mb} МБ.")
            failed = True
            continue
        try:
            data = await download_attachment(bot, photo.file_id, max_bytes=limit)
        except VisionError as exc:
            await message.answer(exc.message)
            failed = True
            continue
        if not data:
            await message.answer("Пустой файл.")
            failed = True
            continue
        await _commit_memory_bytes(
            message,
            state,
            assistant,
            storage,
            memory_files,
            filename=photo.filename,
            mime=photo.mime,
            kind="vision",
            data=data,
            reset=False,
        )
        finished = True
    if finished or failed:
        await _leave_file_step(message, state, memory_files)


async def _commit_memory_bytes(
    message: Message,
    state: FSMContext,
    assistant: AssistAIClient | None,
    storage: object | None,
    memory_files: FileStore,
    *,
    filename: str,
    mime: str,
    kind: str,
    data: bytes,
    reset: bool = True,
) -> bool:
    """Кладёт байты в память. True, если файл поставлен в очередь."""
    from app.memory.save_offer import put_offer

    user_id = _actor(message)
    offer = put_offer(
        user_id=user_id,
        chat_id=message.chat.id,
        filename=filename,
        mime=mime,
        kind=kind,
        size_bytes=len(data),
        data=data,
    )
    announced = False

    async def _progress() -> None:
        nonlocal announced
        if announced:
            return
        announced = True
        await message.answer(SAVING_PROGRESS)

    text = await accept_save(
        offer.token,
        user_id,
        storage=storage,  # type: ignore[arg-type]
        store=memory_files,
        assistant=assistant,
        on_accepted=_progress,
    )
    if text != _SAVING:
        await message.answer(text)
    if reset:
        await _leave_file_step(message, state, memory_files)
    return text == _SAVING


async def _leave_file_step(
    message: Message,
    state: FSMContext,
    memory_files: FileStore | None,
) -> None:
    """Шаг «Добавить файл» закончен: следующее фото снова идёт в обычный чат."""
    await R._drop_flow(state)
    if memory_files is None:
        return
    await open_files(message, state, memory_files, user_id=_actor(message))


async def on_memory_file_facts(
    query: CallbackQuery,
    assistant: AssistAIClient | None = None,
    memory_store: FactStore | None = None,
    memory_files: FileStore | None = None,
) -> None:
    """Выделение фактов из своего готового файла. Чужой id ничего не меняет."""
    from app.memory.extract_jobs import current_fact_store
    from app.memory.file_facts import request_file_facts

    message = R._query_message(query)
    if message is None:
        await query.answer()
        return
    file_id = (query.data or "").removeprefix("mem:facts:")
    if not file_id:
        await query.answer()
        return
    user_id = query.from_user.id if query.from_user else _actor(message)
    facts = memory_store if memory_store is not None else current_fact_store()
    text = await request_file_facts(
        user_id,
        file_id,
        files=memory_files,
        facts=facts,
        assistant=assistant,
        chat_id=message.chat.id,
    )
    await query.answer()
    await message.answer(text)


async def delete_user_files(
    memory_files: object | None,
    s3_storage: object | None,
    user_id: int,
) -> None:
    """Снос файлов пользователя и объектов. Ошибку базы отдаёт вызывающему."""
    delete_all = getattr(memory_files, "delete_all", None)
    if delete_all is None:
        return
    keys = await delete_all(user_id)
    delete_object = getattr(s3_storage, "delete_object", None)
    if delete_object is None:
        return
    for key in keys:
        await delete_object(key)
