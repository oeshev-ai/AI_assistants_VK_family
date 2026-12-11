"""Экраны памяти: меню, факты, файлы и сводка."""

from __future__ import annotations

from collections.abc import Sequence

from app.bot.models import _confirm_row
from app.bot.vk_text import MAX_TEXT_SAFE, split_max_text
from app.memory.storage import StoredFact
from app.vk.types import InlineKeyboardButton, InlineKeyboardMarkup

# Девять кнопок удаления — три ряда по три.
MEMORY_PAGE_SIZE = 4


def save_offer_markup(buttons: Sequence[tuple[str, str]]) -> InlineKeyboardMarkup:
    """Кнопки «Сохранить в память»: подпись и callback, по одной в ряд."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=text, callback_data=data)]
            for text, data in buttons
        ]
    )


_EMPTY = (
    "Память пуста.\n\n"
    "Нажмите «Запомни», чтобы добавить фразу о себе,\n"
    "или просто общайтесь — я запомню важное сам."
)
_FORGET_TEXT = (
    "Удалить все сохранённые факты?\n"
    "Вместе с ними удалятся и сохранённые файлы.\n"
    "Следующее подтверждение сотрёт их без восстановления."
)
_FILES_EMPTY = (
    "Сохранённых файлов нет.\n\n"
    "Кнопка «Добавить файл» принимает PDF, DOCX, текст и изображения."
)


def _page_bounds(count: int, page: int) -> tuple[int, int, int]:
    total = max(1, (count + MEMORY_PAGE_SIZE - 1) // MEMORY_PAGE_SIZE)
    current = min(max(page, 0), total - 1)
    start = current * MEMORY_PAGE_SIZE
    return current, total, start


def _fit_lines(lines: list[str]) -> str:
    """Целые строки, пока сообщение короче потолка MAX. Хвост страницы отбрасывается."""
    kept: list[str] = []
    for line in lines:
        candidate = "\n".join([*kept, line])
        pieces = split_max_text(candidate, MAX_TEXT_SAFE)
        if pieces != [candidate] and kept:
            break
        kept.append(line)
    return "\n".join(kept)


def _number_rows(
    buttons: list[InlineKeyboardButton],
) -> list[list[InlineKeyboardButton]]:
    """Кнопки корзины: не больше трёх в ряд."""
    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for button in buttons:
        row.append(button)
        if len(row) == 4:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return rows


def _pager_row(
    current: int, total: int, prefix: str
) -> list[InlineKeyboardButton] | None:
    if total <= 1:
        return None
    pager: list[InlineKeyboardButton] = []
    if current > 0:
        pager.append(
            InlineKeyboardButton(text="◀️", callback_data=f"{prefix}:{current - 1}")
        )
    if current < total - 1:
        pager.append(
            InlineKeyboardButton(text="▶️", callback_data=f"{prefix}:{current + 1}")
        )
    return pager or None


def _back_row() -> list[InlineKeyboardButton]:
    return [InlineKeyboardButton(text="Назад", callback_data="mem:home")]


def _memory_home_markup() -> tuple[str, InlineKeyboardMarkup]:
    rows = [
        [InlineKeyboardButton(text="Факты", callback_data="mem:tab:facts")],
        [InlineKeyboardButton(text="Файлы", callback_data="mem:tab:files")],
        [InlineKeyboardButton(text="Сводка", callback_data="mem:tab:stats")],
        [InlineKeyboardButton(text="Назад", callback_data="mem:settings")],
    ]
    return "Память", InlineKeyboardMarkup(inline_keyboard=rows)


def _memory_text(facts: list[StoredFact], page: int) -> str:
    if not facts:
        return _EMPTY
    current, total, start = _page_bounds(len(facts), page)
    shown = facts[start : start + MEMORY_PAGE_SIZE]
    lines = ["Факты"]
    if total > 1:
        lines.append(f"Страница {current + 1} из {total}")
    lines.append("")
    for offset, fact in enumerate(shown, start=1):
        source = " 📄 из файла" if fact.source_kind == "file" else ""
        lines.append(f"{offset}. {fact.fact}{source}")
    return _fit_lines(lines)


def _memory_keyboard(facts: list[StoredFact], page: int) -> InlineKeyboardMarkup:
    current, total, start = _page_bounds(len(facts), page)
    shown = facts[start : start + MEMORY_PAGE_SIZE]
    buttons = [
        InlineKeyboardButton(
            text=f"🗑 {offset}",
            callback_data=f"mem:askdel:{current}:{fact.id}",
        )
        for offset, fact in enumerate(shown, start=1)
    ]
    rows = _number_rows(buttons)
    pager = _pager_row(current, total, "mem:page")
    if pager is not None:
        rows.append(pager)
    rows.append([InlineKeyboardButton(text="Забудь всё", callback_data="mem:forget")])
    rows.append([InlineKeyboardButton(text="Запомни", callback_data="mem:remember")])
    rows.append(_back_row())
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _memory_markup(
    facts: list[StoredFact], page: int
) -> tuple[str, InlineKeyboardMarkup]:
    return _memory_text(facts, page), _memory_keyboard(facts, page)


def _delete_confirm_markup(
    text: str, yes_data: str, cancel_data: str
) -> tuple[str, InlineKeyboardMarkup]:
    return text, _confirm_row("✅ Да, удалить", yes_data, cancel_data)


def _memory_forget_markup() -> tuple[str, InlineKeyboardMarkup]:
    return _FORGET_TEXT, _confirm_row(
        "✅ Да, удалить всё", "mem:forget:yes", "mem:list"
    )


def _file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} Б"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} КБ"
    return f"{size_bytes / 1024 / 1024:.1f} МБ"


def _file_status(status: str, error_code: str | None) -> str:
    from app.memory.file_errors import failure_text

    if status in {"queued", "processing"}:
        return "обрабатывается"
    if status == "failed":
        return failure_text(error_code)
    return "готово"


def _files_text(files: Sequence[object], page: int, *, limit: int) -> str:
    count = len(files)
    if count == 0:
        return f"Файлов: 0/{limit}\n\n{_FILES_EMPTY}"
    current, total, start = _page_bounds(count, page)
    shown = files[start : start + MEMORY_PAGE_SIZE]
    lines = ["Файлы"]
    if total > 1:
        lines.append(f"Страница {current + 1} из {total}")
    lines.extend([f"Файлов: {count}/{limit}", ""])
    for offset, row in enumerate(shown, start=1):
        created = getattr(row, "created_at", None)
        when = created.strftime("%d.%m.%Y") if created is not None else ""
        name = getattr(row, "filename", "")
        size = _file_size(int(getattr(row, "size_bytes", 0)))
        state = _file_status(
            str(getattr(row, "status", "")),
            getattr(row, "error_code", None),
        )
        lines.append(f"{offset}. {name} — {size} — {when} — {state}")
    return _fit_lines(lines)


def _files_keyboard(files: Sequence[object], page: int) -> InlineKeyboardMarkup:
    current, total, start = _page_bounds(len(files), page)
    shown = files[start : start + MEMORY_PAGE_SIZE]
    buttons = [
        InlineKeyboardButton(
            text=f"🗑 {offset}",
            callback_data=f"mem:askfdel:{current}:{getattr(row, 'id', '')}",
        )
        for offset, row in enumerate(shown, start=1)
    ]
    rows = _number_rows(buttons)
    pager = _pager_row(current, total, "mem:fpage")
    if pager is not None:
        rows.append(pager)
    rows.append(
        [InlineKeyboardButton(text="Добавить файл", callback_data="mem:file:add")]
    )
    if _facts_action_enabled():
        rows.append(
            [
                InlineKeyboardButton(
                    text="Выделить факты",
                    callback_data=f"mem:facts:ask:{current}",
                )
            ]
        )
    rows.append(_back_row())
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _facts_action_enabled() -> bool:
    """Одна кнопка «Выделить факты», когда выделение файлов включено."""
    from app.infra.settings import get_settings

    settings = get_settings()
    return settings.memory_enabled and settings.memory_file_facts_enabled


def _files_markup(
    files: Sequence[object], page: int, *, limit: int
) -> tuple[str, InlineKeyboardMarkup]:
    return _files_text(files, page, limit=limit), _files_keyboard(files, page)


_STATUS_LABELS = (
    ("ready", "готово"),
    ("queued", "в очереди"),
    ("processing", "обрабатывается"),
    ("failed", "ошибка"),
)


def cleanup_policy() -> str:
    from app.infra.settings import get_settings

    settings = get_settings()
    if not settings.memory_decay_enabled:
        return "Автоочистка выключена. Явные факты и готовые файлы не удаляются."
    return (
        "Автоочистка: факты из диалога без использования "
        f"{settings.memory_fact_decay_days} дн., замещённые "
        f"{settings.memory_superseded_keep_days} дн., файлы с ошибкой "
        f"{settings.memory_failed_keep_days} дн. "
        "Явные факты и готовые файлы не удаляются."
    )


def _stats_text(
    *,
    active: int,
    superseded: int,
    files_by_status: dict[str, int],
    size_bytes: int,
    chunks: int,
    cleaned: str,
) -> str:
    file_bits = [
        f"{label} {files_by_status.get(status, 0)}" for status, label in _STATUS_LABELS
    ]
    lines = [
        "Сводка",
        f"Факты: активные {active}, замещённые {superseded}",
        "Файлы: " + ", ".join(file_bits),
        f"Объём: {_file_size(size_bytes)}",
        f"Фрагменты: {chunks}",
        cleanup_policy(),
        f"Последняя очистка: {cleaned}",
    ]
    return "\n".join(lines)


def _stats_markup(
    *,
    active: int,
    superseded: int,
    files_by_status: dict[str, int],
    size_bytes: int,
    chunks: int,
    cleaned: str,
) -> tuple[str, InlineKeyboardMarkup]:
    text = _stats_text(
        active=active,
        superseded=superseded,
        files_by_status=files_by_status,
        size_bytes=size_bytes,
        chunks=chunks,
        cleaned=cleaned,
    )
    rows = [_back_row()]
    return text, InlineKeyboardMarkup(inline_keyboard=rows)
