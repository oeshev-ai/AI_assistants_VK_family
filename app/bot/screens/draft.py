"""Screen builders."""

from __future__ import annotations

from app.bot import models as M
from app.bot.constants import (
    AVAILABLE_IMAGE_MODELS,
    AVAILABLE_TEXT_MODELS,
    PERSONA_ICONS,
    Any,
    AssistAIClient,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    normalize_icon,
)


def _draft_models_text(data: dict[str, Any], assistant: AssistAIClient) -> str:
    """Текущий выбор моделей на шаге создания персоны."""
    text_model = M._optional_model(data.get("flow_text_model"))
    image_model = M._optional_model(data.get("flow_image_model"))
    icon = normalize_icon(
        data.get("flow_icon") if isinstance(data.get("flow_icon"), str) else None
    )
    text_current = text_model or assistant.config.default_text_model
    image_current = image_model or assistant.config.default_image_model
    text_line = (
        f"{assistant.config.default_text_model} (по умолчанию)"
        if text_model is None
        else text_model
    )
    image_line = (
        f"{assistant.config.default_image_model} (по умолчанию)"
        if image_model is None
        else image_model
    )
    return M._fit_screen(
        "Выберите модели (необязательно) или нажмите «🟢Готово».\n"
        f"Иконка: {icon}\n"
        f"Текст: {text_line}\n"
        f"{M._hints_block(AVAILABLE_TEXT_MODELS, text_current)}\n"
        f"Картинки: {image_line}\n"
        f"{M._hints_block(AVAILABLE_IMAGE_MODELS, image_current)}"
    )


def _draft_models_keyboard(data: dict[str, Any]) -> InlineKeyboardMarkup:
    """Кнопки временного выбора моделей и подтверждение создания."""
    text_model = M._optional_model(data.get("flow_text_model"))
    image_model = M._optional_model(data.get("flow_image_model"))
    icon = normalize_icon(
        data.get("flow_icon") if isinstance(data.get("flow_icon"), str) else None
    )
    page = int(data.get("flow_model_page") or 0)
    rows: list[list[InlineKeyboardButton]] = []
    if page <= 0:
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"Иконка: {icon}",
                    callback_data="asst:new_icon_menu",
                )
            ]
        )
        row: list[InlineKeyboardButton] = []
        for index, model in enumerate(AVAILABLE_TEXT_MODELS[:6]):
            mark = "✅ " if text_model == model else ""
            row.append(
                InlineKeyboardButton(
                    text=M._clip_label(mark, model),
                    callback_data=f"asst:new_text:{index}",
                )
            )
            if len(row) == 2:
                rows.append(row)
                row = []
        if row:
            rows.append(row)
        rows.append(
            [
                InlineKeyboardButton(text="Ещё", callback_data="asst:new_models:1"),
                InlineKeyboardButton(
                    text="🟢Готово",
                    callback_data="asst:new_commit",
                    style="success",
                ),
            ]
        )
    else:
        row = []
        for index, model in enumerate(AVAILABLE_TEXT_MODELS[6:], start=6):
            mark = "✅ " if text_model == model else ""
            row.append(
                InlineKeyboardButton(
                    text=M._clip_label(mark, model),
                    callback_data=f"asst:new_text:{index}",
                )
            )
            if len(row) == 2:
                rows.append(row)
                row = []
        if row:
            rows.append(row)
        for index, model in enumerate(AVAILABLE_IMAGE_MODELS):
            mark = "✅ " if image_model == model else ""
            row.append(
                InlineKeyboardButton(
                    text=M._clip_label(mark, model, suffix=" 🖼"),
                    callback_data=f"asst:new_image:{index}",
                )
            )
            if len(row) == 2:
                rows.append(row)
                row = []
        if row:
            rows.append(row)
        rows.append(
            [
                InlineKeyboardButton(text="◀", callback_data="asst:new_models:0"),
                InlineKeyboardButton(
                    text="🟢Готово",
                    callback_data="asst:new_commit",
                    style="success",
                ),
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _icons_keyboard(
    prefix: str,
    current: str,
    *,
    done: str = "picker:done",
    page: int = 0,
) -> InlineKeyboardMarkup:
    """Иконки по 4 на страницу: вместе с навигацией это не больше 10 кнопок."""
    current_icon = normalize_icon(current)
    page_size = 4
    total_pages = max(1, (len(PERSONA_ICONS) + page_size - 1) // page_size)
    current_page = max(0, min(page, total_pages - 1))
    start = current_page * page_size
    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for index, icon in enumerate(PERSONA_ICONS[start : start + page_size], start=start):
        mark = "✅ " if icon == current_icon else ""
        row.append(
            InlineKeyboardButton(
                text=f"{mark}{icon}",
                callback_data=f"{prefix}:{index}",
            )
        )
    if row:
        rows.append(row)
    nav: list[InlineKeyboardButton] = []
    if current_page > 0:
        nav.append(
            InlineKeyboardButton(
                text="◀",
                callback_data=f"iconpage|{current_page - 1}|{prefix}|{done}",
            )
        )
    if current_page + 1 < total_pages:
        nav.append(
            InlineKeyboardButton(
                text="▶",
                callback_data=f"iconpage|{current_page + 1}|{prefix}|{done}",
            )
        )
    if nav:
        rows.append(nav)
    rows.append(
        [InlineKeyboardButton(text="🟢Готово", callback_data=done, style="success")]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)
