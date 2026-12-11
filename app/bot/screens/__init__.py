"""Screen builders package."""

from __future__ import annotations

from app.bot.screens.assistants import (
    _assistants_keyboard,
    _assistants_markup,
    _assistants_text,
)
from app.bot.screens.draft import (
    _draft_models_keyboard,
    _draft_models_text,
    _icons_keyboard,
)
from app.bot.screens.memory import (
    _delete_confirm_markup,
    _files_markup,
    _memory_forget_markup,
    _memory_home_markup,
    _memory_keyboard,
    _memory_markup,
    _memory_text,
    _stats_markup,
)
from app.bot.screens.presets import (
    _preset_preview_parts,
    _presets_keyboard,
    _presets_text,
)
from app.bot.screens.settings import (
    _model_picker_parts,
    _settings_hub_view,
    _settings_persona_view,
    _video_picker_parts,
    image_models_markup,
    voice_names_markup,
)
from app.bot.screens.topics import _topics_keyboard, _topics_markup, _topics_text

__all__ = [
    "_assistants_keyboard",
    "_assistants_markup",
    "_assistants_text",
    "_delete_confirm_markup",
    "_draft_models_keyboard",
    "_draft_models_text",
    "_files_markup",
    "_icons_keyboard",
    "_memory_forget_markup",
    "_memory_home_markup",
    "_memory_keyboard",
    "_memory_markup",
    "_memory_text",
    "_model_picker_parts",
    "_preset_preview_parts",
    "_presets_keyboard",
    "_presets_text",
    "_settings_hub_view",
    "_settings_persona_view",
    "_stats_markup",
    "_topics_keyboard",
    "_topics_markup",
    "_topics_text",
    "_video_picker_parts",
    "image_models_markup",
    "voice_names_markup",
]
