"""FSM state groups."""

from __future__ import annotations

from app.vk.fsm import State, StatesGroup


class NewAssistantSG(StatesGroup):
    """Шаги создания новой персоны."""

    name = State()
    prompt = State()
    models = State()


class EditAssistantSG(StatesGroup):
    """Правка имени или системного промпта существующей персоны."""

    name = State()
    prompt = State()


class NewTopicSG(StatesGroup):
    """Шаг ввода названия новой темы."""

    name = State()


class RenameTopicSG(StatesGroup):
    """Шаг ввода нового названия темы."""

    name = State()


class RememberSG(StatesGroup):
    """Ожидание текста, который нужно запомнить без экстрактора."""

    text = State()


class MemoryFileSG(StatesGroup):
    """Ожидание файла для памяти или номера файла для выделения фактов."""

    upload = State()
    facts_number = State()
