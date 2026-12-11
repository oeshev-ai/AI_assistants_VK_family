"""Ошибки VK API. ``SendMessage`` оставлен для тестов доставки."""

from __future__ import annotations

from typing import Any


class SendMessage:
    """Заглушка метода для тестов, которые кладут метод в исключение."""

    def __init__(self, chat_id: int = 0, text: str = "", **_kwargs: object) -> None:
        self.chat_id = chat_id
        self.text = text


class VkError(Exception):
    """Ответ API или обрыв сети.

    ``retry_after`` оставлен для старых проверок паузы. У flood VK его нет:
    расчётная пауза лежит в ``retry_hint``.
    """

    def __init__(
        self,
        message: str = "",
        *,
        method: object | None = None,
        retry_after: int | float | None = None,
        code: str = "",
        error_code: int | None = None,
        retry_hint: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.method = method
        self.retry_after = 0 if retry_after is None else int(retry_after)
        self.code = code
        self.error_code = error_code
        self.retry_hint = retry_hint


class VkApiError(VkError):
    """Совместимое имя базовой ошибки после переименования."""


class VkBadRequest(VkError):
    """Отказ запроса: 100, 911, 914, 946 и прочие коды без своего класса."""


class VkNetworkError(VkError):
    """Таймаут, обрыв или 5xx."""


class VkRetryAfter(VkError):
    """Пауза перед повтором. У VK это расчётный ``retry_hint``, не заголовок."""


class VkAuthError(VkError):
    """Код 5: ключ сообщества недействителен."""


class VkFloodError(VkRetryAfter):
    """Коды 6 и 9. ``retry_hint`` — пауза, которую выбрал клиент."""


class VkPermissionError(VkError):
    """900, 901, 902, 979. Повтор не поможет: пользователю нельзя написать."""


class VkEditTooOld(VkBadRequest):
    """909: сообщение старше суток, править нельзя."""


class VkCantEditKind(VkBadRequest):
    """920: этот тип сообщения VK не редактирует."""


class VkKeyboardError(VkBadRequest):
    """Клавиатура не влезает в лимиты inline VK."""


# Единственная таблица код → класс.
ERROR_CODE_CLASS: dict[int, type[VkError]] = {
    5: VkAuthError,
    6: VkFloodError,
    9: VkFloodError,
    100: VkBadRequest,
    900: VkPermissionError,
    901: VkPermissionError,
    902: VkPermissionError,
    909: VkEditTooOld,
    911: VkBadRequest,
    914: VkBadRequest,
    920: VkCantEditKind,
    946: VkBadRequest,
    979: VkPermissionError,
}


def error_from_payload(
    payload: dict[str, Any], *, method: object | None = None
) -> VkError:
    """Собирает исключение по ``error_code``. Неизвестный код — ``VkBadRequest``."""
    raw_code = payload.get("error_code", 0)
    try:
        code = int(raw_code)
    except (TypeError, ValueError):
        code = 0
    message = str(payload.get("error_msg") or payload.get("message") or "")
    cls = ERROR_CODE_CLASS.get(code, VkBadRequest)
    return cls(
        message,
        method=method,
        code=str(code),
        error_code=code,
    )
