"""Пауза на 429, общая для картинок и эмбеддингов памяти.

Числа живут здесь, а не в приватных именах транспорта: память не должна
тянуть ``_sleep`` и константы из ``app.llm.transport``.
"""

from __future__ import annotations

import asyncio

# Не больше двух повторов. Без Retry-After пауза 1 с, затем 2 с.
RATE_LIMIT_RETRIES = 2
MAX_RETRY_AFTER_SECONDS = 60.0


async def sleep(seconds: float) -> None:
    """Пауза перед повтором. Тесты подменяют эту функцию, не ``asyncio.sleep``."""
    await asyncio.sleep(seconds)
