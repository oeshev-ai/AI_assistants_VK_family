"""Бот MAX."""

# ``python -m app.bot`` loads this package before ``__main__.py``.
# Fail fast here so 3.10 never hits ``datetime.UTC`` inside ``main``.
from app.python_version import ensure_supported_python

ensure_supported_python()

from app.bot.main import main

__all__ = ["main"]
