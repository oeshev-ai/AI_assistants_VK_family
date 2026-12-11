"""Guard against running on Python older than the project supports.

Must stay free of app imports that need 3.11+ (e.g. ``datetime.UTC``).
Call before importing ``app.bot.main`` or other 3.11-only modules.
"""

from __future__ import annotations

import sys

MIN_PYTHON = (3, 11)


def ensure_supported_python() -> None:
    if sys.version_info < MIN_PYTHON:
        required = ".".join(str(part) for part in MIN_PYTHON)
        running = ".".join(str(part) for part in sys.version_info[:3])
        raise SystemExit(
            f"Unsupported Python {running}. This project requires Python {required}+."
        )
