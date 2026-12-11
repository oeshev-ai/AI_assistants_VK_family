"""Compatibility shim — prefer ``python -m app.bot``.

Implementation lives in ``app.bot.main``.
"""

from __future__ import annotations

import asyncio
import sys

from app.python_version import ensure_supported_python

if __name__ == "__main__":
    ensure_supported_python()
    from app.bot.main import main

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
