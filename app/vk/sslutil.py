"""TLS для httpx: системное хранилище и набор certifi.

Корень Минцифры нужен был только platform-api2.max.ru. api.vk.com
подписан публичным CA, отдельный PEM не подмешиваем.
"""

from __future__ import annotations

import ssl

import certifi


def api_ssl_context() -> ssl.SSLContext:
    """Контекст проверки сертификата для клиента VK."""
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context
