"""Публичный CDN: SSRF-контур, pin IP, скачивание готовых файлов."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
import structlog

from app.llm.errors import AssistAIError
from app.llm.media_types import (
    _VIDEO_RETRY_PAUSE,
    CDN_IMAGE_MAX_BYTES,
    CDN_VIDEO_MAX_BYTES,
    video_user_error,
)
from app.llm.transport import _ssl_context

logger = structlog.get_logger("AssistAI.media")


def public_https_image_url(url: str) -> bool:
    """True для https-ссылки, которую можно отдать видеосервису как референс."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    return not _host_is_non_public(parsed.hostname)


def _ip_is_non_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _host_is_non_public(hostname: str) -> bool:
    """True for loopback/private/link-local IPs and obvious local names."""
    lowered = hostname.strip().casefold().rstrip(".")
    if not lowered:
        return True
    if lowered in {"localhost", "metadata.google.internal"} or lowered.endswith(
        ".local"
    ):
        return True
    try:
        ip = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    return _ip_is_non_public(ip)


def _public_resolved_ips(hostname: str) -> tuple[str, ...]:
    """Public A/AAAA records only; empty if resolve fails or any IP is private.

    Rejecting mixed public+private answers closes a common DNS-rebinding pattern.
    """
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        return ()
    ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        raw_ip = info[4][0]
        try:
            ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _ip_is_non_public(ip):
            return ()
        text = str(ip)
        if text not in seen:
            seen.add(text)
            ips.append(text)
    return tuple(ips)


def _trusted_video_fallback(
    candidate: str | None, fallback: str
) -> tuple[str, bool, tuple[str, ...]]:
    """Return a trusted provider fallback; never re-auth a rejected candidate.

    Callers must pass a provider-hosted HTTPS URL as ``fallback``. If ``fallback``
    is empty or identical to the rejected ``candidate``, returns an empty URL so
    the caller fails closed instead of SSRF / key-leak via ``with_auth=True``.
    """
    fb = (fallback or "").strip()
    cand = candidate.strip() if isinstance(candidate, str) else ""
    if not fb or fb == cand:
        return "", False, ()
    return fb, True, ()


def resolve_video_resource_url(
    candidate: str | None,
    *,
    provider_base_url: str,
    fallback: str,
) -> tuple[str, bool, tuple[str, ...]]:
    """Choose a video poll/content URL, auth flag, and pinned public IPs.

    - Same host as ``provider_base_url`` **and HTTPS** → fetch with auth (no pin).
    - Other **public HTTPS** hosts (CDN) → fetch without auth, pinned to resolved
      public IPs so a later DNS rebind cannot steer the TCP connect private.
    - HTTP (including same-host), private/loopback/metadata, or unsafe DNS →
      trusted ``fallback`` (never the rejected candidate itself).
    """
    if not isinstance(candidate, str) or not candidate.strip():
        return _trusted_video_fallback(candidate, fallback)
    raw = candidate.strip()
    try:
        parsed = urlparse(raw)
        provider = urlparse(provider_base_url)
    except ValueError:
        return _trusted_video_fallback(raw, fallback)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return _trusted_video_fallback(raw, fallback)
    host = parsed.hostname.casefold()
    provider_host = (provider.hostname or "").casefold()
    if host == provider_host:
        # Bearer must not travel over plaintext, even to the provider host.
        if parsed.scheme != "https":
            return _trusted_video_fallback(raw, fallback)
        return raw, True, ()
    if _host_is_non_public(host):
        return _trusted_video_fallback(raw, fallback)
    pinned = _public_resolved_ips(host)
    if not pinned:
        return _trusted_video_fallback(raw, fallback)
    if parsed.scheme != "https":
        return _trusted_video_fallback(raw, fallback)
    return raw, False, pinned


_POLZA_CDN_HOSTS = frozenset({"s3.polza.ai", "s3-alt.polza.ai"})
_POLZA_CDN_MIRRORS: dict[str, tuple[str, ...]] = {
    "s3.polza.ai": ("s3-alt.polza.ai",),
    "s3-alt.polza.ai": ("s3.polza.ai",),
}


_PAID_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def paid_job_id(value: str) -> bool:
    """Id задачи Polza или ProxyAPI, который можно снова запросить."""
    return isinstance(value, str) and _PAID_JOB_ID.fullmatch(value) is not None


def polza_cdn_url(url: str) -> bool:
    """Публичный https на CDN Polza. Файл там живёт 7 дней."""
    if not isinstance(url, str) or not public_https_image_url(url):
        return False
    host = (urlparse(url.strip()).hostname or "").casefold()
    return host in _POLZA_CDN_HOSTS


def cdn_download_candidates(url: str) -> list[str]:
    """Сначала зеркало CDN, затем исходный URL. Чужой хост — только он сам."""
    raw = url.strip()
    parsed = urlparse(raw)
    host = (parsed.hostname or "").casefold()
    ordered = [
        urlunparse(parsed._replace(netloc=mirror))
        for mirror in _POLZA_CDN_MIRRORS.get(host, ())
    ]
    if raw not in ordered:
        ordered.append(raw)
    return ordered


async def download_public_video(
    url: str, *, timeout: httpx.Timeout, attempts: int = 2
) -> bytes:
    """Скачивает уже готовый ролик с публичного CDN.

    ``s3.polza.ai`` с этой сети часто не открывается, зеркало отдаёт тот же
    объект. Если оба хоста молчат, ошибка несёт ``pending_url`` — бот повторит
    скачивание без новой генерации.
    """
    return await _download_public_cdn(
        url,
        timeout=timeout,
        attempts=attempts,
        kind="video",
        fail_message=video_user_error("download"),
        keep_pending_on_transient=True,
    )


async def download_public_image(
    url: str, *, timeout: httpx.Timeout, attempts: int = 2
) -> bytes:
    """Скачивает готовую картинку с публичного CDN без follow-redirects.

    Тот же SSRF-контур, что у видео: только https на публичные IP, без редиректов.
    """
    return await _download_public_cdn(
        url,
        timeout=timeout,
        attempts=attempts,
        kind="image",
        fail_message="Не удалось скачать изображение с CDN провайдера.",
        keep_pending_on_transient=False,
    )


async def _download_public_cdn(
    url: str,
    *,
    timeout: httpx.Timeout,
    attempts: int,
    kind: str,
    fail_message: str,
    keep_pending_on_transient: bool,
) -> bytes:
    """Общий GET публичного CDN: resolve → pin → без редиректов."""
    candidates = cdn_download_candidates(url) if isinstance(url, str) else []
    last_code = "NETWORK_ERROR"
    permanent = False
    attempted = False
    for candidate in candidates:
        resolved, with_auth, pins = resolve_video_resource_url(
            candidate,
            provider_base_url="https://polza.ai",
            fallback="",
        )
        if not resolved or with_auth:
            logger.warning(
                "cdn_url_rejected",
                kind=kind,
                host=urlparse(candidate).hostname if isinstance(candidate, str) else "",
            )
            continue
        attempted = True
        try:
            data = await _fetch_public_cdn(
                resolved,
                pins,
                timeout,
                attempts=attempts,
                kind=kind,
                fail_message=fail_message,
                max_bytes=_cdn_max_bytes(kind),
            )
        except AssistAIError as exc:
            last_code = exc.error_code or last_code
            if exc.error_code == "NOT_FOUND" and candidate == url.strip():
                permanent = True
            logger.warning(
                "cdn_download_failed",
                kind=kind,
                host=urlparse(candidate).hostname,
                error_code=exc.error_code,
            )
            continue
        if data:
            if candidate != url.strip():
                logger.info(
                    "cdn_fallback_used",
                    kind=kind,
                    host=urlparse(candidate).hostname,
                )
            return data
    keep = (
        keep_pending_on_transient
        and isinstance(url, str)
        and polza_cdn_url(url)
        and not permanent
    )
    if not attempted and not keep:
        last_code = "GUARD_UNSAFE_URL"
    raise AssistAIError(
        fail_message,
        error_code=last_code,
        job_committed=True,
        pending_url=url.strip() if keep and isinstance(url, str) else None,
    )


def _cdn_max_bytes(kind: str) -> int:
    """Потолок тела CDN: картинки отдельно от роликов."""
    if kind == "image":
        return CDN_IMAGE_MAX_BYTES
    return CDN_VIDEO_MAX_BYTES


async def _read_capped_body(
    response: httpx.Response, max_bytes: int, message: str
) -> bytes:
    """Читает тело потоком и обрывает его, если оно больше ``max_bytes``."""
    declared = response.headers.get("content-length")
    if declared:
        try:
            if int(declared) > max_bytes:
                logger.warning(
                    "cdn_payload_too_large",
                    declared=declared,
                    max_bytes=max_bytes,
                )
                raise AssistAIError(
                    message,
                    error_code="PAYLOAD_TOO_LARGE",
                    job_committed=True,
                )
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > max_bytes:
            logger.warning("cdn_payload_too_large", total=total, max_bytes=max_bytes)
            raise AssistAIError(
                message,
                error_code="PAYLOAD_TOO_LARGE",
                job_committed=True,
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _fetch_public_cdn(
    url: str,
    pinned_ips: tuple[str, ...],
    timeout: httpx.Timeout,
    *,
    attempts: int = 2,
    kind: str = "video",
    fail_message: str | None = None,
    max_bytes: int | None = None,
) -> bytes:
    """GET без ключа провайдера. Приватный адрес сюда не доходит."""
    message = fail_message or video_user_error("download")
    limit = max_bytes if max_bytes is not None else _cdn_max_bytes(kind)
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").strip()
    request_url = url
    headers = {"User-Agent": "AssistAIClient/1.0"}
    extensions: dict[str, Any] = {}
    if pinned_ips and hostname:
        request_url = _url_with_pinned_ip(url, pinned_ips[0])
        headers["Host"] = hostname
        extensions["sni_hostname"] = hostname
    last: httpx.HTTPError | None = None
    tries = max(1, attempts)
    for attempt in range(1, tries + 1):
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                verify=_ssl_context(),
                headers=headers,
            ) as anon:
                async with anon.stream(
                    "GET", request_url, extensions=extensions or None
                ) as response:
                    response.raise_for_status()
                    data = await _read_capped_body(response, limit, message)
        except AssistAIError:
            raise
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in {403, 404, 410}:
                raise AssistAIError(
                    message,
                    error_code="NOT_FOUND",
                    job_committed=True,
                ) from exc
            last = exc
        except httpx.HTTPError as exc:
            last = exc
        else:
            if data:
                return data
        if attempt < tries:
            logger.warning("cdn_download_retry", kind=kind, attempt=attempt)
            await asyncio.sleep(_VIDEO_RETRY_PAUSE)
    raise AssistAIError(
        message,
        error_code="NETWORK_ERROR",
        job_committed=True,
    ) from last


def _url_with_pinned_ip(url: str, ip: str) -> str:
    """Rewrite ``url`` netloc to ``ip`` (keep path/query); Host/SNI stay original."""
    parsed = urlparse(url)
    host_for_url = f"[{ip}]" if ":" in ip else ip
    if parsed.port:
        netloc = f"{host_for_url}:{parsed.port}"
    else:
        netloc = host_for_url
    return urlunparse(
        (
            parsed.scheme,
            netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )
