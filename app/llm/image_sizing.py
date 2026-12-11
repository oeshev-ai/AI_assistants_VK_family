"""Семейства image-моделей и поля размера/фона в payload."""

from __future__ import annotations

import re
from typing import Any, Literal

from app.llm.errors import AssistAIError
from app.llm.image_scope import IMAGE_BACKGROUNDS

# FLUX принимает ярус разрешения, а не пиксели вроде 1024x1024.
_FLUX_SIZE_TIERS: tuple[tuple[int, str], ...] = (
    (768, "768"),
    (1024, "1K"),
    (1536, "1.5K"),
    (2048, "2K"),
    (4096, "4K"),
)
_FLUX_TIER_NAMES: dict[str, str] = {name.upper(): name for _, name in _FLUX_SIZE_TIERS}
_FLUX_ASPECTS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (5, 4),
    (4, 5),
    (4, 3),
    (3, 4),
    (3, 2),
    (2, 3),
    (16, 9),
    (9, 16),
    (21, 9),
    (9, 21),
)
_PIXEL_SIZE = re.compile(r"(\d+)\s*[xX×]\s*(\d+)")
_ASPECT_RATIO = re.compile(r"^(\d+)\s*:\s*(\d+)$")
ImageModelFamily = Literal["openai", "flux", "qwen", "seedream", "recraft", "banana"]


def image_model_family(model: str) -> ImageModelFamily:
    """Семейство image-модели: от него зависит формат размера в запросе."""
    lowered = model.casefold()
    if "flux" in lowered or "black-forest" in lowered:
        return "flux"
    if "qwen-image" in lowered:
        return "qwen"
    if "seedream" in lowered or "bytedance-seed" in lowered:
        return "seedream"
    if "recraft" in lowered:
        return "recraft"
    if "nano-banana" in lowered or "gemini-nano-banana" in lowered:
        return "banana"
    return "openai"


def openai_background(model: str, requested: str | None, *, edit: bool) -> str | None:
    """Фон GPT Image. Правка всегда ``auto``. Остальные семейства поле не шлют."""
    if image_model_family(model) != "openai":
        return None
    if edit:
        return "auto"
    cleaned = (requested or "auto").strip().casefold()
    if cleaned not in IMAGE_BACKGROUNDS:
        return "auto"
    return cleaned


def _snap_aspect_ratio(width: int, height: int) -> str:
    """Ближайшее соотношение сторон из набора, который понимает FLUX."""
    if width <= 0 or height <= 0:
        return "1:1"
    target = width / height
    numer, denom = min(
        _FLUX_ASPECTS,
        key=lambda item: abs((item[0] / item[1]) - target),
    )
    return f"{numer}:{denom}"


def _normalize_aspect_ratio(value: str) -> str | None:
    """``16:9`` / ``16 : 9`` → ``16:9``. Иначе ``None``."""
    match = _ASPECT_RATIO.fullmatch(value.strip())
    if match is None:
        return None
    return f"{int(match.group(1))}:{int(match.group(2))}"


def _flux_size_fields(cleaned: str) -> dict[str, Any]:
    """Ярус FLUX и при необходимости ``aspect_ratio`` из пикселей."""
    known = _FLUX_TIER_NAMES.get(cleaned.upper())
    if known is not None:
        return {"size": known}
    match = _PIXEL_SIZE.fullmatch(cleaned)
    if match is None:
        return {"size": cleaned}
    width = int(match.group(1))
    height = int(match.group(2))
    long_side = max(width, height)
    tier = min(
        _FLUX_SIZE_TIERS,
        key=lambda item: (abs(item[0] - long_side), item[0]),
    )[1]
    fields: dict[str, Any] = {"size": tier}
    ratio = _snap_aspect_ratio(width, height)
    if ratio != "1:1":
        fields["aspect_ratio"] = ratio
    return fields


def _qwen_size_fields(cleaned: str) -> dict[str, Any]:
    """Qwen: ``aspect_ratio``, пиксели дополнительно как ``size``."""
    aspect = _normalize_aspect_ratio(cleaned)
    if aspect is not None:
        return {"aspect_ratio": aspect}
    match = _PIXEL_SIZE.fullmatch(cleaned)
    if match is not None:
        width = int(match.group(1))
        height = int(match.group(2))
        return {
            "aspect_ratio": _snap_aspect_ratio(width, height),
            "size": f"{width}x{height}",
        }
    known = _FLUX_TIER_NAMES.get(cleaned.upper())
    if known is not None:
        return {"aspect_ratio": "1:1"}
    return {"aspect_ratio": cleaned}


def _seedream_size_fields(cleaned: str) -> dict[str, Any]:
    """Seedream: ``size_preset`` или ``width``/``height``, не OpenAI ``size``."""
    known = _FLUX_TIER_NAMES.get(cleaned.upper())
    if known is not None:
        return {"size_preset": known}
    match = _PIXEL_SIZE.fullmatch(cleaned)
    if match is not None:
        return {
            "width": int(match.group(1)),
            "height": int(match.group(2)),
        }
    aspect = _normalize_aspect_ratio(cleaned)
    if aspect is not None:
        return {"size_preset": "1K", "aspect_ratio": aspect}
    return {"size_preset": cleaned}


def _recraft_size_fields(cleaned: str) -> dict[str, Any]:
    """Recraft предпочитает ``size`` как ``w:h``; пиксели сводим к соотношению."""
    aspect = _normalize_aspect_ratio(cleaned)
    if aspect is not None:
        return {"size": aspect}
    match = _PIXEL_SIZE.fullmatch(cleaned)
    if match is not None:
        return {
            "size": _snap_aspect_ratio(int(match.group(1)), int(match.group(2))),
        }
    return {"size": cleaned}


def _banana_size_fields(cleaned: str) -> dict[str, Any]:
    """Nano Banana: ``image_resolution`` (1K/2K/4K) и при необходимости aspect."""
    known = _FLUX_TIER_NAMES.get(cleaned.upper())
    if known is not None:
        return {"image_resolution": known}
    aspect = _normalize_aspect_ratio(cleaned)
    if aspect is not None:
        return {"aspect_ratio": aspect, "image_resolution": "1K"}
    match = _PIXEL_SIZE.fullmatch(cleaned)
    if match is not None:
        width = int(match.group(1))
        height = int(match.group(2))
        long_side = max(width, height)
        tier = min(
            _FLUX_SIZE_TIERS,
            key=lambda item: (abs(item[0] - long_side), item[0]),
        )[1]
        fields: dict[str, Any] = {"image_resolution": tier}
        ratio = _snap_aspect_ratio(width, height)
        if ratio != "1:1":
            fields["aspect_ratio"] = ratio
        return fields
    return {"image_resolution": cleaned}


_OPENAI_SIZE_ALIASES = {
    "1024x1792": "1024x1536",
    "1792x1024": "1536x1024",
}
_IMAGE_PARAM_REJECTED = re.compile(
    r"complexity|quality|unknown|unsupported", re.IGNORECASE
)


def _image_params_rejected(exc: AssistAIError, payload: dict[str, Any]) -> bool:
    """True, если 400 похож на отказ от quality/complexity и их ещё можно убрать."""
    if exc.status_code != 400:
        return False
    if "quality" not in payload and "complexity" not in payload:
        return False
    return _IMAGE_PARAM_REJECTED.search(exc.message) is not None


def _image_records(data: dict[str, Any]) -> list[dict[str, str]]:
    """URL или base64 и, если провайдер прислал, ``generation_id``."""
    records: list[dict[str, str]] = []
    raw_items = data.get("data")
    if not isinstance(raw_items, list):
        return records
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        encoded = item.get("b64_json")
        if isinstance(url, str) and url:
            record = {"type": "url", "value": url}
        elif isinstance(encoded, str) and encoded:
            record = {"type": "base64", "value": encoded}
        else:
            continue
        generation_id = item.get("generation_id")
        if isinstance(generation_id, str) and generation_id:
            record["generation_id"] = generation_id
        records.append(record)
    return records


def _usage_dict(data: dict[str, Any]) -> dict[str, Any] | None:
    usage = data.get("usage")
    return usage if isinstance(usage, dict) else None


def _without_image_params(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in {"quality", "complexity"}
    }


def _image_generation_body(
    model: str,
    prompt: str,
    size: str,
    *,
    quality: str | None = None,
    background: str | None = None,
) -> dict[str, Any]:
    """Тело ``images/generations`` с учётом семейства модели.

    ``complexity`` не отправляется: на ProxyAPI разницы low/high не было.
    ``background`` — только у GPT Image.
    """
    fields: dict[str, Any] = {"model": model, "prompt": prompt, "n": 1}
    cleaned = size.strip()
    family = image_model_family(model)
    if family == "openai":
        fields["size"] = _OPENAI_SIZE_ALIASES.get(cleaned, cleaned)
        if quality:
            fields["quality"] = quality
        if background:
            fields["background"] = background
        return fields
    if family == "flux":
        fields.update(_flux_size_fields(cleaned))
        return fields
    if family == "qwen":
        fields.update(_qwen_size_fields(cleaned))
        return fields
    if family == "seedream":
        fields.update(_seedream_size_fields(cleaned))
        return fields
    if family == "banana":
        fields.update(_banana_size_fields(cleaned))
        return fields
    fields.update(_recraft_size_fields(cleaned))
    return fields
