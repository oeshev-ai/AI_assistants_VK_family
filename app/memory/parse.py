"""Текст из PDF, обычного файла и готовой расшифровки.

PDF без текстового слоя для обычного сохранения — отказ.
Описание скана делает vision, не этот разбор.
Текст декодируется как utf-8, затем cp1251.
"""

from __future__ import annotations

from pathlib import Path

_TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".csv",
        ".json",
        ".log",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".sql",
        ".yml",
        ".yaml",
        ".toml",
        ".ini",
        ".xml",
        ".html",
        ".css",
        ".sh",
        ".rb",
        ".php",
        ".c",
        ".h",
        ".cpp",
        ".cs",
    }
)


class NoTextLayer(Exception):
    """В PDF нет текста, который можно положить в чанки."""


class ParseFailed(Exception):
    """Файл не открылся. Подробности в лог не кладём: там бывает содержимое."""


_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})


def is_image_document(mime: str, filename: str) -> bool:
    lowered = mime.casefold().split(";", 1)[0].strip()
    if lowered.startswith("image/"):
        return True
    return Path(filename).suffix.casefold() in _IMAGE_SUFFIXES


def is_text_document(mime: str, filename: str) -> bool:
    lowered = mime.casefold().split(";", 1)[0].strip()
    if lowered.startswith("text/"):
        return True
    if lowered in {"application/json", "application/xml", "application/yaml"}:
        return True
    suffix = Path(filename).suffix.casefold()
    return suffix in _TEXT_SUFFIXES


def is_pdf_document(mime: str, filename: str) -> bool:
    lowered = mime.casefold().split(";", 1)[0].strip()
    if lowered == "application/pdf":
        return True
    return Path(filename).suffix.casefold() == ".pdf"


_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_ZIP_LOCAL = b"PK\x03\x04"


def is_docx_document(mime: str, filename: str) -> bool:
    lowered = mime.casefold().split(";", 1)[0].strip()
    if lowered == _DOCX_MIME:
        return True
    return Path(filename).suffix.casefold() == ".docx"


def docx_signature_matches(data: bytes) -> bool:
    """DOCX — это ZIP с ``word/document.xml``.

    Расширение или MIME без этой сигнатуры в очередь не попадают:
    чужой файл под именем .docx разбираться не должен.
    """
    if not data.startswith(_ZIP_LOCAL):
        return False
    import zipfile
    from io import BytesIO

    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            names = {name.replace("\\", "/") for name in archive.namelist()}
    except zipfile.BadZipFile:
        return False
    return "word/document.xml" in names


def docx_text(path: Path) -> str:
    """Абзацы и строки таблиц в порядке документа. Страниц у DOCX нет."""
    try:
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise ParseFailed from exc
    try:
        document = Document(str(path))
        parts: list[str] = []
        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                text = Paragraph(child, document).text.strip()
                if text:
                    parts.append(text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    line = " | ".join(cell for cell in cells if cell)
                    if line:
                        parts.append(line)
    except Exception as exc:
        raise ParseFailed from exc
    return "\n\n".join(parts)


def decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return data.decode("cp1251")
        except UnicodeDecodeError:
            return data.decode("utf-8", errors="replace")


def read_text_file(path: Path) -> str:
    return decode_text(path.read_bytes())


def pdf_overview(data: bytes) -> tuple[bool, int] | None:
    """Есть ли текстовый слой и сколько страниц. ``None`` — файл не открылся."""
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError:
        return None
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return None
    try:
        pages = int(document.page_count)
        has_text = False
        for page in document:
            raw = page.get_text("text")
            text = raw if isinstance(raw, str) else str(raw or "")
            if text.strip():
                has_text = True
                break
        return has_text, pages
    finally:
        document.close()


def pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Страницы с 1. Пустой текстовый слой — ``NoTextLayer``."""
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ParseFailed from exc
    try:
        document = fitz.open(path)
    except Exception as exc:
        raise ParseFailed from exc
    try:
        pages: list[tuple[int, str]] = []
        for index, page in enumerate(document, start=1):
            raw = page.get_text("text")
            text = raw if isinstance(raw, str) else str(raw or "")
            pages.append((index, text))
    finally:
        document.close()
    if not any(text.strip() for _page, text in pages):
        raise NoTextLayer
    return pages
