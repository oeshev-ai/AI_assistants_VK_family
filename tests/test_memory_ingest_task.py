"""Ингест: разбор, отказ без текста, семафор, статус failed."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.memory.file_storage import FakeFileStorage, NewMemoryFile
from app.memory.ingest import reset_ingest_gate, run_ingest
from app.memory.parse import NoTextLayer, pdf_pages


class _Disk:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    async def download_file(
        self,
        object_key: str,
        destination: Path,
        *,
        max_bytes: int | None = None,
    ) -> None:
        del object_key, max_bytes
        destination.write_bytes(self.payload)


class _Embed:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.calls = 0

    async def embed(
        self, texts: list[str], *, user_id: int | None = None
    ) -> tuple[tuple[float, ...], ...]:
        del user_id
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.05)
        self.active -= 1
        return tuple((1.0, 0.0, 0.0) for _text in texts)


class _Boom:
    async def embed(
        self, texts: list[str], *, user_id: int | None = None
    ) -> tuple[tuple[float, ...], ...]:
        del texts, user_id
        raise ValueError("embed")


def _pdf(text: str) -> bytes:
    import fitz  # type: ignore[import-untyped]

    document = fitz.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def test_blank_pdf_has_no_text_layer(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    path.write_bytes(_pdf(""))
    with pytest.raises(NoTextLayer):
        pdf_pages(path)


async def _queued(store: FakeFileStorage, name: str = "a.pdf") -> str:
    row = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename=name,
            mime="application/pdf",
            size_bytes=10,
            sha256="d" * 64,
            s3_key=f"memory/1/{name}",
            kind="pdf" if name.endswith(".pdf") else "text",
        )
    )
    return row.id


@pytest.mark.asyncio
async def test_pdf_ingest_writes_chunks_and_blank_scan_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_CHUNK_TOKENS", "50")
    monkeypatch.setenv("MEMORY_CHUNK_OVERLAP", "0")
    store = FakeFileStorage(dim=3)
    file_id = await _queued(store)
    status = await run_ingest(
        store=store,
        storage=_Disk(_pdf("Hello from file")),
        embedder=_Embed(),
        file_id=file_id,
        user_id=1,
        s3_key="memory/1/a.pdf",
        kind="pdf",
        filename="a.pdf",
    )
    assert status == "ready"
    ready = await store.get(1, file_id)
    assert ready is not None and ready.chunks_count >= 1
    hits = await store.text_candidates(1, "Hello", limit=5)
    assert hits and "Hello" in hits[0].content
    assert hits[0].page == 1

    blank_id = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="scan.pdf",
            mime="application/pdf",
            size_bytes=10,
            sha256="e" * 64,
            s3_key="memory/1/scan.pdf",
            kind="pdf",
        )
    )
    failed = await run_ingest(
        store=store,
        storage=_Disk(_pdf("")),
        embedder=_Embed(),
        file_id=blank_id.id,
        user_id=1,
        s3_key="memory/1/scan.pdf",
        kind="pdf",
        filename="scan.pdf",
    )
    assert failed == "no_text_layer"
    row = await store.get(1, blank_id.id)
    assert row is not None and row.status == "failed"
    assert row.error_code == "no_text_layer"


@pytest.mark.asyncio
async def test_too_many_chunks_and_embed_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_MAX_CHUNKS_PER_FILE", "1")
    monkeypatch.setenv("MEMORY_CHUNK_TOKENS", "50")
    monkeypatch.setenv("MEMORY_CHUNK_OVERLAP", "0")
    store = FakeFileStorage(dim=3)
    file_id = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="long.txt",
            mime="text/plain",
            size_bytes=80,
            sha256="f" * 64,
            s3_key="memory/1/long.txt",
            kind="text",
        )
    )
    payload = ("слово " * 80).encode()
    status = await run_ingest(
        store=store,
        storage=_Disk(payload),
        embedder=_Embed(),
        file_id=file_id.id,
        user_id=1,
        s3_key="memory/1/long.txt",
        kind="text",
        filename="long.txt",
    )
    assert status == "too_many_chunks"
    assert (await store.get(1, file_id.id)).status == "failed"  # type: ignore[union-attr]

    other = await store.insert_queued(
        NewMemoryFile(
            user_id=1,
            filename="b.txt",
            mime="text/plain",
            size_bytes=4,
            sha256="a" * 64,
            s3_key="memory/1/b.txt",
            kind="text",
        )
    )
    embed = _Embed()
    budget = await run_ingest(
        store=store,
        storage=_Disk("привет".encode()),
        embedder=_Boom(),
        file_id=other.id,
        user_id=1,
        s3_key="memory/1/b.txt",
        kind="text",
        filename="b.txt",
    )
    assert budget == "embed"
    assert embed.calls == 0


@pytest.mark.asyncio
async def test_ingest_semaphore_is_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_INGEST_MAX_CONCURRENT", "1")
    monkeypatch.setenv("MEMORY_CHUNK_TOKENS", "200")
    monkeypatch.setenv("MEMORY_CHUNK_OVERLAP", "0")
    reset_ingest_gate()
    store = FakeFileStorage(dim=3)
    embed = _Embed()
    ids: list[str] = []
    for index, sha in enumerate(("1" * 64, "2" * 64)):
        row = await store.insert_queued(
            NewMemoryFile(
                user_id=1,
                filename=f"{index}.txt",
                mime="text/plain",
                size_bytes=6,
                sha256=sha,
                s3_key=f"memory/1/{index}.txt",
                kind="text",
            )
        )
        ids.append(row.id)
    await asyncio.gather(
        *(
            run_ingest(
                store=store,
                storage=_Disk("текст файл".encode()),
                embedder=embed,
                file_id=file_id,
                user_id=1,
                s3_key="memory/1/x.txt",
                kind="text",
                filename="x.txt",
            )
            for file_id in ids
        )
    )
    assert embed.max_active == 1
    reset_ingest_gate()
