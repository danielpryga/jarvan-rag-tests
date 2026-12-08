from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.ingest import ingest_document
from app.config import get_settings
from app.db.session import get_session
from app.main import app
from app.schemas.ingest import IngestDocumentRequest

# Needs a real Postgres with the `rag` schema migrated — same pattern as
# test_indexing_integration.py. Skips cleanly if that isn't available.


async def _database_reachable() -> bool:
    try:
        engine = create_async_engine(get_settings().database_url)
        async with engine.connect() as connection:
            await connection.execute(select(1))
        await engine.dispose()
        return True
    except Exception:
        return False


@pytest.fixture
async def session_factory():
    if not await _database_reachable():
        pytest.skip("Wymaga uruchomionego Postgresa z zastosowaną migracją rag.")
    engine = create_async_engine(get_settings().database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.fixture(autouse=True)
def _stub_embeddings(monkeypatch):
    """Same rationale as test_indexing_integration.py: avoids requiring a
    real embeddings service (the point under test is the endpoint's
    validation + file-write + index_file wiring, not TEI itself)."""
    dimension = get_settings().rag_embedding_dimension

    async def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
        return [[0.0] * dimension for _ in texts]

    monkeypatch.setattr("app.indexing.pipeline.embed_texts", _fake_embed_texts)


async def _fake_get_session():
    # Never actually used — every test below 400s before the handler
    # touches the session — but Depends(get_session) still needs *a*
    # override matching backend/tests/test_api_smoke.py's own pattern.
    yield None


def test_ingest_rejects_path_outside_study_prefix():
    # Pure validation — no DB/event-loop involved, request 400s before any
    # session use.
    app.dependency_overrides[get_session] = _fake_get_session
    try:
        response = TestClient(app).post(
            "/rag/internal/documents",
            json={"relative_path": "outside/note.md", "content": "hello"},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 400
    assert "study/" in response.json()["detail"]


def test_ingest_rejects_unsupported_extension():
    app.dependency_overrides[get_session] = _fake_get_session
    try:
        response = TestClient(app).post(
            "/rag/internal/documents",
            json={"relative_path": "study/research-feed/note.pdf", "content": "hello"},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 400


def test_ingest_rejects_path_traversal():
    app.dependency_overrides[get_session] = _fake_get_session
    try:
        response = TestClient(app).post(
            "/rag/internal/documents",
            json={"relative_path": "study/../../etc/passwd.md", "content": "hello"},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 400


async def test_ingest_writes_and_indexes_a_document(tmp_path: Path, session_factory, monkeypatch):
    # Calls the endpoint function directly (not through TestClient/ASGI) so
    # this stays on the single event loop pytest-asyncio already gave
    # session_factory's engine — routing this same call through TestClient
    # instead drives it via TestClient's own separate anyio portal/loop,
    # which crashed asyncpg's connection cleanup with "Event loop is
    # closed" (reproduced while writing this test). test_indexing_integration.py
    # avoids the same trap the same way: calling pipeline functions directly.
    monkeypatch.setattr(
        "app.api.ingest.get_settings",
        lambda: SimpleNamespace(rag_docs_path=str(tmp_path)),
    )

    async with session_factory() as session:
        result = await ingest_document(
            IngestDocumentRequest(
                relative_path="study/research-feed/example.md",
                content="# Example\n\n" + "Some real content to chunk and embed. " * 30,
            ),
            session=session,
        )

    assert result.relative_path == "study/research-feed/example.md"
    assert result.status == "indexed"
    assert result.chunk_count > 0
    assert (tmp_path / "study/research-feed/example.md").exists()


async def test_ingest_function_rejects_bad_path_directly():
    # A second angle on the same validation the HTTP-level tests above
    # cover, but as a plain async call — confirms ingest_document() itself
    # raises HTTPException(400) rather than relying only on FastAPI's own
    # request handling to surface it.
    with pytest.raises(HTTPException) as exc_info:
        await ingest_document(
            IngestDocumentRequest(relative_path="outside/note.md", content="hello"),
            session=None,  # never reached — rejected before any session use
        )
    assert exc_info.value.status_code == 400
