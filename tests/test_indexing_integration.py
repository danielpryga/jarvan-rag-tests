from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import get_settings
from app.indexing.pipeline import delete_file, index_file
from app.models.chunk import Chunk
from app.models.document import Document

# Needs a real Postgres with the `rag` schema migrated:
#   docker compose up -d postgres
#   docker compose run --rm rag alembic upgrade head
# Skips cleanly if that isn't available, so the rest of the suite still runs.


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
    """Avoids requiring a real embeddings service for this test — returns a
    fixed zero vector so what's under test is the DB round-trip, not TEI."""
    dimension = get_settings().rag_embedding_dimension

    async def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
        return [[0.0] * dimension for _ in texts]

    monkeypatch.setattr("app.indexing.pipeline.embed_texts", _fake_embed_texts)


async def test_reindex_after_change_replaces_chunks_without_duplicates(
    tmp_path: Path, session_factory
) -> None:
    relative = "sample.txt"
    (tmp_path / relative).write_text("Hello world. " * 50, encoding="utf-8")

    async with session_factory() as session:
        await index_file(session, tmp_path, relative)

    async with session_factory() as session:
        document = (
            await session.execute(select(Document).where(Document.relative_path == relative))
        ).scalar_one()
        assert document.status == "indexed"
        first_chunk_count = document.chunk_count
        assert first_chunk_count > 0

    # Re-indexing unchanged content must be a no-op, not a duplicate insert.
    async with session_factory() as session:
        await index_file(session, tmp_path, relative)
        chunks = (
            (await session.execute(select(Chunk).where(Chunk.document_id == document.id)))
            .scalars()
            .all()
        )
        assert len(chunks) == first_chunk_count

    # Changed content must fully replace the old chunks, not append to them.
    (tmp_path / relative).write_text("Completely different content. " * 50, encoding="utf-8")
    async with session_factory() as session:
        await index_file(session, tmp_path, relative)
        chunks = (
            (await session.execute(select(Chunk).where(Chunk.document_id == document.id)))
            .scalars()
            .all()
        )
        assert len(chunks) > 0
        assert all("Completely different" in chunk.content for chunk in chunks)

    async with session_factory() as session:
        await delete_file(session, relative)
        remaining_document = (
            await session.execute(select(Document).where(Document.relative_path == relative))
        ).scalar_one_or_none()
        assert remaining_document is None
        remaining_chunks = (
            (await session.execute(select(Chunk).where(Chunk.document_id == document.id)))
            .scalars()
            .all()
        )
        assert remaining_chunks == []
