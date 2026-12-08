from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_session
from app.main import app


class _EmptyResult:
    def all(self):
        return []

    def scalar_one_or_none(self):
        return None

    def scalars(self):
        return self


class _FakeSession:
    async def execute(self, *_args, **_kwargs):
        return _EmptyResult()

    async def scalar(self, *_args, **_kwargs):
        return 0


async def _fake_get_session():
    yield _FakeSession()


@pytest.fixture(autouse=True)
def _override_session():
    app.dependency_overrides[get_session] = _fake_get_session
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def client() -> TestClient:
    # Deliberately not `with TestClient(app) as client:` — that would run
    # the app's lifespan (real watcher + real DB engine), which these
    # dependency-injected unit tests neither need nor want.
    return TestClient(app)


def test_health_reports_ok_shape(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"status", "database", "watcher", "embedding_endpoint"}
    assert body["database"] == "ok"  # the fake session's execute() never raises


def test_status_shape(client: TestClient):
    response = client.get("/rag/status")
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "total_documents",
        "by_status",
        "by_extension",
        "last_scan_at",
        "queue_size",
    }


def test_retrieve_returns_empty_results_for_empty_index(client: TestClient):
    with patch("app.api.retrieval.embed_texts", new=AsyncMock(return_value=[[0.0] * 1024])):
        response = client.post("/rag/retrieve", json={"query": "test", "top_k": 3})
    assert response.status_code == 200
    assert response.json() == {"results": []}


def test_retrieve_rejects_invalid_top_k(client: TestClient):
    response = client.post("/rag/retrieve", json={"query": "test", "top_k": 0})
    assert response.status_code == 422


def test_retrieve_rejects_out_of_range_min_score(client: TestClient):
    response = client.post("/rag/retrieve", json={"query": "test", "min_score": 1.5})
    assert response.status_code == 422


def test_documents_list_shape(client: TestClient):
    response = client.get("/rag/documents")
    assert response.status_code == 200
    body = response.json()
    assert body == {"total": 0, "items": []}


def test_documents_list_rejects_invalid_limit(client: TestClient):
    response = client.get("/rag/documents", params={"limit": 0})
    assert response.status_code == 422
