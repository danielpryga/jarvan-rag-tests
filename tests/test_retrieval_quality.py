"""Retrieval quality checks against a running RAG service.

Unlike the other tests these need the live service with the syllabus corpus
indexed (RAG_URL, default http://localhost:8100). When the service is not
reachable the whole module is skipped.

The assertions mirror the acceptance criteria K1-K4 of the project write-up.
"""
from __future__ import annotations

import os
import statistics
import time

import httpx
import pytest

RAG_URL = os.environ.get("RAG_URL", "http://localhost:8100")
MIN_SCORE = 0.3  # value used by the application's search screen

# (question, code of the expected syllabus in the file name)
IN_CORPUS = [
    ("Kto jest koordynatorem przedmiotu Cyberbezpieczeństwo?", "ZUI25C"),
    ("Jakie zagadnienia obejmuje przedmiot cyberbezpieczeństwo?", "ZUI25C"),
    ("Czego uczy się na przedmiocie Matematyka obliczeniowa?", "ZUI25MO"),
    ("Kto prowadzi matematykę obliczeniową?", "ZUI25MO"),
    ("Jakie pojęcia z algebry liniowej i rachunku różniczkowego obejmują zajęcia?", "ZUI25MO"),
    ("Kto jest koordynatorem przedmiotu Systemy AI?", "ZUI25SAI"),
    ("Czy na zajęciach omawiane są modele językowe i agenty AI?", "ZUI25SAI"),
    ("Jakie poziomy tworzą warstwową strukturę systemów informatycznych?", "ZUI25SSI"),
    ("Kto prowadzi przedmiot Struktura systemów informatycznych?", "ZUI25SSI"),
    ("Kto jest koordynatorem przedmiotu Zarządzanie jakością?", "ZUI25ZJ"),
    ("Z jakiego przedmiotu jest Proseminarium?", "ZUI25P"),
    ("Programowanie w języku wysokiego poziomu - sylabus", "ZUI25PJWP"),
]

OUT_OF_CORPUS = [
    "Jak ugotować barszcz czerwony?",
    "Kto wygrał mistrzostwa świata w piłce nożnej w 2018 roku?",
    "Jaka jest stolica Australii?",
    "Przepis na szarlotkę",
]


def _retrieve(client: httpx.Client, query: str, top_k: int, min_score: float | None = None):
    body: dict = {"query": query, "top_k": top_k}
    if min_score is not None:
        body["min_score"] = min_score
    started = time.perf_counter()
    response = client.post("/rag/retrieve", json=body)
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    return response.json()["results"], elapsed


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=RAG_URL, timeout=30.0) as http:
        try:
            http.get("/health").raise_for_status()
        except httpx.HTTPError:
            pytest.skip(f"RAG service not reachable at {RAG_URL}")
        _retrieve(http, "rozgrzewka", top_k=1)  # warm-up, not measured
        yield http


@pytest.fixture(scope="module")
def measurements(client):
    """One request per in-corpus question: (expected code, rank or None, seconds)."""
    rows = []
    for question, code in IN_CORPUS:
        results, elapsed = _retrieve(client, question, top_k=3)
        rank = next(
            (i + 1 for i, item in enumerate(results) if code in item["source"]["relative_path"]),
            None,
        )
        rows.append((code, rank, elapsed))
    return rows


@pytest.mark.parametrize("question,code", IN_CORPUS)
def test_expected_document_in_top_3(client, question, code):
    results, _ = _retrieve(client, question, top_k=3)
    paths = [item["source"]["relative_path"] for item in results]
    assert any(code in path for path in paths), f"{code} not in top-3: {paths}"


def test_k1_hit_at_3_at_least_80_percent(measurements):
    hits = sum(rank is not None for _, rank, _ in measurements)
    assert hits / len(measurements) >= 0.8


def test_k2_hit_at_1_at_least_60_percent(measurements):
    hits = sum(rank == 1 for _, rank, _ in measurements)
    assert hits / len(measurements) >= 0.6


def test_k3_latency_median_below_300_ms_and_max_below_1_s(measurements):
    times = [elapsed for _, _, elapsed in measurements]
    assert statistics.median(times) < 0.3
    assert max(times) < 1.0


@pytest.mark.xfail(
    strict=True,
    reason="K4 not met: min_score=0.3 lets 2 of 4 out-of-corpus questions through (risk R1)",
)
def test_k4_out_of_corpus_questions_return_no_results(client):
    empty = sum(
        len(_retrieve(client, question, top_k=8, min_score=MIN_SCORE)[0]) == 0
        for question in OUT_OF_CORPUS
    )
    assert empty >= 3
