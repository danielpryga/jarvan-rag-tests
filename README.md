# jarvan-rag-tests

Testy pytest modułu RAG z projektu Jarvan oraz wynik ich uruchomienia.

```
tests/               testy
results/pytest.txt   wynik `pytest -v`: 43 passed, 1 xfailed
```

Większość testów (parsery, chunker, hashowanie, API, ingest, indeksowanie) importuje kod aplikacji, który nie jest częścią tego repozytorium, więc nie da się ich uruchomić samodzielnie. `tests/test_retrieval_quality.py` odpytuje działający serwis RAG (adres w zmiennej `RAG_URL`, domyślnie `http://localhost:8100`) i bez niego jest pomijany.

Wynik pochodzi z uruchomienia w kontenerze z modułem RAG i bazą Postgres. Jeden test (`test_k4_out_of_corpus_questions_return_no_results`) jest oznaczony jako `xfail`: opisuje znany, jeszcze niepoprawiony problem z progiem podobieństwa.
