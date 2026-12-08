# jarvan-rag-tests

Testy pytest modułu RAG z projektu Jarvan oraz wynik ich uruchomienia.

```
tests/            testy (parsery, chunker, hashowanie, API, ingest, indeksowanie)
results/pytest.txt   wynik `pytest -v`
```

Testy importują kod aplikacji, który nie jest częścią tego repozytorium, dlatego nie da się ich uruchomić samodzielnie. Wynik w `results/pytest.txt` pochodzi z uruchomienia w kontenerze z modułem RAG i bazą Postgres: 28 testów, wszystkie zakończone powodzeniem.
