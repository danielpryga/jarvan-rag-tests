import os

# Importing app.models (transitively, via app.main / app.api / ...) triggers
# Settings() validation at class-definition time (the pgvector column needs
# RAG_EMBEDDING_DIMENSION, and DATABASE_URL is a required field with no
# default). Give it a harmless placeholder so pure unit/API tests can import
# everything without a real database — tests that need a real one set/check
# their own DATABASE_URL via `session_factory` in test_indexing_integration.py.
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
