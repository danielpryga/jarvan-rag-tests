from __future__ import annotations

from pathlib import Path

from app.indexing.hashing import hash_file, hash_text


def test_hash_text_is_deterministic_and_sensitive_to_content():
    assert hash_text("hello") == hash_text("hello")
    assert hash_text("hello") != hash_text("world")


def test_hash_file_matches_known_sha256(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"hello")
    # sha256("hello") — a well-known reference value.
    assert hash_file(path) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_hash_file_changes_when_content_changes(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"version one")
    first = hash_file(path)
    path.write_bytes(b"version two")
    second = hash_file(path)
    assert first != second
