from __future__ import annotations

from app.chunking.chunker import chunk_document
from app.parsing.base import ParsedSection


def test_never_splits_mid_word():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = chunk_document([ParsedSection(text=text)], max_tokens=50, overlap_tokens=10)

    assert len(chunks) > 1
    for chunk in chunks:
        for token in chunk.text.split():
            assert token.startswith("word"), f"split mid-word: {token!r}"


def test_respects_approximate_token_budget():
    text = "\n\n".join(
        f"Paragraph number {i} with a bit of extra filler text to pad it out." for i in range(60)
    )
    chunks = chunk_document([ParsedSection(text=text)], max_tokens=64, overlap_tokens=16)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count <= 64


def test_overlap_carries_trailing_context_into_next_chunk():
    paragraphs = [f"Paragraph {i} has some content in it." for i in range(20)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_document([ParsedSection(text=text)], max_tokens=20, overlap_tokens=8)

    assert len(chunks) > 1
    last_unit_of_first_chunk = chunks[0].text.split("\n\n")[-1]
    assert last_unit_of_first_chunk in chunks[1].text


def test_chunks_never_cross_a_section_boundary():
    sections = [
        ParsedSection(text="Content that belongs only to sheet A.", metadata={"sheet": "A"}),
        ParsedSection(text="Content that belongs only to sheet B.", metadata={"sheet": "B"}),
    ]
    chunks = chunk_document(sections, max_tokens=512, overlap_tokens=64)

    assert len(chunks) == 2
    assert chunks[0].metadata["sheet"] == "A"
    assert "sheet A" in chunks[0].text
    assert "sheet B" not in chunks[0].text
    assert chunks[1].metadata["sheet"] == "B"
    assert "sheet A" not in chunks[1].text
