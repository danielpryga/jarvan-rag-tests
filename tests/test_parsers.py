from __future__ import annotations

from pathlib import Path

import pytest

from app.parsing import csv_parser, json_parser, markdown, txt
from app.parsing.base import EmptyDocumentError


def test_txt_parser_extracts_text(tmp_path: Path):
    path = tmp_path / "note.txt"
    path.write_text("Hello world", encoding="utf-8")
    parsed = txt.parse(path)
    assert len(parsed.sections) == 1
    assert parsed.sections[0].text == "Hello world"


def test_txt_parser_raises_on_empty_file(tmp_path: Path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        txt.parse(path)


def test_markdown_parser_splits_on_headings(tmp_path: Path):
    path = tmp_path / "doc.md"
    path.write_text(
        "# Title\n\nIntro text.\n\n## Section A\n\nBody A.\n\n## Section B\n\nBody B.\n",
        encoding="utf-8",
    )
    parsed = markdown.parse(path)
    headings = [section.metadata.get("heading") for section in parsed.sections]
    assert "Title" in headings
    assert "Section A" in headings
    assert "Section B" in headings


def test_csv_parser_preserves_header_and_row_range(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text("name,age\nAlice,30\nBob,25\n", encoding="utf-8")
    parsed = csv_parser.parse(path)
    assert len(parsed.sections) == 1
    assert "name | age" in parsed.sections[0].text
    assert "Alice | 30" in parsed.sections[0].text
    assert parsed.sections[0].metadata["row_range"] == "2-3"


def test_csv_parser_raises_on_empty_file(tmp_path: Path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        csv_parser.parse(path)


def test_json_parser_handles_list_of_records(tmp_path: Path):
    path = tmp_path / "records.json"
    path.write_text('[{"id": 1}, {"id": 2}]', encoding="utf-8")
    parsed = json_parser.parse(path)
    assert [s.metadata["json_path"] for s in parsed.sections] == ["$[0]", "$[1]"]


def test_json_parser_handles_top_level_object(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text('{"a": 1, "b": {"nested": true}}', encoding="utf-8")
    parsed = json_parser.parse(path)
    paths = {section.metadata["json_path"] for section in parsed.sections}
    assert paths == {"$.a", "$.b"}


def test_json_parser_raises_on_invalid_json(tmp_path: Path):
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        json_parser.parse(path)
