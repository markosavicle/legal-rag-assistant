import logging
from contextlib import nullcontext

import pytest
from docx import Document

from app import ingest, llm
from app.llm import EmbeddingStats


def extract(doc, tmp_path) -> str:
    path = tmp_path / "doc.docx"
    doc.save(path)
    [(_, text)] = ingest.extract_pages(path)
    return text


def table(container, rows):
    t = container.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            t.cell(r, c).text = value
    return t


def test_table_stays_between_paragraphs_with_merged_nested_and_empty_rows(tmp_path):
    doc = Document()
    doc.add_paragraph("Pre")
    t = table(doc, [["", ""], ["Bruto\nzarada", "180.000"], ["", ""], ["Dodaci", ""]])
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Zarada"
    table(t.cell(3, 1), [["Topli obrok", "5.000"]])
    doc.add_paragraph("Posle")
    assert extract(doc, tmp_path) == "Pre\nZarada\nBruto zarada | 180.000\nDodaci | Topli obrok | 5.000\nPosle"


def test_document_without_tables_is_unchanged(tmp_path):
    doc = Document()
    for line in ("Prvi  red", "", "Drugi\tred"):
        doc.add_paragraph(line)
    assert extract(doc, tmp_path) == "Prvi  red\n\nDrugi\tred"


def test_table_only_document(tmp_path):
    doc = Document()
    table(doc, [["Rok", "30 dana"]])
    assert extract(doc, tmp_path) == "Rok | 30 dana"


class FakeConn:
    """No duplicates; every insert gets id 1."""

    row = None

    def execute(self, sql, params):
        self.row = (1,) if sql.startswith("INSERT") else None
        return self

    def fetchone(self):
        return self.row

    def transaction(self):
        return nullcontext()

    def cursor(self):
        return nullcontext(self)

    def executemany(self, sql, rows):
        pass


def ingest_pages(monkeypatch, tmp_path, pages, name="ugovor.pdf"):
    path = tmp_path / name
    path.write_bytes(b"fake")
    monkeypatch.setattr(ingest, "extract_pages", lambda p: pages)
    monkeypatch.setattr(llm, "embed_texts", lambda conn, texts: ([None] * len(texts), EmbeddingStats()))
    return ingest.ingest_file(FakeConn(), path)


def test_pages_without_text_are_returned_and_logged(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        result = ingest_pages(monkeypatch, tmp_path, [(1, "Tekst."), (2, ""), (3, " \n ")])
    assert result["pages_without_text"] == [2, 3]
    assert "ugovor.pdf" in caplog.text and "[2, 3]" in caplog.text


def test_format_without_pages_has_an_empty_list(monkeypatch, tmp_path, caplog):
    assert ingest_pages(monkeypatch, tmp_path, [(None, "Tekst.")], "a.txt")["pages_without_text"] == []
    assert not caplog.records


def test_scanned_file_asks_for_ocr(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="scanned and needs OCR"):
        ingest_pages(monkeypatch, tmp_path, [(1, ""), (2, "")])
