from bisect import bisect_right
from pathlib import Path

import numpy as np
import pytest

from app import db, llm
from app.chunking import chunk_document, text_hash
from app.config import settings
from app.ingest import DuplicateDocumentError, ingest_file, join_pages
from app.llm import EmbeddingStats


def page_of(chunk, starts, numbers):
    return numbers[bisect_right(starts, chunk.start) - 1]


def test_article_crossing_a_page_break_stays_together():
    pages = [
        (1, "Član 1.\nPrvi deo prvog člana koji se nastavlja"),
        (2, "na sledećoj strani.\n\nČlan 2.\nDrugi član."),
    ]
    text, starts, numbers = join_pages(pages)
    chunks = chunk_document(text, size=800, overlap=100)
    assert [c.text.splitlines()[0] for c in chunks] == ["Član 1.", "Član 2."]
    assert "nastavlja\n\nna sledećoj strani" in chunks[0].text
    assert [page_of(c, starts, numbers) for c in chunks] == [1, 2]


def test_empty_pages_are_skipped():
    text, starts, numbers = join_pages([(1, "Član 1.\nTekst."), (2, "   "), (3, "Član 2.\nJoš teksta.")])
    assert numbers == [1, 3]
    chunks = chunk_document(text)
    assert [page_of(c, starts, numbers) for c in chunks] == [1, 3]


def test_single_text_document_has_no_page():
    text, starts, numbers = join_pages([(None, "Član 1.\nTekst.")])
    assert [page_of(c, starts, numbers) for c in chunk_document(text)] == [None]


def fake_embed(conn, texts):
    return [np.full(settings.embedding_dim, 0.1, dtype=np.float32) for _ in texts], EmbeddingStats()


def test_crlf_and_lf_copies_of_one_document_are_duplicates(database, monkeypatch, tmp_path):
    """The bytes differ, the text does not: the second upload is refused (it was indexed twice once)."""
    monkeypatch.setattr(llm, "embed_texts", fake_embed)
    text = Path("samples/aneks_ugovora_ana_jovic.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    lf, crlf = tmp_path / "lf.txt", tmp_path / "crlf.txt"
    lf.write_bytes(text.encode())
    crlf.write_bytes(text.replace("\n", "\r\n").encode())
    assert lf.read_bytes() != crlf.read_bytes()
    with db.connect() as conn:
        first = ingest_file(conn, lf, "aneks.txt")
        with pytest.raises(DuplicateDocumentError, match=f"document {first['document_id']}"):
            ingest_file(conn, crlf, "aneks (windows).txt")
        conn.execute("DELETE FROM documents WHERE id = %s", (first["document_id"],))


def test_backfill_gives_existing_rows_the_hash_a_new_upload_would_get(database, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "embed_texts", fake_embed)
    path = Path("samples/ugovor_o_radu_ana_jovic.txt")
    with db.connect() as conn:
        document_id = ingest_file(conn, path)["document_id"]
        expected = conn.execute("SELECT text_hash FROM documents WHERE id = %s", (document_id,)).fetchone()[0]
        conn.execute("UPDATE documents SET text_hash = NULL WHERE id = %s", (document_id,))  # a pre-v0.2.1 row
        db.init_db()
        assert conn.execute("SELECT text_hash FROM documents WHERE id = %s", (document_id,)).fetchone()[0] == expected
        assert expected == text_hash(path.read_text(encoding="utf-8"))
        conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
