import io
import json
import logging
import re
import shutil
import subprocess
from contextlib import nullcontext

import pytest
from fastapi import UploadFile

from app import ingest, llm, main
from app.llm import EmbeddingStats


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


def test_indexed_event_lists_pages_without_text(monkeypatch):
    result = {"document_id": 1, "filename": "ugovor.pdf", "chunks": 1, "language_script": "latin", "pages_without_text": [2]}
    events = []
    monkeypatch.setattr(main.db, "connect", lambda: nullcontext())
    monkeypatch.setattr(main, "ingest_file", lambda *args: result)
    monkeypatch.setattr(main.webhooks, "emit", lambda conn, event, data: events.append((event, data)))
    assert main.upload_document(UploadFile(io.BytesIO(b"fake"), filename="ugovor.pdf")) == result
    [(event, data)] = events
    assert event == "document.indexed" and data["pages_without_text"] == [2]


@pytest.mark.skipif(not shutil.which("node"), reason="node not available")
@pytest.mark.parametrize("pages", [[], [2, 3]])
def test_web_ui_warns_about_pages_without_text(pages):
    """Runs the page's own uploadFiles() in Node with a stubbed DOM and API."""
    html = (main.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    upload = re.search(r"^async function uploadFiles.*?^}", html, re.DOTALL | re.MULTILINE).group()
    result = {"chunks": 5, "embeddings_cached": 0, "pages_without_text": pages}
    script = f"""
        const added = [], status = {{}};
        const item = {{ lastElementChild: status, insertAdjacentHTML: (_, html) => added.push(html) }};
        const document = {{ createElement: () => item }}, $ = () => ({{ prepend() {{}} }});
        const escapeHtml = String, loadDocuments = () => {{}}, api = async () => ({json.dumps(result)});
        {upload}
        uploadFiles([{{ name: "ugovor.pdf" }}]).then(() => console.log(JSON.stringify([status.className, added])));
    """
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    status, added = json.loads(out)
    assert status == "st-ok" and len(added) == bool(pages)
    assert all("page 2, 3" in warning for warning in added)
