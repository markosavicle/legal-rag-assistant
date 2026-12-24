import asyncio
import io
import json
from contextlib import nullcontext
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app import ingest, main
from app.config import Settings

LIMIT, OVERHEAD = 1000, 500
RESULT = {"document_id": 1, "filename": "a.txt", "chunks": 1, "language_script": "latin", "pages_without_text": []}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", LIMIT)
    monkeypatch.setattr(main, "MULTIPART_OVERHEAD_BYTES", OVERHEAD)
    monkeypatch.setattr(main.db, "connect", lambda: nullcontext())
    monkeypatch.setattr(main.webhooks, "emit", lambda *args: None)
    monkeypatch.setattr(main, "ingest_file", lambda conn, path, name: RESULT)
    return TestClient(main.app)  # not entered, so the lifespan does not touch the database


def upload(client, content, name="a.txt"):
    return client.post("/documents", files={"file": (name, content)})


def post(path, headers, chunks):
    """Send a request straight to the app; return (status, JSON body, number of chunks it read)."""
    sent, read = [], 0

    async def receive():
        nonlocal read
        read += 1
        return {"type": "http.request", "body": chunks[read - 1], "more_body": read < len(chunks)}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
             "raw_path": path.encode(), "query_string": b"", "root_path": "", "headers": headers,
             "client": ("test", 1), "server": ("test", 80)}
    asyncio.run(main.app(scope, receive, send))
    return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:])), read


def test_exact_file_limit(client):
    assert upload(client, b"x" * LIMIT).status_code == 201
    response = upload(client, b"x" * (LIMIT + 1))  # within the envelope allowance: the endpoint's own check
    assert (response.status_code, response.json()) == (413, {"detail": main.UPLOAD_TOO_LARGE})
    assert f"{main.settings.max_upload_mb} MB" in main.UPLOAD_TOO_LARGE


def test_unsupported_type_is_still_reported_first(client):
    assert upload(client, b"x" * (LIMIT + 1), "a.exe").status_code == 400


def test_oversized_content_length_is_rejected_unread(client):
    headers = [(b"content-type", b"multipart/form-data; boundary=b"),
               (b"content-length", str(LIMIT + OVERHEAD + 1).encode())]
    assert post("/documents", headers, [b"x"]) == (413, {"detail": main.UPLOAD_TOO_LARGE}, 0)


def test_oversized_chunked_body_is_stopped_early(client):
    start = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.txt"\r\n\r\n'
    chunks = [start, *[b"x" * 500] * 10, b"\r\n--b--\r\n"]
    headers = [(b"content-type", b"multipart/form-data; boundary=b"), (b"transfer-encoding", b"chunked")]
    assert post("/documents", headers, chunks) == (413, {"detail": main.UPLOAD_TOO_LARGE}, 4)


def test_other_routes_have_no_limit(client, monkeypatch):
    monkeypatch.setattr(main.rag, "answer", lambda *args: {"answered": True})
    assert client.post("/ask", json={"question": "x" * (LIMIT + OVERHEAD + 1)}).json() == {"answered": True}


def docx_bytes():
    buffer = io.BytesIO()
    Document().save(buffer)
    return buffer.getvalue()


def zip_bytes():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as package:
        package.writestr("word/document.xml", b"0" * 5000)
    return buffer.getvalue()


def damaged_entry():
    data = bytearray(docx_bytes())
    data[60:90] = b"\xff" * 30  # inside the first entry's data; the zip directory stays valid
    return bytes(data)


def forged_size():
    data = bytearray(zip_bytes())
    size = data.rfind(b"PK\x01\x02") + 24  # the uncompressed size in the zip directory
    data[size:size + 4] = (10).to_bytes(4, "little")
    return bytes(data)


@pytest.mark.parametrize("content, expanded_limit, message", [
    (zip_bytes(), 4999, "unpacks to more than"),
    (b"not a zip", 10**8, "corrupt"),
    (docx_bytes()[:-100], 10**8, "corrupt"),
    (damaged_entry(), 10**8, "corrupt"),
    (zip_bytes(), 5000, "corrupt"),  # a valid zip without the DOCX parts
    (forged_size(), 4999, "corrupt"),
], ids=["expansion", "not-a-zip", "truncated", "damaged-entry", "no-docx-parts", "forged-size"])
def test_bad_docx_is_422(client, monkeypatch, content, expanded_limit, message):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10**6)
    monkeypatch.setattr(main, "ingest_file", ingest.ingest_file)
    monkeypatch.setattr(ingest, "MAX_DOCX_EXPANDED_BYTES", expanded_limit)
    response = upload(client, content, "a.docx")
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_max_upload_mb_setting(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "")
    assert Settings().max_upload_mb == 25
    for bad in ("0", "-1", "2.5", "x"):
        monkeypatch.setenv("MAX_UPLOAD_MB", bad)
        with pytest.raises(ValueError, match="MAX_UPLOAD_MB must be a positive integer"):
            Settings()
