import asyncio
import io
import json
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from docx import Document
from fastapi import FastAPI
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


@pytest.mark.parametrize("path", ["/legal/documents", "/ask"])
def test_limit_does_not_depend_on_the_path(client, monkeypatch, path):
    outer = FastAPI()
    outer.mount("/legal", main.app)
    monkeypatch.setattr(main, "app", outer if path.startswith("/legal") else main.app)
    chunks = [b"x" * 500] * 10
    headers = [(b"content-type", b"application/x-www-form-urlencoded" if "documents" in path else b"application/json")]
    assert post(path, headers, chunks) == (413, {"detail": main.UPLOAD_TOO_LARGE}, 4)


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


XML = "<a>" + "<b/>" * 100 + "</a>"


@pytest.mark.parametrize("name, content, counted", [
    ("word/document.xml", XML.encode(), True),
    ("word/media/image1.png", XML.encode(), True),  # [Content_Types].xml can declare this name to be XML
    ("word/document.xml", b"\xef\xbb\xbf \n" + XML.encode(), True),
    ("word/document.xml", XML.encode("utf-16"), True),
    ("word/document.xml", XML.encode("utf-16-be"), True),
    ("word/document.xml", ("<?xml version='1.0'?>" + XML).encode("cp037"), True),
    ("word/media/image1.png", b"\x89PNG\r\n\x1a\n" + b"0" * 5000, False),
], ids=["utf-8", "xml-named-png", "bom", "utf-16", "utf-16-no-bom", "ebcdic", "image"])
def test_docx_xml_has_its_own_limit(tmp_path, monkeypatch, name, content, counted):
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes())
    with ZipFile(path) as package:
        base = sum(entry.file_size for entry in package.infolist() if not entry.filename.endswith(".jpeg"))
    with ZipFile(path, "a", ZIP_DEFLATED) as package:
        package.writestr(name.replace("document", "extra"), content)
    xml_size = base + (len(content) if counted else 0)
    monkeypatch.setattr(ingest, "MAX_DOCX_XML_BYTES", xml_size)
    ingest.extract_pages(path)
    monkeypatch.setattr(ingest, "MAX_DOCX_XML_BYTES", xml_size - 1)
    with pytest.raises(ValueError, match="MB of XML"):
        ingest.extract_pages(path)


def test_small_docx_with_huge_xml_is_422(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10**6)
    monkeypatch.setattr(main, "ingest_file", ingest.ingest_file)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as package:
        package.writestr("word/document.xml", b"<a>" + b"<w:p/>" * (4 * 1024 * 1024))  # 24 MB
    response = upload(client, buffer.getvalue(), "a.docx")
    assert response.status_code == 422
    assert "more than 20 MB of XML" in response.json()["detail"]


def test_docx_files_are_parsed_one_at_a_time(tmp_path, monkeypatch):
    active, seen = [], []

    def slow_parse(path):
        active.append(path)
        seen.append(len(active))
        time.sleep(0.02)
        active.pop()
        return ""

    monkeypatch.setattr(ingest, "_docx_text", slow_parse)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(ingest.extract_pages, [tmp_path / "a.docx"] * 4))
    assert seen == [1] * 4


def test_parsed_docx_is_freed_before_the_next(tmp_path, monkeypatch):
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes())
    opened, open_docx = [], ingest._open_docx

    def tracked(path):
        doc = open_docx(path)
        opened.append(weakref.ref(doc.part))
        return doc

    monkeypatch.setattr(ingest, "_open_docx", tracked)
    ingest.extract_pages(path)
    assert opened[0]() is None


def test_max_upload_mb_setting(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "")
    assert Settings().max_upload_mb == 25
    for bad in ("0", "-1", "2.5", "x"):
        monkeypatch.setenv("MAX_UPLOAD_MB", bad)
        with pytest.raises(ValueError, match="MAX_UPLOAD_MB must be a positive integer"):
            Settings()
