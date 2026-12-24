"""Webhooks and the audit endpoint through the API, on the test database, with a fake LLM and a
local HTTP server standing in for n8n."""
import hashlib
import hmac
import json
import queue
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import db, llm, main, webhooks
from app.config import settings
from app.llm import EmbeddingStats
from scripts.validate_data import document_type, extract_fields

ANNEX = Path(__file__).parent.parent / "samples" / "aneks_ugovora_ana_jovic.txt"
SECRET = "test-secret-0123456789"


class Receiver:
    """Records every POST; answers with the queued status codes, then 200."""

    def __init__(self):
        self.received: queue.Queue = queue.Queue()
        self.statuses: list[int] = []
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                receiver.received.put((dict(self.headers), body))
                self.send_response(receiver.statuses.pop(0) if receiver.statuses else 200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def next(self, event: str | None = None) -> tuple[dict, dict]:
        """The next delivery (of `event`), after checking its signature like a receiver must."""
        while True:
            headers, body = self.received.get(timeout=10)
            expected = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
            assert hmac.compare_digest(headers["X-Legal-RAG-Signature"], expected)
            payload = json.loads(body)
            assert headers["X-Legal-RAG-Event"] == payload["event"] and headers["X-Legal-RAG-Delivery"] == payload["id"]
            if event is None or payload["event"] == event:
                return headers, payload


def fake_embed(conn, texts):
    return [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            .random(settings.embedding_dim, dtype=np.float32) for t in texts], EmbeddingStats()


def fake_chat(messages, model=None, **options):
    text = messages[-1]["content"]
    if options.get("response_format"):  # the audit's extraction: read the fields with the regex extractor
        return json.dumps({"document_type": document_type(text), **extract_fields(text)}, default=str), {}
    return "Nisam pronašao odgovor u dokumentima.", {}


@pytest.fixture
def client(database, monkeypatch):
    monkeypatch.setattr(llm, "embed_texts", fake_embed)
    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(webhooks, "BACKOFF_SECONDS", 0)
    monkeypatch.setattr(webhooks, "settings", replace(settings, webhook_allowed_hosts=frozenset({"n8n", "127.0.0.1"})))
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def receiver():
    r = Receiver()
    yield r
    r.server.shutdown()


def settled_deliveries(client, webhook_id: int) -> list[dict]:
    """Deliveries once none is pending: the receiver answers before the worker records the attempt."""
    for _ in range(100):
        deliveries = client.get(f"/webhooks/{webhook_id}/deliveries").json()
        if all(d["status"] != "pending" for d in deliveries):
            return deliveries
        time.sleep(0.05)
    raise AssertionError(f"deliveries still pending: {deliveries}")


def subscribe(client, receiver, events=("document.indexed", "document.deleted", "answer.flagged")) -> int:
    response = client.post("/webhooks", json={"url": receiver.url, "events": list(events), "secret": SECRET})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_register_list_and_delete(client):
    created = client.post("/webhooks", json={"url": "http://n8n:5678/webhook/abc/webhook",
                                             "events": ["answer.flagged", "answer.flagged"]}).json()
    assert created["events"] == ["answer.flagged"] and len(created["secret"]) == 64
    listed = next(w for w in client.get("/webhooks").json() if w["id"] == created["id"])
    assert listed["secret"] == "****" + created["secret"][-4:]
    for bad in ({"url": "ftp://x", "events": ["answer.flagged"]}, {"url": "http://x", "events": []},
                {"url": "http://x", "events": ["document.created"]}, {"url": "http://x", "events": ["answer.flagged"],
                                                                     "secret": "short"}):
        assert client.post("/webhooks", json=bad).status_code == 422, bad
    assert client.delete(f"/webhooks/{created['id']}").status_code == 204
    assert client.delete(f"/webhooks/{created['id']}").status_code == 404
    assert client.post(f"/webhooks/{created['id']}/test").status_code == 404


def test_events_from_upload_ask_and_delete_are_signed_and_delivered(client, receiver):
    webhook_id = subscribe(client, receiver)

    uploaded = client.post("/documents", files={"file": (ANNEX.name, ANNEX.read_bytes(), "text/plain")})
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["document_id"]
    _, indexed = receiver.next("document.indexed")
    assert indexed["data"] == {"document_id": document_id, "filename": ANNEX.name, "chunk_count": uploaded.json()["chunks"],
                               "language_script": "latin", "pages_without_text": []}

    answer = client.post("/ask", json={"question": "Kolika je stopa PDV-a?", "documents": [document_id]}).json()
    assert answer["answered"] is False
    _, flagged = receiver.next("answer.flagged")
    assert flagged["data"]["question"] == "Kolika je stopa PDV-a?" and flagged["data"]["documents"] == [document_id]
    assert flagged["data"]["sources"] and {"n", "source", "score", "text"} == set(flagged["data"]["sources"][0])

    audit = client.post(f"/documents/{document_id}/audit").json()
    assert audit["has_violations"] is True and audit["extracted"]["document_type"] == "annex"
    assert [(v["field"], v["actual_value"], v["law_reference"]) for v in audit["violations"]] == [
        ("annual_leave_days", 18, "Zakon o radu, čl. 69")]

    assert client.delete(f"/documents/{document_id}").status_code == 204
    _, deleted = receiver.next("document.deleted")
    assert deleted["data"] == {"document_id": document_id, "filename": ANNEX.name}
    assert client.post(f"/documents/{document_id}/audit").status_code == 404

    deliveries = settled_deliveries(client, webhook_id)
    assert {d["event"] for d in deliveries} == {"document.indexed", "answer.flagged", "document.deleted"}
    assert {d["status"] for d in deliveries} == {"delivered"}
    client.delete(f"/webhooks/{webhook_id}")


def test_retries_server_errors_with_the_same_delivery_id(client, receiver):
    webhook_id = subscribe(client, receiver, ["document.deleted"])
    receiver.statuses = [500, 503]
    with db.connect() as conn:
        (delivery_id,) = webhooks.emit(conn, "document.deleted", {"document_id": 1, "filename": "x.txt"})
    ids = {receiver.next()[0]["X-Legal-RAG-Delivery"] for _ in range(3)}
    assert ids == {delivery_id}
    (delivery,) = settled_deliveries(client, webhook_id)
    assert delivery["id"] == delivery_id
    assert (delivery["status"], delivery["attempts"], delivery["response_code"]) == ("delivered", 3, 200)
    client.delete(f"/webhooks/{webhook_id}")


def test_test_event_reports_the_receivers_answer(client, receiver):
    webhook_id = subscribe(client, receiver, ["answer.flagged"])
    sent = client.post(f"/webhooks/{webhook_id}/test").json()
    assert (sent["event"], sent["status"], sent["response_code"]) == ("webhook.test", "delivered", 200)
    assert receiver.next()[1]["data"]["webhook_id"] == webhook_id

    receiver.statuses = [410]  # client errors are final: no retry
    sent = client.post(f"/webhooks/{webhook_id}/test").json()
    assert (sent["status"], sent["attempts"], sent["response_code"]) == ("failed", 1, 410)
    client.delete(f"/webhooks/{webhook_id}")


def test_signature_is_hmac_sha256_of_the_raw_body():
    """A fixed vector, shared with the n8n node's test, so the two sides can never drift apart."""
    body = b'{"event":"document.indexed"}'
    assert webhooks.sign("secret", body) == "sha256=1c23da6038398df4dbfc2ed06bfb62489129606593bd914c6a4b0ccc082f7ef4"
    assert webhooks.sign("other", body) != webhooks.sign("secret", body)
    assert webhooks.sign("secret", body + b" ") != webhooks.sign("secret", body)
