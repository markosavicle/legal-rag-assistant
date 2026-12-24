"""Outbound webhooks, so n8n (the Legal RAG Trigger node) or anything else hears about events
instead of polling.

Every delivery is a JSON POST of {"id", "event", "created_at", "data"} with these headers:

  X-Legal-RAG-Event      document.indexed | document.deleted | answer.flagged | webhook.test
  X-Legal-RAG-Delivery   UUID, the same on every retry of one delivery, so receivers can de-duplicate
  X-Legal-RAG-Signature  sha256=<hex HMAC-SHA256 of the raw body, keyed with the subscription's secret>

Deliveries run on a small thread pool, so the request that caused the event never waits on a
subscriber. A delivery is tried up to 4 times (3 retries, 1 s, 2 s and 4 s apart) on network errors,
5xx, 408 and 429; other 4xx answers are final. Every attempt updates its row in webhook_deliveries,
and deliveries still pending when the API stopped are resumed when it starts again.

Subscribers choose the URL, so it must not reach internal services: hosts outside
WEBHOOK_ALLOWED_HOSTS may only resolve to public addresses. That is checked at registration and again
on every attempt, which then connects to the checked address. Response bodies are never read.
"""
import hashlib
import hmac
import ipaddress
import json
import logging
import secrets
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Query
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from app import db
from app.config import settings

log = logging.getLogger("uvicorn.error")

Event = Literal["document.indexed", "document.deleted", "answer.flagged"]
TEST_EVENT = "webhook.test"
ATTEMPTS = 4
BACKOFF_SECONDS = 1.0
TIMEOUT_SECONDS = 10.0
NAT64 = ipaddress.ip_network("64:ff9b::/96")

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="webhook")


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def mask(secret: str) -> str:
    return "****" + secret[-4:]


def _queue(conn, event: str, data: dict, subscription_id: int | None = None) -> list[str]:
    """One pending delivery row per subscriber of `event` (or for one subscription), committed
    before any delivery starts."""
    if subscription_id is None:
        subscribers = [r[0] for r in conn.execute(
            "SELECT id FROM webhook_subscriptions WHERE %s = ANY(events) ORDER BY id", (event,)).fetchall()]
    else:
        subscribers = [subscription_id]
    ids = []
    for subscriber in subscribers:
        delivery_id = str(uuid.uuid4())
        payload = {"id": delivery_id, "event": event, "created_at": datetime.now(timezone.utc).isoformat(), "data": data}
        conn.execute("INSERT INTO webhook_deliveries (id, subscription_id, event, payload) VALUES (%s, %s, %s, %s)",
                     (delivery_id, subscriber, event, Jsonb(payload)))
        ids.append(delivery_id)
    return ids


def emit(conn, event: Event, data: dict) -> list[str]:
    """Queue `event` for its subscribers and deliver in the background. Never raises: the upload or
    answer that caused the event has already succeeded and must not fail because of a webhook."""
    try:
        ids = _queue(conn, event, data)
    except Exception:
        log.exception("Could not queue webhook event %s", event)
        return []
    for delivery_id in ids:
        _pool.submit(deliver, delivery_id)
    return ids


class BlockedURL(Exception):
    """The webhook policy refuses this URL; trying again cannot help."""


def _check_address(address: str, listed: bool) -> None:
    ip = ipaddress.ip_address(address)
    if ip.version == 6:  # judge the IPv4 address that the packets would really go to
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        raise BlockedURL("Webhook host resolves to a link-local, multicast or unspecified address, "
                         "which is refused even for hosts in WEBHOOK_ALLOWED_HOSTS")
    # is_global alone lets a few reserved and site-local IPv6 ranges through.
    if not listed and (not ip.is_global or ip.is_reserved or (ip.version == 6 and ip.is_site_local)):
        raise BlockedURL("Webhook host resolves to a non-public address; if it is trusted, "
                         "add the host to WEBHOOK_ALLOWED_HOSTS")


def _resolve(url: str) -> tuple[httpx.URL, list[str]]:
    """The parsed URL and the addresses of its host, all allowed by the policy. Raises BlockedURL
    when it is refused and OSError when the name does not resolve."""
    try:
        target = httpx.URL(url)
        host = target.raw_host.decode("ascii")
        if target.userinfo:
            raise BlockedURL("Webhook URL must not contain a user name or password")
        if not host or (target.port or 0) > 65535:
            raise BlockedURL("Webhook URL is not valid")
        found = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (httpx.InvalidURL, UnicodeError):  # UnicodeError: a host name DNS cannot represent
        raise BlockedURL("Webhook URL is not valid") from None
    addresses = list(dict.fromkeys(info[4][0] for info in found))
    for address in addresses:
        _check_address(address, listed=host.lower() in settings.webhook_allowed_hosts)
    return target, addresses


def _post(url: str, body: bytes, headers: dict) -> tuple[int | None, str | None]:
    """One attempt: (status code, error). Raises BlockedURL when the policy refuses the URL."""
    try:
        target, addresses = _resolve(url)
    except OSError as e:
        return None, f"DNS lookup failed: {e}"[:500]
    headers = {**headers, "Host": target.netloc.decode("ascii")}
    extensions = {"sni_hostname": target.raw_host.decode("ascii")}  # also the name the certificate must match
    error = None
    # trust_env=False ignores proxy variables; create_ssl_context() still honours SSL_CERT_FILE.
    with httpx.Client(trust_env=False, verify=httpx.create_ssl_context(), follow_redirects=False,
                      timeout=TIMEOUT_SECONDS) as client:
        for address in addresses:
            try:
                with client.stream("POST", target.copy_with(host=address), content=body, headers=headers,
                                   extensions=extensions) as response:
                    code = response.status_code
                    return code, None if response.is_success else f"HTTP {code}"
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:  # nothing was sent: try the next address
                error = f"{type(e).__name__}: {e}"[:500]
            except httpx.HTTPError as e:
                return None, type(e).__name__  # protocol error messages can quote the response
    return None, error


def _retryable(code: int | None) -> bool:
    return code is None or code >= 500 or code in (408, 429)


def deliver(delivery_id: str, attempts: int = ATTEMPTS) -> dict:
    """POST one delivery until a 2xx, a final error, or `attempts` run out. Returns its last state."""
    with db.connect() as conn:
        row = conn.execute(
            "SELECT d.event, d.payload, s.url, s.secret FROM webhook_deliveries d "
            "JOIN webhook_subscriptions s ON s.id = d.subscription_id WHERE d.id = %s", (delivery_id,)).fetchone()
        if row is None:  # the subscription was deleted meanwhile, and its deliveries with it
            return {}
        event, payload, url, secret = row
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "legal-rag-webhooks",
            "X-Legal-RAG-Event": event,
            "X-Legal-RAG-Delivery": delivery_id,
            "X-Legal-RAG-Signature": sign(secret, body),
        }
        for attempt in range(1, attempts + 1):
            try:
                code, error = _post(url, body, headers)
                retry = attempt < attempts and _retryable(code)
            except BlockedURL as e:
                code, error, retry = None, str(e), False
            ok = code is not None and 200 <= code < 300
            status = "delivered" if ok else "pending" if retry else "failed"
            state = conn.execute(
                "UPDATE webhook_deliveries SET attempts = attempts + 1, status = %s, response_code = %s, error = %s, "
                "updated_at = now() WHERE id = %s "
                "RETURNING id, event, status, attempts, response_code, error, created_at, updated_at",
                (status, code, error, delivery_id)).fetchone()
            if status != "pending":
                break
            time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
    if status == "failed":
        log.warning("Webhook %s to %s failed after %d attempt(s): %s", event, url, attempt, error or code)
    return _delivery(state)


def resume_pending() -> None:
    """Deliveries left pending by a stop or crash are sent again at start-up."""
    with db.connect() as conn:
        for (delivery_id,) in conn.execute(
                "SELECT id FROM webhook_deliveries WHERE status = 'pending' ORDER BY created_at").fetchall():
            _pool.submit(deliver, str(delivery_id))


def _delivery(row) -> dict:
    keys = ("id", "event", "status", "attempts", "response_code", "error", "created_at", "updated_at")
    delivery = dict(zip(keys, (str(row[0]), *row[1:])))
    if delivery["error"] and delivery["response_code"]:  # rows from older versions hold response text here
        delivery["error"] = f"HTTP {delivery['response_code']}"
    return delivery


# ---------------------------------------------------------------------------------------------
# Routes (protected by the app-wide X-API-Key check)
# ---------------------------------------------------------------------------------------------

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


class WebhookRequest(BaseModel):
    url: str = Field(pattern=r"^https?://[^\s/]+\S*$", description="Where to POST events (http or https)")
    events: list[Event] = Field(min_length=1)
    secret: str | None = Field(None, min_length=16, description="HMAC key; generated when omitted")


@router.post("", status_code=201)
def create_webhook(request: WebhookRequest):
    try:
        _resolve(request.url)
    except BlockedURL as e:
        raise HTTPException(422, str(e))
    except OSError:
        pass  # the receiver may not be running yet; every delivery checks again
    secret = request.secret or secrets.token_hex(32)
    events = list(dict.fromkeys(request.events))
    with db.connect() as conn:
        id_, created_at = conn.execute(
            "INSERT INTO webhook_subscriptions (url, events, secret) VALUES (%s, %s, %s) RETURNING id, created_at",
            (request.url, events, secret)).fetchone()
    # The only time the secret is shown in full.
    return {"id": id_, "url": request.url, "events": events, "secret": secret, "created_at": created_at}


@router.get("")
def list_webhooks():
    with db.connect() as conn:
        rows = conn.execute("SELECT id, url, events, secret, created_at FROM webhook_subscriptions ORDER BY id").fetchall()
    return [{"id": r[0], "url": r[1], "events": r[2], "secret": mask(r[3]), "created_at": r[4]} for r in rows]


@router.delete("/{webhook_id}", status_code=204)
def delete_webhook(webhook_id: int):
    with db.connect() as conn:
        if conn.execute("DELETE FROM webhook_subscriptions WHERE id = %s", (webhook_id,)).rowcount == 0:
            raise HTTPException(404, "Webhook not found")


def _require(conn, webhook_id: int) -> None:
    if conn.execute("SELECT 1 FROM webhook_subscriptions WHERE id = %s", (webhook_id,)).fetchone() is None:
        raise HTTPException(404, "Webhook not found")


@router.post("/{webhook_id}/test")
def send_test_event(webhook_id: int):
    """Send a signed webhook.test event now (one attempt) and report how the receiver answered."""
    with db.connect() as conn:
        _require(conn, webhook_id)
        (delivery_id,) = _queue(conn, TEST_EVENT, {"message": "Test event from Legal RAG Assistant",
                                                   "webhook_id": webhook_id}, webhook_id)
    return deliver(delivery_id, attempts=1)


@router.get("/{webhook_id}/deliveries")
def list_deliveries(webhook_id: int, limit: int = Query(20, ge=1, le=100)):
    """Most recent deliveries first: status, attempts, the receiver's HTTP code and error."""
    with db.connect() as conn:
        _require(conn, webhook_id)
        rows = conn.execute(
            "SELECT id, event, status, attempts, response_code, error, created_at, updated_at FROM webhook_deliveries "
            "WHERE subscription_id = %s ORDER BY created_at DESC LIMIT %s", (webhook_id, limit)).fetchall()
    return [_delivery(r) for r in rows]
