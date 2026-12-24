"""The webhook SSRF guard, without a database or network: name resolution, the HTTP transport and the
database connection are replaced."""
import socket
import ssl
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import httpcore
import httpx
import pytest
from fastapi import HTTPException

from app import webhooks
from app.config import Settings, settings

PUBLIC, PUBLIC_V6 = "93.184.216.34", "2606:4700::1111"


@pytest.fixture(autouse=True)
def dns(monkeypatch):
    """Host -> addresses; hosts that are not in it do not resolve."""
    names = {"hooks.example.com": [PUBLIC]}

    def getaddrinfo(host, port, *args, **kwargs):
        if host not in names:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port))
                for a in names[host]]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(webhooks, "settings", replace(settings, webhook_allowed_hosts=frozenset({"n8n", "10.0.0.5"})))
    return names


class UnreadableBody(httpx.SyncByteStream):
    def __iter__(self):
        raise AssertionError("the response body was read")


@pytest.fixture
def http(monkeypatch):
    """Records requests; answers with the queued responses or exceptions, then 200."""
    state = SimpleNamespace(requests=[], pools=[], answers=[])

    def handle_request(transport, request):
        state.requests.append(request)
        state.pools.append(transport._pool)
        answer = state.answers.pop(0) if state.answers else 200
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, headers={"Location": "http://169.254.169.254/"}, stream=UnreadableBody())

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    return state


@pytest.fixture
def deliver(monkeypatch):
    """Runs webhooks.deliver for a stored subscription URL."""
    monkeypatch.setattr(webhooks, "BACKOFF_SECONDS", 0)

    def run(url):
        attempts = 0

        def execute(sql, params):
            nonlocal attempts
            if sql.startswith("SELECT"):
                row = ("webhook.test", {"id": "d1"}, url, "secret")
            else:
                attempts += 1
                status, code, error, id_ = params
                row = (id_, "webhook.test", status, attempts, code, error, None, None)
            return SimpleNamespace(fetchone=lambda: row)

        monkeypatch.setattr(webhooks.db, "connect", lambda: nullcontext(SimpleNamespace(execute=execute)))
        return webhooks.deliver("d1")

    return run


def register_error(url: str) -> str:
    with pytest.raises(HTTPException) as e:
        webhooks.create_webhook(webhooks.WebhookRequest(url=url, events=["answer.flagged"]))
    assert e.value.status_code == 422
    return e.value.detail


@pytest.mark.parametrize("host, addresses", [
    ("127.0.0.1", ["127.0.0.1"]),
    ("localhost", ["::1", "127.0.0.1"]),
    ("2130706433", ["127.0.0.1"]),  # decimal form, as the C library resolves it
    ("db", ["172.18.0.2"]),
    ("192.168.1.10", ["192.168.1.10"]),
    ("100.64.0.1", ["100.64.0.1"]),
    ("169.254.169.254", ["169.254.169.254"]),
    ("[::1]", ["::1"]),
    ("[fd00::1]", ["fd00::1"]),
    ("[fec0::1]", ["fec0::1"]),
    ("[fe80::1]", ["fe80::1"]),
    ("[::ffff:10.0.0.1]", ["::ffff:10.0.0.1"]),
    ("[64:ff9b::a9fe:a9fe]", ["64:ff9b::a9fe:a9fe"]),  # NAT64 form of 169.254.169.254
    ("224.0.0.1", ["224.0.0.1"]),
    ("[ff0e::1]", ["ff0e::1"]),
    ("0.0.0.0", ["0.0.0.0"]),
    ("mixed.example.com", [PUBLIC, "10.0.0.1"]),
    ("n8n.example.com", ["10.0.0.5"]),  # the list matches whole host names, not addresses behind them
])
def test_internal_addresses_are_refused_at_registration_and_delivery(dns, http, deliver, host, addresses):
    dns[host.strip("[]")] = addresses
    url = f"http://{host}:8080/hook"
    assert "WEBHOOK_ALLOWED_HOSTS" in register_error(url)
    delivery = deliver(url)
    assert (delivery["status"], delivery["attempts"], delivery["response_code"]) == ("failed", 1, None)
    assert "WEBHOOK_ALLOWED_HOSTS" in delivery["error"]
    assert http.requests == []


@pytest.mark.parametrize("address", ["169.254.169.254", "::ffff:169.254.169.254", "fe80::1", "224.0.0.1", "0.0.0.0", "::"])
def test_listed_hosts_may_be_private_but_never_link_local_multicast_or_unspecified(dns, http, deliver, address):
    dns["n8n"] = ["172.18.0.3"]
    dns["10.0.0.5"] = ["10.0.0.5"]
    assert deliver("http://N8N:5678/webhook/x")["status"] == "delivered"
    assert deliver("http://10.0.0.5/x")["status"] == "delivered"
    assert [r.url.host for r in http.requests] == ["172.18.0.3", "10.0.0.5"]
    dns["n8n"] = [address]
    assert "even for hosts" in register_error("http://n8n:5678/webhook/x")
    assert deliver("http://n8n:5678/webhook/x")["status"] == "failed"
    assert len(http.requests) == 2


@pytest.mark.parametrize("url", ["http://user:pass@hooks.example.com/", "http://user@n8n:5678/", "http://:80/",
                                 "http://hooks.example.com:99999/", "http://0177.0.0.1/"])
def test_credentials_and_invalid_urls_are_refused(http, deliver, url):
    assert "pass@" not in register_error(url)
    assert (deliver(url)["status"], http.requests) == ("failed", [])


def test_unresolved_name_is_accepted_and_delivery_retries(monkeypatch, http, deliver):
    conn = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchone=lambda: (7, None)))
    monkeypatch.setattr(webhooks.db, "connect", lambda: nullcontext(conn))
    request = webhooks.WebhookRequest(url="http://n8n:5678/x", events=["answer.flagged"])
    assert webhooks.create_webhook(request)["id"] == 7
    delivery = deliver("http://n8n:5678/x")
    assert (delivery["status"], delivery["attempts"], http.requests) == ("failed", webhooks.ATTEMPTS, [])
    assert delivery["error"].startswith("DNS lookup failed")


def test_dns_rebinding_after_registration_is_blocked(dns, http, deliver):
    webhooks._resolve("https://hooks.example.com/")  # accepted at registration
    dns["hooks.example.com"] = ["127.0.0.1"]
    assert (deliver("https://hooks.example.com/")["status"], http.requests) == ("failed", [])


@pytest.mark.parametrize("address, netloc", [(PUBLIC, PUBLIC), (PUBLIC_V6, f"[{PUBLIC_V6}]")])
def test_connects_to_the_checked_address_as_the_original_host(monkeypatch, dns, http, deliver, address, netloc):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    dns["hooks.example.com"] = [address]
    assert deliver("https://hooks.example.com:8443/a%2Fb?q=1&r=%20")["status"] == "delivered"
    (request,), (pool,) = http.requests, http.pools
    assert str(request.url) == f"https://{netloc}:8443/a%2Fb?q=1&r=%20"
    assert request.headers["Host"] == "hooks.example.com:8443"
    assert request.extensions["sni_hostname"] == "hooks.example.com"
    assert not isinstance(pool, httpcore.HTTPProxy)
    assert pool._ssl_context.check_hostname and pool._ssl_context.verify_mode == ssl.CERT_REQUIRED


def test_next_address_is_tried_when_one_does_not_connect(dns, http, deliver):
    dns["hooks.example.com"] = [PUBLIC_V6, PUBLIC]
    http.answers = [httpx.ConnectError("unreachable")]
    delivery = deliver("http://hooks.example.com/")
    assert (delivery["status"], delivery["attempts"]) == ("delivered", 1)
    assert [r.url.host for r in http.requests] == [PUBLIC_V6, PUBLIC]


@pytest.mark.parametrize("answer, code, error", [
    (302, 302, "HTTP 302"), (410, 410, "HTTP 410"),
    (httpx.RemoteProtocolError("illegal status line: b'internal secret'"), None, "RemoteProtocolError")])
def test_redirects_are_not_followed_and_no_response_text_is_kept(http, answer, code, error):
    http.answers = [answer]
    assert webhooks._post("http://hooks.example.com/", b"{}", {}) == (code, error)
    assert len(http.requests) == 1


def test_response_text_stored_by_older_versions_is_not_returned():
    assert webhooks._delivery(("d1", "e", "failed", 1, 500, "internal secret", None, None))["error"] == "HTTP 500"


def test_allowed_hosts_setting(monkeypatch):
    monkeypatch.delenv("WEBHOOK_ALLOWED_HOSTS", raising=False)
    assert Settings().webhook_allowed_hosts == {"n8n"}
    monkeypatch.setenv("WEBHOOK_ALLOWED_HOSTS", " N8N, 192.168.1.10,,")
    assert Settings().webhook_allowed_hosts == {"n8n", "192.168.1.10"}
