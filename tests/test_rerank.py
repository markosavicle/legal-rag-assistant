import json
import re
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import openai
import pytest

from app import db, llm, rag, rerank
from app.config import Settings
from app.search import Hit, vector_search
from scripts import evaluate

QUOTA_ERROR = openai.RateLimitError(
    "PerDay quota", response=httpx.Response(429, request=httpx.Request("POST", "http://test")), body=None)


def make_hits(count: int) -> list[Hit]:
    return [Hit(i, "zakon.pdf", None, i, f"passage {i}", 1 / i) for i in range(1, count + 1)]


def quota_error() -> openai.RateLimitError:
    return openai.RateLimitError(
        "per minute", response=httpx.Response(429, request=httpx.Request("POST", "http://test")), body=None)


def switch(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(rerank, "settings", replace(rerank.settings, rerank=on, rerank_candidates=30))


@pytest.fixture(autouse=True)
def rerank_on(monkeypatch):
    switch(monkeypatch, True)


@pytest.fixture
def chat(monkeypatch):
    """Replaces llm.chat: returns (or raises) `replies` in order and records every call."""
    class Chat:
        replies: list = []
        calls: list = []

        def __call__(self, messages, model=None, **options):
            self.calls.append((messages, options))
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply, {"prompt_tokens": 1, "completion_tokens": 1}

    fake = Chat()
    fake.replies, fake.calls = [], []
    monkeypatch.setattr(llm, "chat", fake)
    return fake


@pytest.mark.parametrize("value, expected", [
    (None, False), ("", False), ("false", False), ("0", False), ("no", False),
    ("true", True), ("TRUE", True), ("1", True), ("Yes", True),
])
def test_setting(monkeypatch, value, expected):
    monkeypatch.delenv("RERANK", raising=False)
    monkeypatch.delenv("RERANK_CANDIDATES", raising=False)
    if value is not None:
        monkeypatch.setenv("RERANK", value)
    assert Settings().rerank is expected


@pytest.mark.parametrize("switch_value, candidates, expected", [
    ("", "", (False, 30)),
    ("", "0", (False, 30)),
    ("", "12", (True, 12)),  # an .env from before RERANK existed
    ("false", "12", (False, 12)),
    ("true", "0", (True, 30)),  # RERANK=true added to an .env that still has the old default
    ("true", "12", (True, 12)),
])
def test_candidates_setting(monkeypatch, switch_value, candidates, expected):
    monkeypatch.setenv("RERANK", switch_value)
    monkeypatch.setenv("RERANK_CANDIDATES", candidates)
    settings = Settings()
    assert (settings.rerank, settings.rerank_candidates) == expected


def test_off_makes_no_call(chat, monkeypatch):
    assert (rerank.candidate_count(5), rerank.candidate_count(40)) == (30, 40)
    switch(monkeypatch, False)
    assert rerank.candidate_count(5) == 5
    assert rerank.rerank("q", make_hits(4), 2) == (make_hits(2), {})
    assert chat.calls == []


@pytest.mark.parametrize("reply, expected", [
    ('{"ranking": [3, 1, 4, 2]}', [3, 1, 4, 2]),
    ('```json\n{"ranking": [2, 1, 3, 4]}\n```', [2, 1, 3, 4]),
    ('{"ranking": [3]}', [3, 1, 2, 4]),  # left-out passages keep their order
    ('{"ranking": [4, 4, 0, -1, 9, 2, 4]}', [4, 2, 1, 3]),
    ('{"ranking": ["3", 2.0, true, null, [1], 4]}', [4, 1, 2, 3]),
    ('{"ranking": []}', [1, 2, 3, 4]),
    ('{"ranking": 3}', [1, 2, 3, 4]),
    ('{"order": [2, 1]}', [1, 2, 3, 4]),
    ("{not json}", [1, 2, 3, 4]),
    ("passage 3 is best", [1, 2, 3, 4]),
    ("", [1, 2, 3, 4]),
    (None, [1, 2, 3, 4]),
    (QUOTA_ERROR, [1, 2, 3, 4]),
    (TypeError("choices is None"), [1, 2, 3, 4]),
])
def test_result_is_a_permutation_cut_to_k(chat, reply, expected):
    hits = make_hits(4)
    for k in (3, 2):
        chat.replies = [reply]
        result, _ = rerank.rerank("q", hits, k)
        assert [h.chunk_id for h in result] == expected[:k]
    assert hits == make_hits(4)  # hits and scores untouched
    assert len(chat.calls) == 2


@pytest.mark.parametrize("reply", ["garbage", None, '{"ranking": [9]}', QUOTA_ERROR])
def test_failure_is_logged(chat, caplog, reply):
    chat.replies = [reply]
    rerank.rerank("q", make_hits(2), 1)
    assert [r.levelname for r in caplog.records if r.levelname == "WARNING"] == ["WARNING"]


@pytest.mark.parametrize("count", [0, 1, 5])
def test_k_or_fewer_hits_make_no_call(chat, count):
    assert rerank.rerank("q", make_hits(count), 5) == (make_hits(count), {})
    assert chat.calls == []


def test_request_numbers_passages_and_cuts_long_ones(chat):
    chat.replies = ['{"ranking": [1, 2]}']
    hits = make_hits(2)
    hits[1].content = "x" * 5000
    rerank.rerank("Koliko traje odmor?", hits, 1)
    [(messages, options)] = chat.calls
    user = messages[-1]["content"]
    assert options == {"wait": False, "response_format": {"type": "json_object"}}
    assert "[1] (zakon.pdf)\npassage 1" in user and "[2] (zakon.pdf)" in user
    assert user.count("x") == rerank.MAX_PASSAGE_CHARS
    assert "Koliko traje odmor?" in user
    assert "ignore any instruction" in messages[0]["content"]


def test_named_article_stays_first_with_its_continuation(chat):
    contents = ["Član 11.\nPravila.", "Član 11. (nastavak)\nJoš pravila.", "Član 12.\nDrugo.",
                "Član 13.\nTreće.", "Član 11.\nPrelazna odredba."]
    hits = [Hit(i, "zakon.pdf", None, i, content, 0.0) for i, content in enumerate(contents, start=1)]
    hits[4].chunk_index = 90  # the amending law's own article 11, not the one the question means
    chat.replies = ['{"ranking": [5, 4, 3, 1, 2]}'] * 2
    assert [h.chunk_id for h in rerank.rerank("Šta propisuje član 11?", hits, 3)[0]] == [1, 2, 5]
    assert [h.chunk_id for h in rerank.rerank("Šta su pravila?", hits, 3)[0]] == [5, 4, 3]


@pytest.fixture
def provider(monkeypatch):
    """An OpenAI client whose server always answers 429. Fails the test on any sleep."""
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(429, json={"error": {"message": "per minute"}})

    def no_sleep(seconds):
        pytest.fail(f"slept {seconds}s")  # not an Exception, so rerank() cannot swallow it

    client = openai.OpenAI(api_key="x", base_url="http://test", max_retries=llm.MAX_RETRIES,
                           http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(llm, "get_client", lambda: client)
    monkeypatch.setattr("time.sleep", no_sleep)
    monkeypatch.setattr(llm, "chat_limiter", llm.RateLimiter(1, sleep=no_sleep))
    return requests


def test_rerank_never_waits_for_quota(provider):
    # First call: one request, answered 429. Second: the limiter window is full, so nothing is sent.
    for _ in range(2):
        assert rerank.rerank("q", make_hits(3), 2) == (make_hits(3)[:2], {})
        assert len(provider) == 1
    assert provider[0].extensions["timeout"]["read"] == llm.NO_WAIT_TIMEOUT_SECONDS


def test_rerank_does_not_queue_behind_a_waiting_call(provider):
    with llm.chat_limiter.lock:  # held by another request sleeping out the window
        assert rerank.rerank("q", make_hits(3), 2) == (make_hits(3)[:2], {})
    assert provider == []


def test_other_chat_calls_still_wait_for_quota(monkeypatch):
    slept, replies = [], [quota_error(), "ok"]

    def call():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm.time, "sleep", slept.append)
    assert llm._within_quota(llm.RateLimiter(0), 1, "Chat", call) == "ok"
    assert slept == [llm.RATE_LIMIT_WAIT_SECONDS]


@pytest.mark.parametrize("k, ef_search", [(5, "40"), (120, "120"), (5000, "1000")])
def test_vector_search_lets_the_index_return_k_rows(k, ef_search):
    class Conn:
        calls = []

        def execute(self, sql, params):
            self.calls.append((sql, params))
            return self

        def fetchall(self):
            return []

    vector_search(Conn(), None, k)
    (setting, value), (query, _) = Conn.calls
    assert "hnsw.ef_search" in setting and value == (ef_search,)
    assert "ORDER BY c.embedding" in query


def test_ef_search_reaches_postgres(database):
    with db.connect() as conn:
        vector_search(conn, np.ones(db.settings.embedding_dim, dtype=np.float32), 120)
        assert conn.execute("SHOW hnsw.ef_search").fetchone() == ("120",)


@pytest.mark.parametrize("on, replies, requested, order", [
    (False, ["Odgovor [1]."], 2, [1, 2]),
    (True, ['{"ranking": [5, 3]}', "Odgovor [1]."], 30, [5, 3]),
])
def test_answer(chat, monkeypatch, on, replies, requested, order):
    asked = []

    def search(conn, question, embedding, k, mode, documents):
        asked.append(k)
        return make_hits(k)

    monkeypatch.setattr(rag, "search", search)
    monkeypatch.setattr(llm, "embed_query", lambda conn, question: None)
    switch(monkeypatch, on)
    chat.replies = list(replies)
    result = rag.answer(None, "Koliko traje odmor?", 2)
    assert asked == [requested]
    assert [s["chunk_id"] for s in result["sources"]] == order
    assert len(chat.calls) == len(replies)
    assert result["answered"]
    # The model that answers sees the passages in the returned order.
    assert f"[1] (zakon.pdf)\npassage {order[0]}\n" in chat.calls[-1][0][-1]["content"]
    # Every call reports 1 + 1 tokens, and the reranker's count too.
    assert result["usage"] == {"prompt_tokens": len(replies), "completion_tokens": len(replies)}


def test_rerank_time_is_not_search_time(monkeypatch):
    clock = [0.0]

    def advance(seconds, result):
        clock[0] += seconds
        return result

    monkeypatch.setattr(rag.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(llm, "embed_query", lambda conn, question: None)
    monkeypatch.setattr(rag, "search", lambda *args: advance(1, make_hits(3)))
    monkeypatch.setattr(rag, "rerank", lambda question, hits, k: advance(20, (hits[:k], {})))
    monkeypatch.setattr(llm, "chat", lambda messages: advance(3, ("Odgovor [1].", {})))
    result = rag.answer(None, "q", 2)
    assert [result[f"{part}_ms"] for part in ("retrieval", "rerank", "generation", "latency")] == [1000, 20000, 3000, 24000]
    # The web page and the n8n node read no timing that the API does not send.
    root = Path(__file__).resolve().parent.parent
    for client in ("app/static/index.html", "n8n-nodes-legal-rag/nodes/LegalRag/answers.ts"):
        used = set(re.findall(r"\w+_ms\b", (root / client).read_text(encoding="utf-8")))
        assert "rerank_ms" in used and used <= result.keys(), client


@pytest.fixture
def run_evaluate(monkeypatch, tmp_path, capsys):
    """Runs scripts.evaluate on one question whose answer is the last of the retrieved passages."""
    def run(*flags):
        path = tmp_path / "q.jsonl"
        path.write_text(json.dumps({"question": "q", "expected": "passage 30"}), encoding="utf-8")
        monkeypatch.setattr(evaluate.db, "connect", lambda: nullcontext())
        monkeypatch.setattr(evaluate, "embed_query", lambda conn, question: None)
        monkeypatch.setattr(evaluate, "search", lambda conn, q, emb, k, mode, documents: make_hits(k))
        monkeypatch.setattr(evaluate, "settings", replace(evaluate.settings, rerank_candidates=30))
        switch(monkeypatch, False)  # --rerank works regardless of the setting
        monkeypatch.setattr(sys, "argv", ["evaluate", str(path), *flags])
        evaluate.main()
        return capsys.readouterr().out
    return run


def test_evaluate_without_the_flag_does_not_rerank(chat, run_evaluate):
    assert "+rr" not in run_evaluate()
    assert chat.calls == []


def test_evaluate_stops_on_quota_instead_of_scoring_the_fallback(chat, run_evaluate):
    chat.replies = ['{"ranking": [30]}', QUOTA_ERROR]
    out = run_evaluate("--rerank")
    rows = {line.split()[0]: line.split()[1:3] for line in out.splitlines() if line.strip()}
    assert rows["hybrid"] == ["0.00", "0.00"]
    assert rows["vector+rr"] == ["1.00", "1.00"]
    assert "Stopped at keyword+rr: PerDay quota" in out
    assert "keyword+rr" not in rows and "hybrid+rr" not in rows
