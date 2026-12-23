import json
import sys
from contextlib import nullcontext
from dataclasses import replace

import httpx
import openai
import pytest

from app import llm, rag, rerank
from app.search import Hit
from scripts import evaluate

QUOTA_ERROR = openai.RateLimitError(
    "PerDay quota", response=httpx.Response(429, request=httpx.Request("POST", "http://test")), body=None)


def make_hits(count: int) -> list[Hit]:
    return [Hit(i, "zakon.pdf", None, i, f"passage {i}", 1 / i) for i in range(1, count + 1)]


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
    for k in (4, 2):
        chat.replies = [reply]
        result = rerank.rerank("q", hits, k)
        assert [h.chunk_id for h in result] == expected[:k]
    assert hits == make_hits(4)  # hits and scores untouched
    assert len(chat.calls) == 2


@pytest.mark.parametrize("reply", ["garbage", None, QUOTA_ERROR])
def test_failure_is_logged(chat, caplog, reply):
    chat.replies = [reply]
    rerank.rerank("q", make_hits(2), 2)
    assert [r.levelname for r in caplog.records if r.levelname == "WARNING"] == ["WARNING"]


@pytest.mark.parametrize("count", [0, 1])
def test_nothing_to_rank_makes_no_call(chat, count):
    assert rerank.rerank("q", make_hits(count), 5) == make_hits(count)
    assert chat.calls == []


def test_request_numbers_and_truncates_passages(chat):
    chat.replies = ['{"ranking": [1, 2]}']
    hits = make_hits(2)
    hits[1].content = "x" * (rerank.PASSAGE_CHARS + 50)
    rerank.rerank("Koliko traje odmor?", hits, 2)
    [(messages, options)] = chat.calls
    user = messages[-1]["content"]
    assert options == {"response_format": {"type": "json_object"}}
    assert "[1] (zakon.pdf)\npassage 1" in user and "[2] (zakon.pdf)" in user
    assert user.count("x") == rerank.PASSAGE_CHARS
    assert "Koliko traje odmor?" in user


@pytest.mark.parametrize("candidates, replies, requested, order", [
    (0, ["Odgovor [1]."], 2, [1, 2]),
    (6, ['{"ranking": [5, 3]}', "Odgovor [1]."], 6, [5, 3]),
    (1, ['{"ranking": [2, 1]}', "Odgovor [1]."], 2, [2, 1]),  # never fewer than k
])
def test_answer(chat, monkeypatch, candidates, replies, requested, order):
    asked = []

    def search(conn, question, embedding, k, mode, documents):
        asked.append(k)
        return make_hits(k)

    monkeypatch.setattr(rag, "search", search)
    monkeypatch.setattr(llm, "embed_query", lambda conn, question: None)
    monkeypatch.setattr(rerank, "settings", replace(rerank.settings, rerank_candidates=candidates))
    chat.replies = list(replies)
    result = rag.answer(None, "Koliko traje odmor?", 2)
    assert asked == [requested]
    assert [s["chunk_id"] for s in result["sources"]] == order
    assert len(chat.calls) == len(replies)
    assert result["answered"]


@pytest.fixture
def run_evaluate(monkeypatch, tmp_path, capsys):
    """Runs scripts.evaluate on one question whose answer is the last of the retrieved passages."""
    def run(*flags):
        path = tmp_path / "q.jsonl"
        path.write_text(json.dumps({"question": "q", "expected": "passage 30"}), encoding="utf-8")
        monkeypatch.setattr(evaluate.db, "connect", lambda: nullcontext())
        monkeypatch.setattr(evaluate, "embed_query", lambda conn, question: None)
        monkeypatch.setattr(evaluate, "search", lambda conn, q, emb, k, mode, documents: make_hits(k))
        monkeypatch.setattr(evaluate, "settings", replace(evaluate.settings, rerank_candidates=0))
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
