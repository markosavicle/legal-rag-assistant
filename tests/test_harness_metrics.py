import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app.search import Hit
from scripts import harness
from scripts.harness import (
    answer_counts, answer_ratios, build_metrics, build_report, claim_checks, grade, retrieval_metrics,
)

SOURCES = [
    {"n": 1, "source": "zakon.pdf, page 7", "chunk_id": 1, "text": "Godišnji odmor je najmanje 20 radnih dana."},
    {"n": 2, "source": "zakon.pdf", "chunk_id": 2, "text": "Otkazni rok je pet radnih dana."},
]
CASE = {"id": "a", "category": "factual", "question": "Koliko?", "expected": ["20 radnih dana"], "answer": "20"}
UNANSWERABLE = {"id": "u", "category": "out_of_scope", "question": "Koliko?", "answer": None}
META = {"mode": "vector", "k": 5, "model": "m", "judge": "j"}
NAMES = ["figure_citation_validity", "judge_faithfulness", "abstention_recall", "abstention_precision",
         "false_abstention_rate", "abstention_accuracy"]


@pytest.mark.parametrize("answer, expected", [
    ("Odmor je 20 dana [1]. Rok je 5 dana [1][2].", (2, 2)),
    ("Odmor je 20 dana, a rok 5 dana [1, 2].", (1, 1)),
    ("1. Odmor je 20 dana [1].\n2) Rok je 5 dana [2].", (2, 2)),  # list markers are not figures
    ("Na strani 7 piše 20 dana [1].", (1, 1)),  # figure from the passage label
    ("Odmor je 20 dana [1][7].", (0, 1)),  # invented citation number
    ("Rok je 5 dana [1]. Odmor je 20 dana [1].", (1, 2)),  # 5 is only in the uncited passage
    ("Odmor je 20 dana [1]. Rok je 9 dana.", (1, 2)),  # uncited claim with a figure
    ("Poslodavac sme da otpusti radnika.", (0, 1)),  # an answer with no citation at all
    ("Odmor je 20 dana [1]. Proverite ugovor.", (1, 2)),
    ("Odmor je 20 dana [1]. Poslodavac sme da otpusti radnika bez razloga. Rok je 5 dana [2].", (2, 3)),
    ("Poslodavac sme da otpusti radnika bez razloga. Rok je 5 dana [2].", (1, 2)),
    ("Prema zakonu:\n- odmor je 20 dana [1].\nAdresa nije navedena.", (1, 1)),  # lead-in, missing-info
    ("Zakon [1] to propisuje.", (1, 1)),  # lower-case continuation
    ("30. juna ističe rok [1].", (0, 1)),  # a date, not a list marker
    ("1. januara ističe rok [1].", (0, 1)),
    ("1. јануара истиче рок [1].", (0, 1)),
    ("30. dana ističe rok [1].", (0, 1)),
    ("1. Odmor je 20 dana [1].\n  1. Rok je 5 dana [2].\n2. Odmor je 20 dana [1].", (3, 3)),
    ("Poslodavac sme da otpusti trudnicu [1].", (1, 1)),  # documented limit: wording is not checked
    ("", (0, 0)),
])
def test_claim_checks(answer, expected):
    result = claim_checks("Koliko?", answer, SOURCES)
    assert (result["supported"], result["total"]) == expected


def test_claim_figures_may_come_from_the_question():
    assert claim_checks("Posle 3 godine?", "Posle 3 godine 20 dana [1].", SOURCES)["supported"] == 1


def test_recall_at_each_cutoff_for_any_and_all():
    row = {"ranks": [2, 5], "rr": 0.5}
    assert retrieval_metrics([row]) == {"recall@1": 0.0, "recall@3": 0.5, "recall@5": 1.0, "mrr": 0.5}
    assert retrieval_metrics([{**row, "match": "any"}])["recall@3"] == 1.0
    assert retrieval_metrics([{"ranks": [1, None], "rr": 1.0}, {"ranks": [None], "rr": 0.0}]) == {
        "recall@1": 0.25, "recall@3": 0.25, "recall@5": 0.25, "mrr": 0.5}
    assert set(retrieval_metrics([]).values()) == {None}


def row(expected: bool, abstained: bool, grounded: bool = True, **extra) -> dict:
    extra.setdefault("answer", "Nisam pronašao odgovor u dokumentima." if abstained else "20 [1].")
    return {"answer_expected": expected, "rules": {"abstained": abstained}, "judge": {"grounded": grounded}, **extra}


def test_answer_metrics_by_hand():
    results = [
        row(True, False, claims={"supported": 1, "total": 2}),
        row(True, False, False, claims={"supported": 2, "total": 2}),
        row(True, False),  # saved without claims
        row(True, True, claims={"supported": 0, "total": 1}),  # abstention with citations: no claims counted
        row(False, True, False),
        row(False, True),
        row(False, False, claims={"supported": 0, "total": 1}),
    ]
    assert answer_ratios(answer_counts(results)) == dict(zip(NAMES, [
        (3, 5), (3, 4), (2, 3), (2, 3), (1, 4), (5, 7)]))
    assert answer_counts(results)["answers_without_claims"] == 1


def test_empty_denominators_are_null_and_dashes():
    assert build_metrics(META, 0, {}, [])["answers"] == dict.fromkeys(NAMES)
    # Only an answered, answerable case without claim counts: nothing unanswerable, no abstentions.
    result = {**grade(CASE, response("20 dana [1]."), None, VERDICT)}
    del result["claims"]
    answers = build_metrics(META, 1, {}, [result])["answers"]
    assert [name for name in NAMES if answers[name] is None] == [
        "figure_citation_validity", "abstention_recall", "abstention_precision"]
    report = build_report([result], {"keyword": []}, META)
    assert "(wording not checked) | -, 1 answers without claim counts skipped |" in report and "| keyword | - | - | - | - | - |" in report
    assert "abstention_recall: unanswerable cases that abstain | - |" in report


VERDICT = {"correct": True, "grounded": True, "reason": ""}


def response(answer: str) -> dict:
    # answered=False, as the API says of an uncited answer too: it must not count as an abstention.
    return {"answer": answer, "answered": False, "sources": SOURCES, "latency_ms": 1, "usage": {}}


def test_uncited_answer_is_not_an_abstention():
    result = grade(UNANSWERABLE, response("Odmor je 99 dana."), None, VERDICT)
    assert result["claims"] == {"supported": 0, "total": 1}
    assert answer_counts([result])["abstentions"] == 0


def test_partial_answer_with_facts_is_still_checked():
    partial = grade(CASE, response("Odmor je 99 dana [1]. Adresa nije navedena."), None, {**VERDICT, "grounded": False})
    pure = grade(UNANSWERABLE, response("Nisam pronašao odgovor u dokumentima [1]."), None, VERDICT)
    counts = answer_counts([partial, pure])
    assert answer_ratios(counts)["figure_citation_validity"] == (0, 1)
    assert answer_ratios(counts)["judge_faithfulness"] == (0, 1)
    assert counts["partial_abstentions"] == 1


@pytest.mark.parametrize("k", ["3", "5", "20"])
def test_recall_does_not_depend_on_k(run, monkeypatch, k):
    hits = harness.search(None, "", [], 5, "vector", None)
    # Like hybrid's candidate pool: any depth but 5 ranks differently.
    monkeypatch.setattr(harness, "search", lambda conn, q, e, depth, mode, scope: hits if depth == 5 else hits[::-1])
    assert run("--retrieval-only", "--k", k)["retrieval"]["hybrid"]["recall@3"] == 0.0


@pytest.fixture
def run(tmp_path, monkeypatch):
    """main() with the database, search and models replaced; the expected passage is at rank 4."""
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(map(json.dumps, [CASE, UNANSWERABLE])), encoding="utf-8")
    text = SOURCES[0]["text"]
    hits = [Hit(chunk_id=n, filename="zakon.pdf", page=1, chunk_index=n, content=text if n == 4 else "-", score=0.0)
            for n in range(1, 6)]

    class Conn:
        def execute(self, sql, params=None):
            return SimpleNamespace(fetchall=lambda: [(text,)]) if params else iter([(1, "zakon.pdf")])

    monkeypatch.setattr(harness.db, "connect", lambda: nullcontext(Conn()))
    monkeypatch.setattr(harness.llm, "embed_query", lambda conn, question: [0.0])
    monkeypatch.setattr(harness, "search", lambda conn, question, embedding, k, mode, scope: hits[:k])
    monkeypatch.setattr(harness.rag, "answer", lambda *_: response("Odmor je 20 dana [1]."))
    monkeypatch.setattr(harness, "judge", lambda *_: VERDICT)

    def main(*flags: str) -> dict:
        monkeypatch.setattr(sys, "argv", ["harness", str(cases), *flags, "--out", str(tmp_path / "out")])
        harness.main()
        return json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))

    main.out = tmp_path / "out"
    return main


def test_metrics_json_shape(run):
    metrics = run("--k", "5")
    assert set(metrics) == {"cases", "mode", "k", "model", "judge", "retrieval", "answers", "counts"}
    assert metrics["cases"] == 2 and list(metrics["answers"]) == NAMES
    assert set(metrics["retrieval"]["vector"]) == {"recall@1", "recall@3", "recall@5", "mrr"}
    assert (run.out / "report.md").exists()


def test_retrieval_only_writes_metrics_without_answers(run):
    metrics = run("--retrieval-only", "--k", "3")
    assert set(metrics) == {"cases", "mode", "k", "retrieval"}
    # MRR is at --k, recall at its own depth.
    assert metrics["retrieval"]["vector"] == {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 1.0, "mrr": 0.0}


@pytest.mark.parametrize("flag", ["--resume", "--regrade"])
def test_results_saved_without_claims(run, flag):
    run()
    path = run.out / "results.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for result in saved:
        del result["claims"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    metrics = run(flag)
    assert metrics["answers"]["figure_citation_validity"] is None
    assert metrics["answers"]["false_abstention_rate"] == 0.0
