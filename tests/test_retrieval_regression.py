"""Retrieval regression on the fictional corpus in eval/regression/: no API keys needed.

Embeddings are a hashed bag of stems, so the numbers guard the search code, not a real model's quality.
"""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from app import db, llm
from app.chunking import chunk_document
from app.config import settings
from app.ingest import ingest_file
from app.search import MODES, search
from app.stemmer import stem_text
from app.text import for_search
from scripts.evaluate import comparable
from scripts.harness import load_cases, retrieval_scores, scope_ids, validate_cases

CORPUS = Path(__file__).resolve().parent.parent / "eval" / "regression"
FILES = ("zakon_primer.txt", "ugovor_primer.txt", "pravilnik_primer.txt")
CASES = load_cases(CORPUS / "cases.jsonl")
K = 5

KNOWN_GAPS = {
    "rg-18": "the 'čl. N' abbreviation is not recognised as an article reference",
    "rg-19": "only the first of several article numbers is looked up",
    "rg-20": "only the first of several article numbers is looked up",
}
SCORED = [c for c in CASES if c.get("expected") and c["id"] not in KNOWN_GAPS]
# Measured 1.0; keyword drops to 0.94 in the full suite, where tied ts_rank scores come back in another order.
MIN_RECALL = {"vector": 0.95, "keyword": 0.89, "hybrid": 0.94}


def test_cases_are_valid():
    assert validate_cases(CASES) == []


@pytest.mark.parametrize("case", [c for c in CASES if c.get("expected")], ids=lambda c: c["id"])
def test_expected_phrases_are_present_and_specific(case):
    chunks = [
        comparable(chunk.text)
        for name in case.get("documents", FILES)
        for chunk in chunk_document((CORPUS / name).read_text(encoding="utf-8"),
                                    settings.chunk_size, settings.chunk_overlap)
    ]
    for phrase in case["expected"]:
        found = sum(comparable(phrase) in text for text in chunks)
        assert 1 <= found <= 2, f"{phrase!r} is in {found} chunks"


def fake_embed_texts(conn, texts):
    vectors = []
    for text in texts:
        vector = np.zeros(settings.embedding_dim, dtype=np.float32)
        for word in stem_text(for_search(text).lower()).split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:8], "big") % len(vector)] += 1
        if not vector.any():
            vector[0] = 1  # cosine distance is undefined for a zero vector
        vectors.append(vector / np.linalg.norm(vector))
    return vectors, llm.EmbeddingStats(computed=len(texts))


@pytest.fixture(scope="module")
def indexed(database):
    with pytest.MonkeyPatch.context() as mp, db.connect() as conn:
        mp.setattr(llm, "embed_texts", fake_embed_texts)
        ids = {}
        try:
            for name in FILES:
                ids[name] = ingest_file(conn, CORPUS / name)["document_id"]
            yield conn, ids
        finally:
            conn.execute("DELETE FROM documents WHERE id = ANY(%s)", (list(ids.values()),))


def score(indexed, case, mode):
    conn, ids = indexed
    # Never search everything: other tests keep their documents in the same database.
    scope = scope_ids(case, ids) or list(ids.values())
    hits = search(conn, case["question"], llm.embed_query(conn, case["question"]), K, mode, scope)
    return retrieval_scores(case, hits)


@pytest.mark.parametrize("mode", MODES)
def test_mean_recall(indexed, mode):
    scores = {c["id"]: score(indexed, c, mode) for c in SCORED}
    recall = sum(s["recall"] for s in scores.values()) / len(scores)
    mrr = sum(s["rr"] for s in scores.values()) / len(scores)
    missed = [id_ for id_, s in scores.items() if not s["hit"]]
    summary = f"{mode}: recall@{K}={recall:.3f} mrr={mrr:.3f} missed={missed}"
    print(summary)
    assert recall >= MIN_RECALL[mode], summary


@pytest.mark.parametrize("mode", ("vector", "keyword"))
@pytest.mark.parametrize("case", [c for c in SCORED if "član" in for_search(c["question"]).lower()
                                  and any(ch.isdigit() for ch in c["question"])], ids=lambda c: c["id"])
def test_article_lookup(indexed, case, mode):
    scores = score(indexed, case, mode)
    assert scores["hit"], f"{case['question']} ({mode}): ranks={scores['ranks']}"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", [
    pytest.param(c, id=c["id"], marks=pytest.mark.xfail(strict=False, reason=KNOWN_GAPS[c["id"]]))
    for c in CASES if c["id"] in KNOWN_GAPS
])
def test_known_gap(indexed, case, mode):
    scores = score(indexed, case, mode)
    assert scores["recall"] == 1, f"{mode}: ranks={scores['ranks']}"
