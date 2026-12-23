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
from app.search import MODES, article_lookup, article_numbers, full_text_search, search
from app.stemmer import stem_text
from app.text import for_search
from scripts.evaluate import comparable
from scripts.harness import load_cases, retrieval_scores, scope_ids, validate_cases

CORPUS = Path(__file__).resolve().parent.parent / "eval" / "regression"
FILES = ("zakon_primer.txt", "ugovor_primer.txt", "pravilnik_primer.txt")
CASES = load_cases(CORPUS / "cases.jsonl")
K = 5

SCORED = [c for c in CASES if c.get("expected")]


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
    missed = [id_ for id_, s in scores.items() if s["recall"] < 1]
    summary = f"{mode}: recall@{K}={recall:.3f} mrr={mrr:.3f} missed={missed}"
    print(summary)
    assert not missed, summary


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", [c for c in SCORED if article_numbers(c["question"])], ids=lambda c: c["id"])
def test_article_lookup(indexed, case, mode):
    ranks = score(indexed, case, mode)["ranks"]
    # A hit in the top k is not enough: similarity alone finds these articles too, only lower.
    assert ranks[0] == 1, f"{case['question']} ({mode}): ranks={ranks}"


@pytest.mark.parametrize("number, phrase", [(1, "teritoriji Dubrave"), (2, "16 godina"), (3, "pisanom obliku")])
def test_article_lookup_skips_transitional_articles(indexed, number, phrase):
    conn, ids = indexed
    hits = article_lookup(conn, f"Šta propisuje član {number}?", K, [ids["zakon_primer.txt"]])
    assert len(hits) == 1 and phrase in hits[0].content


@pytest.mark.parametrize("heading", ["Čl. 7", "ČLAN 7", "Чл. 7", "ЧЛАН 7", "Član 7. Naslov"])
def test_article_lookup_finds_every_heading_form(database, heading):
    with db.connect() as conn, conn.transaction(force_rollback=True):
        document_id = conn.execute(
            "INSERT INTO documents (filename, file_hash) VALUES ('forms.txt', 'forms') RETURNING id").fetchone()[0]
        embedding = fake_embed_texts(conn, ["porez"])[0][0]
        for i, content in enumerate([f"{heading}\nTekst.", "Član 71\nTekst."]):
            conn.execute("INSERT INTO chunks (document_id, chunk_index, content, search_text, stems, embedding) "
                         "VALUES (%s, %s, %s, %s, '', %s)", (document_id, i, content, for_search(content), embedding))
        hits = article_lookup(conn, "Šta propisuje član 7?", K, [document_id])
    assert [h.content for h in hits] == [f"{heading}\nTekst."]


def test_tied_keyword_scores_are_ordered_by_id(database):
    with db.connect() as conn, conn.transaction(force_rollback=True):
        document_id = conn.execute(
            "INSERT INTO documents (filename, file_hash) VALUES ('ties.txt', 'ties') RETURNING id").fetchone()[0]
        embedding = fake_embed_texts(conn, ["porez"])[0][0]
        for chunk_id in (1_000_003, 1_000_001, 1_000_002):
            conn.execute("INSERT INTO chunks (id, document_id, chunk_index, content, search_text, stems, embedding) "
                         "VALUES (%s, %s, 0, 'porez', 'porez', 'porez', %s)", (chunk_id, document_id, embedding))
        hits = full_text_search(conn, "porez", K, [document_id])
    assert [h.chunk_id for h in hits] == [1_000_001, 1_000_002, 1_000_003]
