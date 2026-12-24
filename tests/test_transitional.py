import sys

import numpy as np
import pytest

from app import db, llm
from app import search as search_module
from app.config import settings
from app.ingest import ingest_file
from app.rag import format_source
from app.search import MODES, Hit, search
from app.transitional import asks_about_transitional, transitional_start
from scripts import rechunk


def articles(*numbers, word="Član"):
    return [f"{word} {n}.\nTekst." for n in numbers]


LAW = [*range(1, 26), 1, 2, 3, 1, 2]  # 25 articles, then two amending laws


@pytest.mark.parametrize("contents, expected", [
    (["ZAKON", *articles(*LAW)], 26),
    (["ZAKON", *articles(*LAW, word="Čl.")], 26),
    (["ЗАКОН", *articles(*LAW, word="Члан")], 26),
    (["ЗАКОН", *articles(*LAW, word="ЧЛ.")], 26),
    ([*articles(*range(1, 26)), *articles(1, 2, word="Čl.")], 25),  # the amending law's headings differ
    (articles(*range(1, 21), 1), 20),
    (articles(*range(1, 26), 5, *range(26, 40)), None),  # an article quoted mid-law
    (articles(*range(1, 26), 5, *range(26, 40), 1), 40),  # the same, then a real restart
    (articles(*range(1, 26), *range(1, 41)), 25),  # an amending law longer than the law
    ([*articles(*range(1, 26)), "Član 25. (nastavak)\nTekst.", *articles(1), "Član 1. (nastavak)\nTekst."], 26),
    (articles(*range(1, 25), "24а", "24б", "24в", "24г", 25, word="Члан"), None),
    # Short documents, and contracts with annexes.
    ([], None),
    (["Tekst bez članova."], None),
    (articles(*range(1, 20), 1), None),
    (articles(*range(1, 16), *range(1, 9), *range(1, 6)), None),
    # Long contracts with an annex, known by the contract's title or by the annex's own.
    (["Na osnovu člana 30.\nZakona o radu zaključuju\nUGOVOR O RADU", *articles(*LAW)], None),
    (["На основу\nЗакона о раду\nКОЛЕКТИВНИ УГОВОР", *articles(*LAW, word="Чл.")], None),
    ([*articles(*range(1, 26)), "Član 25. (nastavak)\nANEKS br. 1", *articles(1, 2)], None),
    (["ZAKON O RADU\nUgovor o radu\nAneks ugovora", *articles(*LAW)], 26),
])
def test_transitional_start(contents, expected):
    assert transitional_start(contents) == expected


@pytest.mark.parametrize("question, expected", [
    ("Šta kažu prelazne i završne odredbe?", True),
    ("Шта пише у прелазним одредбама?", True),
    ("Рок из завршних одредаба закона", True),
    ("sta kazu ZAVRSNE ODREDBE", True),
    ("Koje su odredbe o završnom računu?", False),
    ("Koliko traje prelazni period?", False),
])
def test_asks_about_transitional(question, expected):
    assert asks_about_transitional(question) is expected


@pytest.fixture
def run(monkeypatch):
    """search() over an in-memory ranking of chunk ids; ids from 100 up are transitional."""
    def run(ranking, k, mode="vector", query="otkazni rok", contents={}):
        def retrieve(conn, query_or_embedding, k, documents=None):
            return [Hit(i, "zakon.pdf", None, i, contents.get(i, "tekst"), 1.0, i >= 100) for i in ranking[:k]]
        monkeypatch.setattr(search_module, "vector_search", retrieve)
        monkeypatch.setattr(search_module, "full_text_search", retrieve)
        monkeypatch.setattr(search_module, "article_lookup", lambda conn, query, k, documents=None: [
            h for h in retrieve(conn, query, None) if h.chunk_id in contents][:k])
        return [(h.chunk_id, h.transitional) for h in search(None, query, None, k, mode)]
    return run


@pytest.mark.parametrize("mode", MODES)
def test_transitional_chunks_rank_last(run, mode):
    ranking = [100, 1, 101, 2, 3]
    assert run(ranking, 5, mode) == [(1, False), (2, False), (3, False), (100, True), (101, True)]
    # Ordinary chunks further down take the places of transitional ones.
    assert run(ranking, 3, mode) == [(1, False), (2, False), (3, False)]
    assert run([*range(100, 200), 1, 2], 3, mode) == [(1, False), (2, False), (100, True)]
    assert run([100, 101], 1, mode) == [(100, True)]
    assert run(ranking, 3, mode, "Šta kažu prelazne odredbe?") == [(100, True), (1, False), (101, True)]


@pytest.mark.parametrize("mode", MODES)
def test_named_article_found_only_among_transitional_ones_keeps_a_place(run, mode):
    contents = {100: "Član 30.\nTekst."}
    assert run([100, 1, 2, 101, 3], 2, mode, "Šta propisuje član 30?", contents) == [(1, False), (100, True)]


def test_search_without_transitional_hits_queries_once(run, monkeypatch):
    calls = []
    ranked = search_module._ranked
    monkeypatch.setattr(search_module, "_ranked", lambda *args: calls.append(args) or ranked(*args))
    assert run([1, 2], 5) == [(1, False), (2, False)]
    assert len(calls) == 1


def test_source_label():
    assert format_source(Hit(1, "zakon.pdf", 54, 1, "", 1.0, True)) == "zakon.pdf, page 54, transitional"
    assert format_source(Hit(1, "zakon.pdf", 54, 1, "", 1.0)) == "zakon.pdf, page 54"


@pytest.fixture
def indexed(database, monkeypatch, tmp_path):
    """A connection and the ids of a law with transitional articles and a contract without them."""
    monkeypatch.setattr(llm, "embed_texts", lambda conn, texts: (
        [np.full(settings.embedding_dim, 0.1, dtype=np.float32) for _ in texts], llm.EmbeddingStats()))
    ids = []
    with db.connect() as conn:
        for name, numbers in (("prelazni_zakon.txt", LAW), ("prelazni_ugovor.txt", range(1, 6))):
            path = tmp_path / name
            path.write_text("\n\n".join(articles(*numbers)), encoding="utf-8")
            ids.append(ingest_file(conn, path)["document_id"])
        yield conn, ids
        conn.execute("DELETE FROM documents WHERE id = ANY(%s)", (ids,))


def stored(conn, ids):
    rows = dict(conn.execute("SELECT id, transitional_from FROM documents WHERE id = ANY(%s)", (ids,)).fetchall())
    return [rows[i] for i in ids]


def test_ingest_and_backfill_store_where_transitional_articles_start(indexed):
    conn, ids = indexed
    assert stored(conn, ids) == [25, 5]  # 5 is the chunk count: no transitional articles
    conn.execute("ALTER TABLE documents DROP COLUMN transitional_from")  # a database from before this column
    db.init_db()
    assert stored(conn, ids) == [25, 5]
    conn.execute("UPDATE documents SET transitional_from = 7 WHERE id = %s", (ids[0],))
    db.init_db()  # only NULL rows are computed
    assert stored(conn, ids) == [7, 5]


def test_rechunk_updates_the_start(indexed, monkeypatch):
    conn, ids = indexed
    # Article 1 stored as two chunks, as an older chunker might have: rechunking joins them again.
    conn.execute("UPDATE chunks SET chunk_index = chunk_index + 1 WHERE document_id = %s AND chunk_index > 0", (ids[0],))
    conn.execute("INSERT INTO chunks (document_id, chunk_index, content, search_text, stems, embedding) SELECT document_id, 1, "
                 "'Član 1. (nastavak)' || chr(10) || 'Još.', '', '', embedding FROM chunks WHERE document_id = %s AND chunk_index = 0", (ids[0],))
    conn.execute("UPDATE documents SET transitional_from = 26 WHERE id = %s", (ids[0],))
    monkeypatch.setattr(sys, "argv", ["rechunk", "prelazni_zakon.txt"])
    rechunk.main()
    assert stored(conn, ids) == [25, 5]


@pytest.mark.parametrize("mode", MODES)
def test_search_marks_transitional_chunks(indexed, mode):
    conn, [law, contract] = indexed
    embedding = np.full(settings.embedding_dim, 0.1, dtype=np.float32)
    flags = [h.transitional for h in search(conn, "tekst", embedding, 30, mode, [law])]
    assert flags == [False] * 25 + [True] * 5
    assert not any(h.transitional for h in search(conn, "tekst", embedding, 25, mode, [law]))
