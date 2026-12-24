import logging
from dataclasses import replace

import numpy as np
import psycopg
import pytest
from psycopg import conninfo

from app import db, llm

SCRATCH = "legal_rag_model_guard_test"
TEXT = "Clan 1. Ovim zakonom uredjuju se radni odnosi."


@pytest.mark.parametrize("recorded, matching, has_chunks", [
    (None, [], False),
    ("old", [], False),
    ("new", [], True),
    (None, ["new"], True),
])
def test_decision_accepts(recorded, matching, has_chunks):
    assert db.check_index_model(recorded, "new", matching, has_chunks) is None


@pytest.mark.parametrize("matching", [[], ["new", "old"]])
def test_decision_accepts_with_a_warning_when_unproven(matching):
    assert "'new'" in db.check_index_model(None, "new", matching, True)


@pytest.mark.parametrize("recorded, matching", [("old", []), (None, ["old"])])
def test_decision_refuses_another_model(recorded, matching):
    with pytest.raises(RuntimeError) as error:
        db.check_index_model(recorded, "new", matching, True)
    message = str(error.value)
    for part in ("'old'", "'new'", "DROP TABLE chunks, documents", "removes all indexed documents", "Azure"):
        assert part in message
    assert "down -v" not in message


@pytest.fixture
def scratch(database, monkeypatch):
    """An empty database of its own, so the session-wide test database is left alone."""
    url = db.settings.database_url
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {SCRATCH} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {SCRATCH}")
        monkeypatch.setattr(db, "settings", replace(
            db.settings, database_url=conninfo.make_conninfo(url, dbname=SCRATCH), embedding_model="old"))
        yield
        admin.execute(f"DROP DATABASE {SCRATCH} WITH (FORCE)")


def use_model(monkeypatch, model):
    monkeypatch.setattr(db, "settings", replace(db.settings, embedding_model=model))


def recorded_model():
    with db.connect() as conn:
        return conn.execute("SELECT model FROM index_model").fetchall()


def index_one_chunk(monkeypatch, cached_models=()):
    vector = np.ones(db.settings.embedding_dim, dtype=np.float32)
    with db.connect() as conn:
        document_id = conn.execute(
            "INSERT INTO documents (filename, file_hash) VALUES ('a.txt', 'a') RETURNING id").fetchone()[0]
        conn.execute(
            "INSERT INTO chunks (document_id, chunk_index, content, search_text, stems, embedding) "
            "VALUES (%s, 0, %s, %s, %s, %s)", (document_id, TEXT, TEXT, TEXT, vector))
        for model in cached_models:
            # The app's own key function, so the two hash formulas cannot drift apart unnoticed.
            monkeypatch.setattr(llm, "settings", replace(llm.settings, embedding_model=model))
            conn.execute("INSERT INTO embedding_cache (text_hash, model, embedding) VALUES (%s, %s, %s)",
                         (llm._cache_key(TEXT), model, vector))


def test_fresh_database_restart_mismatch_and_reset(scratch, monkeypatch):
    db.init_db()
    assert recorded_model() == [("old",)]
    index_one_chunk(monkeypatch)
    db.init_db()

    use_model(monkeypatch, "new")
    with pytest.raises(RuntimeError, match="'old'.*'new'"):
        db.init_db()
    assert recorded_model() == [("old",)]

    with db.connect() as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
        conn.execute("DROP TABLE chunks, documents")
    db.init_db()
    assert recorded_model() == [("new",)]


def test_emptied_index_takes_the_new_model(scratch, monkeypatch):
    db.init_db()
    index_one_chunk(monkeypatch)
    with db.connect() as conn:
        conn.execute("DELETE FROM documents")
    use_model(monkeypatch, "new")
    db.init_db()
    assert recorded_model() == [("new",)]


@pytest.mark.parametrize("cached, warns", [(["old"], False), (["old", "new"], True), ([], True)])
def test_legacy_database_is_recorded(scratch, monkeypatch, caplog, cached, warns):
    db.init_db()
    index_one_chunk(monkeypatch, cached)
    with db.connect() as conn:
        conn.execute("DROP TABLE index_model")
    with caplog.at_level(logging.WARNING):
        db.init_db()
    assert recorded_model() == [("old",)]
    assert bool(caplog.records) == warns


def test_legacy_database_with_evidence_for_another_model_is_refused(scratch, monkeypatch):
    db.init_db()
    index_one_chunk(monkeypatch, ["old"])
    with db.connect() as conn:
        conn.execute("DROP TABLE index_model")
    use_model(monkeypatch, "new")
    with pytest.raises(RuntimeError, match="'old'.*'new'"):
        db.init_db()
    assert recorded_model() == []
