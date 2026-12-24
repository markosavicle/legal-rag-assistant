import hashlib
import logging

import psycopg
from pgvector.psycopg import register_vector

from app.chunking import rebuild_text, text_hash
from app.config import settings
from app.stemmer import stem_text
from app.transitional import backfill_transitional_start

log = logging.getLogger("uvicorn.error")

RESET_COMMAND = 'docker compose exec db psql -U rag -d rag -c "DROP TABLE chunks, documents"'
# How many chunks are looked up in the cache to work out which model embedded an unrecorded index.
MODEL_SAMPLE_SIZE = 20

# One row: the embedding model behind the indexed chunks. Separate from SCHEMA because it is checked first.
INDEX_MODEL_TABLE = """
CREATE TABLE IF NOT EXISTS index_model (
    id     BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (id),
    model  TEXT NOT NULL
)
"""

# pgvector's HNSW index supports at most 2000 dimensions; above that (the default 3072) there is no
# vector index and search is exact, which is fast enough for thousands of chunks.
# shortcut: exact scan, move to a halfvec(3072) expression index (4000 max) when search gets slow.
HNSW_MAX_DIM = 2000

# Postgres ships no Serbian stemmer, so words are stemmed in Python (app/stemmer.py) and stored in
# `stems`; the full-text index uses the 'simple' config on those stems.
SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          SERIAL PRIMARY KEY,
    filename    TEXT NOT NULL,
    file_hash   TEXT NOT NULL UNIQUE,       -- SHA-256 of the file, so the same file isn't indexed twice
    text_hash   TEXT,                       -- SHA-256 of the normalised text (app/chunking.text_hash)
    transitional_from INT,                  -- chunk_index where amending laws' articles start (app/transitional.py)
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    page         INT,
    content      TEXT NOT NULL,              -- original text, shown to users and the LLM
    search_text  TEXT NOT NULL,              -- Latin-script copy used for embeddings and article lookup
    stems        TEXT NOT NULL,              -- stemmed search_text, for keyword search
    embedding    vector({settings.embedding_dim}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', stems)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);

-- Re-ingesting the same text never pays for the same embedding twice.
CREATE TABLE IF NOT EXISTS embedding_cache (
    text_hash  TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    embedding  vector({settings.embedding_dim}) NOT NULL
);

-- Outbound webhooks (app/webhooks.py): who to tell about which events, and every delivery attempt.
CREATE TABLE IF NOT EXISTS webhook_subscriptions (
    id          SERIAL PRIMARY KEY,
    url         TEXT NOT NULL,
    events      TEXT[] NOT NULL,
    secret      TEXT NOT NULL,              -- HMAC-SHA256 key for X-Legal-RAG-Signature
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id               UUID PRIMARY KEY,          -- sent as X-Legal-RAG-Delivery
    subscription_id  INT NOT NULL REFERENCES webhook_subscriptions(id) ON DELETE CASCADE,
    event            TEXT NOT NULL,
    payload          JSONB NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',   -- pending, delivered, failed
    attempts         INT NOT NULL DEFAULT 0,
    response_code    INT,
    error            TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS webhook_deliveries_subscription_idx ON webhook_deliveries (subscription_id, created_at);
"""

HNSW_INDEX = "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)"


def _existing_dim(conn) -> int | None:
    row = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
    ).fetchone()
    return int(row[0].removeprefix("vector(").rstrip(")")) if row else None


# Columns added after the first version; an older database must be reset to get them.
REQUIRED_COLUMNS = [("documents", "file_hash"), ("chunks", "search_text")]


def _missing_columns(conn) -> list[str]:
    missing = []
    for table, column in REQUIRED_COLUMNS:
        exists_table = conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0]
        if exists_table and not _has_column(conn, table, column):
            missing.append(f"{table}.{column}")
    return missing


def _has_column(conn, table: str, column: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass(%s) AND attname = %s", (table, column)
    ).fetchone() is not None


def _add_stems(conn) -> None:
    """Migration: stem existing chunks in place and rebuild the keyword index from the stems.

    Embeddings are untouched, so this costs no API calls and needs no re-upload.
    """
    if conn.execute("SELECT to_regclass('chunks')").fetchone()[0] is None or _has_column(conn, "chunks", "stems"):
        return
    with conn.transaction():
        conn.execute("ALTER TABLE chunks ADD COLUMN stems TEXT")
        rows = conn.execute("SELECT id, search_text FROM chunks").fetchall()
        with conn.cursor() as cur:
            cur.executemany("UPDATE chunks SET stems = %s WHERE id = %s", [(stem_text(text), id_) for id_, text in rows])
        conn.execute("ALTER TABLE chunks ALTER COLUMN stems SET NOT NULL")
        conn.execute("DROP INDEX IF EXISTS chunks_tsv_idx")
        conn.execute("ALTER TABLE chunks DROP COLUMN tsv")
        conn.execute("ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', stems)) STORED")


def _add_text_hash(conn) -> None:
    """Migration: add documents.text_hash and fill it for existing rows from their stored chunks,
    which rebuild the document text exactly. No original files or API calls needed.

    shortcut: the index is not UNIQUE, because a database may already hold duplicates (scripts/preflight_check.py
    lists them) and two simultaneous uploads of one text can both pass the check; make it UNIQUE once duplicates are gone.
    """
    conn.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS text_hash TEXT")
    for (document_id,) in conn.execute("SELECT id FROM documents WHERE text_hash IS NULL").fetchall():
        chunks = conn.execute(
            "SELECT page, content FROM chunks WHERE document_id = %s ORDER BY chunk_index", (document_id,)
        ).fetchall()
        text, _, _ = rebuild_text(chunks)
        conn.execute("UPDATE documents SET text_hash = %s WHERE id = %s", (text_hash(text), document_id))
    conn.execute("CREATE INDEX IF NOT EXISTS documents_text_hash_idx ON documents (text_hash)")


def check_index_model(recorded: str | None, configured: str, matching: list[str], has_chunks: bool) -> str | None:
    """Raise if the indexed chunks came from another model than `configured`, else return a warning or None.

    `matching` (only used without a record) lists the models whose cache entries cover the sampled chunks.
    """
    if not has_chunks or recorded == configured:
        return None
    if recorded is None:
        if not matching:
            return (f"Cannot tell which model embedded the indexed documents; assuming EMBEDDING_MODEL "
                    f"'{configured}'. If that is wrong, search results will be meaningless.")
        if configured in matching:
            if len(matching) == 1:
                return None
            return (f"The embedding cache covers the indexed documents for several models ({', '.join(matching)}), "
                    f"so it cannot prove which one made the stored vectors; assuming EMBEDDING_MODEL '{configured}'.")
        recorded = "' or '".join(matching)
    raise RuntimeError(
        f"The indexed documents were embedded with '{recorded}' but EMBEDDING_MODEL is '{configured}'. "
        "Vectors from different models cannot be compared (renaming an Azure deployment also triggers this check). "
        f"Either set EMBEDDING_MODEL back to '{recorded}', or reset the index with `{RESET_COMMAND}` and "
        "re-upload your documents. The reset removes all indexed documents."
    )


def _matching_models(conn) -> list[str]:
    """Models whose cache key (app/llm._cache_key) for a sampled chunk is in embedding_cache."""
    if conn.execute("SELECT to_regclass('embedding_cache')").fetchone()[0] is None:
        return []
    texts = [t for (t,) in conn.execute(
        "SELECT search_text FROM chunks ORDER BY id LIMIT %s", (MODEL_SAMPLE_SIZE,)).fetchall()]
    models = {m for (m,) in conn.execute("SELECT DISTINCT model FROM embedding_cache").fetchall()}
    matching = []
    for model in sorted(models | {settings.embedding_model}):
        keys = [hashlib.sha256(f"{model}\n{t}".encode("utf-8")).hexdigest() for t in texts]
        if conn.execute("SELECT 1 FROM embedding_cache WHERE text_hash = ANY(%s) LIMIT 1", (keys,)).fetchone():
            matching.append(model)
    return matching


def _guard_embedding_model(conn) -> None:
    conn.execute(INDEX_MODEL_TABLE)
    row = conn.execute("SELECT model FROM index_model").fetchone()
    recorded = row[0] if row else None
    has_chunks = (conn.execute("SELECT to_regclass('chunks')").fetchone()[0] is not None
                  and conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None)
    matching = _matching_models(conn) if has_chunks and recorded is None else []
    warning = check_index_model(recorded, settings.embedding_model, matching, has_chunks)
    if warning:
        log.warning(warning)
    conn.execute(
        "INSERT INTO index_model (model) VALUES (%s) ON CONFLICT (id) DO UPDATE SET model = EXCLUDED.model",
        (settings.embedding_model,),
    )


def init_db() -> None:
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        missing = _missing_columns(conn)
        if missing:
            raise RuntimeError(
                f"The database schema is out of date (missing {', '.join(missing)}). Reset it with "
                f"`{RESET_COMMAND}` "
                "(cached embeddings are kept) and re-upload your documents."
            )
        existing = _existing_dim(conn)
        if existing is not None and existing != settings.embedding_dim:
            raise RuntimeError(
                f"The database stores {existing}-dimensional embeddings but EMBEDDING_DIM is "
                f"{settings.embedding_dim}. Check that EMBEDDING_MODEL and EMBEDDING_DIM match the database "
                "(is .env loaded?). Only to switch models on purpose: back up, run `docker compose down -v` "
                "(this deletes all documents) and re-upload."
            )
        _guard_embedding_model(conn)
        _add_stems(conn)
        conn.execute(SCHEMA)
        _add_text_hash(conn)
        conn.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS transitional_from INT")
        backfill_transitional_start(conn)
        if settings.embedding_dim <= HNSW_MAX_DIM:
            conn.execute(HNSW_INDEX)


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    register_vector(conn)
    return conn
