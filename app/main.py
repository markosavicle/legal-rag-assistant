import secrets
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import openai
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import compliance, db, rag, webhooks
from app.config import settings
from pypdf.errors import PdfReadError

from app.ingest import SUPPORTED, DuplicateDocumentError, ingest_file
from app.llm import embed_query, is_daily_quota, provider_name
from app.search import search

Mode = Literal["vector", "keyword", "hybrid"]

STATIC_DIR = Path(__file__).parent / "static"

MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024
# Room for the multipart boundaries and part headers around the file.
MULTIPART_OVERHEAD_BYTES = 64 * 1024
UPLOAD_TOO_LARGE = f"File too large: the limit is {settings.max_upload_mb} MB"


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    webhooks.resume_pending()
    yield


# The page itself and the health check stay open, so the UI can load and monitors can probe.
OPEN_PATHS = {"/", "/health"}


def require_api_key(request: Request, x_api_key: str | None = Header(None)) -> None:
    if not settings.api_key or request.url.path in OPEN_PATHS:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(401, "Missing or wrong API key (send it in the X-API-Key header)")


class UploadLimitMiddleware:
    """Stop an oversized body while it arrives: FastAPI stores the whole body before the endpoint runs.

    Applies to every route: matching the upload path would miss a root_path prefix or a second upload route.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            return await JSONResponse({"detail": UPLOAD_TOO_LARGE}, 413)(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                # FastAPI re-raises an HTTPException from body parsing; any other exception would become a 400.
                raise HTTPException(413, UPLOAD_TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)


app = FastAPI(title="Legal RAG Assistant", lifespan=lifespan, dependencies=[Depends(require_api_key)])
app.add_middleware(UploadLimitMiddleware)
app.include_router(webhooks.router)


@app.exception_handler(openai.APIError)
def ai_provider_error(_: Request, exc: openai.APIError):
    # Surface provider problems (bad key, rate limit, unknown model) instead of a bare 500.
    status = getattr(exc, "status_code", None) or 502
    if is_daily_quota(exc):
        detail = (f"The free daily quota for this model is used up (it resets within a day). "
                  f"Set CHAT_MODEL in .env to another model, e.g. a '-lite' one, and restart. Details: {exc.message}")
    else:
        detail = f"AI provider error ({status}): {exc.message}"
    return JSONResponse(status_code=502, content={"detail": detail})


@app.get("/", include_in_schema=False)
def web_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/info")
def info():
    return {
        "provider": provider_name(),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "top_k": settings.top_k,
        "supported_files": sorted(SUPPORTED),
    }


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    k: int = Field(default=settings.top_k, ge=1, le=20)
    # Semantic search scored best on eval/questions.jsonl (see README), so it is the default.
    mode: Mode = "vector"
    # Limit the question to these documents, e.g. one of two contracts. None or empty = all documents.
    documents: list[int] | None = None


@app.get("/health")
def health():
    with db.connect() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok"}


@app.post("/documents", status_code=201)
def upload_document(file: UploadFile):
    """Index a file. `pages_without_text` lists PDF pages with no extractable text (usually scans): they are not searchable."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED)}")
    if (file.size or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, UPLOAD_TOO_LARGE)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        try:
            with db.connect() as conn:
                result = ingest_file(conn, path, file.filename)
                webhooks.emit(conn, "document.indexed", {
                    "document_id": result["document_id"], "filename": result["filename"],
                    "chunk_count": result["chunks"], "language_script": result["language_script"],
                    "pages_without_text": result["pages_without_text"],
                })
                return result
        except DuplicateDocumentError as e:
            raise HTTPException(409, str(e))
        except (ValueError, PdfReadError) as e:
            raise HTTPException(422, f"Could not read {file.filename}: {e}")


@app.get("/documents")
def list_documents():
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT d.id, d.filename, d.created_at, count(c.id) FROM documents d "
            "LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.id ORDER BY d.id"
        ).fetchall()
    return [{"id": r[0], "filename": r[1], "created_at": r[2], "chunks": r[3]} for r in rows]


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int):
    with db.connect() as conn:
        row = conn.execute("DELETE FROM documents WHERE id = %s RETURNING filename", (document_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Document not found")
        webhooks.emit(conn, "document.deleted", {"document_id": document_id, "filename": row[0]})


@app.post("/documents/{document_id}/audit")
def audit_document(document_id: int):
    """Extract the contract's key terms with the LLM and check them against the Labour Law.

    `truncated` is true when the contract was too long to send whole: a "missing field" may be in the unread part.
    """
    with db.connect() as conn:
        try:
            result = compliance.audit(conn, document_id)
        except ValueError as e:
            raise HTTPException(502, str(e))
    if result is None:
        raise HTTPException(404, "Document not found")
    return result


@app.get("/search")
def search_chunks(
    q: str = Query(min_length=2),
    k: int = Query(settings.top_k, ge=1, le=50),
    mode: Mode = "vector",
    documents: list[int] | None = Query(None, description="Document ids to search (repeat the parameter); all if omitted"),
):
    with db.connect() as conn:
        query_embedding = embed_query(conn, q) if mode != "keyword" else None
        return search(conn, q, query_embedding, k, mode, documents)


@app.post("/ask")
def ask(request: AskRequest):
    with db.connect() as conn:
        result = rag.answer(conn, request.question, request.k, request.mode, request.documents or None)
        if not result["answered"]:
            # Lets n8n route unanswered questions to a person without polling.
            webhooks.emit(conn, "answer.flagged", {
                "question": request.question, "answer": result["answer"], "documents": request.documents or [],
                "mode": request.mode,
                "sources": [{k: s[k] for k in ("n", "source", "score", "text")} for s in result["sources"]],
            })
        return result
