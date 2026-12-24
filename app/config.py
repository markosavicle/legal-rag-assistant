import os
from dataclasses import dataclass, field


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _positive_int(name: str, default: str) -> int:
    value = _env(name, default)
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return number


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag"))

    # Plain OpenAI is used unless an Azure OpenAI endpoint is configured.
    # OPENAI_BASE_URL points the same client at any OpenAI-compatible API (Gemini, Ollama, ...).
    openai_api_key: str | None = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_base_url: str | None = field(default_factory=lambda: _env("OPENAI_BASE_URL"))
    azure_endpoint: str | None = field(default_factory=lambda: _env("AZURE_OPENAI_ENDPOINT"))
    azure_api_key: str | None = field(default_factory=lambda: _env("AZURE_OPENAI_API_KEY"))
    azure_api_version: str = field(default_factory=lambda: _env("AZURE_OPENAI_API_VERSION", "2024-10-21"))

    # With Azure these are deployment names rather than model names.
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "gemini-embedding-001"))
    embedding_dim: int = field(default_factory=lambda: int(_env("EMBEDDING_DIM", "3072")))
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "gpt-4o-mini"))
    # Tried once when chat_model fails or returns nothing (None = off).
    chat_fallback_model: str | None = field(default_factory=lambda: _env("CHAT_FALLBACK_MODEL"))
    # Texts embedded per minute at most (0 = no limit). Free tiers count every text as one request.
    embedding_rpm: int = field(default_factory=lambda: int(_env("EMBEDDING_REQUESTS_PER_MINUTE", "0")))
    chat_rpm: int = field(default_factory=lambda: int(_env("CHAT_REQUESTS_PER_MINUTE", "0")))
    # Seconds to wait for the provider per attempt (0 = 60, or 600 for Ollama).
    llm_timeout: int = field(default_factory=lambda: int(_env("LLM_TIMEOUT_SECONDS", "0")))

    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    # Let the chat model reorder the retrieved passages (app/rerank.py), at one extra chat call per question.
    # RERANK_CANDIDATES alone used to be the switch, so without RERANK a count above 0 still turns it on.
    rerank: bool = field(default_factory=lambda: _env(
        "RERANK", str(int(_env("RERANK_CANDIDATES", "0")) > 0)).lower() in ("true", "1", "yes"))
    # Passages retrieved for the model to choose from. 0 used to mean off; now it means the default.
    rerank_candidates: int = field(default_factory=lambda: int(_env("RERANK_CANDIDATES", "0")) or 30)
    # Check every claim of an answer against its passages (app/grounding.py), at one extra chat call per answer.
    grounding_check: bool = field(default_factory=lambda: _env("GROUNDING_CHECK", "false").lower() in ("true", "1", "yes"))

    # Largest file POST /documents accepts, in MB; it also caps the body of every other request.
    max_upload_mb: int = field(default_factory=lambda: _positive_int("MAX_UPLOAD_MB", "25"))

    # When set, every API call must send it in the X-API-Key header (the web page asks for it once).
    # Leave empty for local use; set it before exposing the API to n8n or anything on a network.
    api_key: str | None = field(default_factory=lambda: _env("API_KEY"))

    # Webhook hosts that may resolve to private addresses (app/webhooks.py); others must be public.
    webhook_allowed_hosts: frozenset[str] = field(default_factory=lambda: frozenset(
        h.strip().lower() for h in _env("WEBHOOK_ALLOWED_HOSTS", "n8n").split(",") if h.strip()))


settings = Settings()
