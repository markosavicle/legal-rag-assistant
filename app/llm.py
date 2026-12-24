import hashlib
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from openai import APIConnectionError, AzureOpenAI, InternalServerError, OpenAI, RateLimitError

from app.config import settings
from app.text import for_search

log =logging.getLogger("uvicorn.error")

EMBEDDING_BATCH_SIZE = 100
# The client retries transient errors and timeouts, so a hung provider holds a request for 3 timeouts.
# Longer 429s are waited out by _within_quota.
MAX_RETRIES = 2
# Defaults for LLM_TIMEOUT_SECONDS. Ollama on a CPU can take minutes to load a model and answer.
# shortcut: limits each wait for data, not the whole attempt; add a deadline if a provider trickles bytes.
REQUEST_TIMEOUT_SECONDS = 60
OLLAMA_TIMEOUT_SECONDS = 600
# Per-minute quotas need a longer wait than the client's backoff covers.
RATE_LIMIT_WAIT_SECONDS = 30
RATE_LIMIT_ATTEMPTS = 4
# How long a chat call that must not wait (chat(wait=False)) may take before the caller goes on without it.
NO_WAIT_TIMEOUT_SECONDS = 30
# Failures another model may not share: connection errors and timeouts, HTTP 5xx, used-up quotas.
FALLBACK_ERRORS = (APIConnectionError, InternalServerError, RateLimitError)


class RateLimiter:
    """Sliding one-minute window over how many texts were sent, so we stay under a provider quota."""

    def __init__(self, per_minute: int, clock=time.monotonic, sleep=time.sleep):
        self.per_minute = per_minute
        self.clock = clock
        self.sleep = sleep
        self.sent: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def acquire(self, count: int, wait: bool = True) -> None:
        """Take `count` slots, sleeping until they free up, or raise TimeoutError when `wait` is False."""
        if not self.per_minute:
            return
        if count > self.per_minute:
            raise ValueError(f"Cannot send {count} texts at once with a limit of {self.per_minute} per minute")
        started = self.clock()
        while True:
            # Checking the window and recording the send share the lock; sleeping normally does not.
            # The exception below sleeps with it held, so a lock that stays held also means a full window.
            if not self.lock.acquire(timeout=-1 if wait else 1):
                raise TimeoutError(f"The quota of {self.per_minute} per minute is used up")
            try:
                delay = self._try_send(count)
                if delay and not wait:
                    raise TimeoutError(f"The quota of {self.per_minute} per minute is used up")
                # Smaller requests kept taking the room for a whole window: hold them back until this one is sent.
                while delay and self.clock() - started >= 60:
                    self.sleep(delay)
                    delay = self._try_send(count)
            finally:
                self.lock.release()
            if not delay:
                return
            self.sleep(delay)

    def _try_send(self, count: int) -> float:
        """Record the send and return 0, or return how long to wait for room. Call with the lock held."""
        now = self.clock()
        while self.sent and now - self.sent[0][0] >= 60:
            self.sent.popleft()
        if sum(c for _, c in self.sent) + count <= self.per_minute:
            self.sent.append((now, count))
            return 0
        return 60 - (now - self.sent[0][0]) + 0.5


embedding_limiter = RateLimiter(settings.embedding_rpm)
chat_limiter = RateLimiter(settings.chat_rpm)


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    timeout = settings.llm_timeout or (
        OLLAMA_TIMEOUT_SECONDS if provider_name() == "Ollama (local)" else REQUEST_TIMEOUT_SECONDS)
    if settings.azure_endpoint:
        return AzureOpenAI(
            azure_endpoint=settings.azure_endpoint,
            api_key=settings.azure_api_key,
            api_version=settings.azure_api_version,
            max_retries=MAX_RETRIES,
            timeout=timeout,
        )
    # Local servers such as Ollama ignore the key, but the client requires one.
    api_key = settings.openai_api_key or ("not-needed" if settings.openai_base_url else None)
    return OpenAI(api_key=api_key, base_url=settings.openai_base_url, max_retries=MAX_RETRIES,
                  timeout=timeout)


def provider_name() -> str:
    if settings.azure_endpoint:
        return "Azure OpenAI"
    url = settings.openai_base_url or ""
    if "generativelanguage.googleapis.com" in url:
        return "Google Gemini"
    if "11434" in url or "ollama" in url:
        return "Ollama (local)"
    return "OpenAI-compatible" if url else "OpenAI"


def _tokens(usage, field: str) -> int:
    # Not every OpenAI-compatible server reports usage.
    return getattr(usage, field, None) or 0


@dataclass
class EmbeddingStats:
    cached: int = 0
    computed: int = 0
    tokens: int = 0


def _cache_key(text: str) -> str:
    return hashlib.sha256(f"{settings.embedding_model}\n{text}".encode("utf-8")).hexdigest()


def embed_texts(conn, texts: list[str]) -> tuple[list[np.ndarray], EmbeddingStats]:
    """Embed texts, reusing cached vectors from Postgres and batching the rest."""
    stats = EmbeddingStats()
    keys = [_cache_key(t) for t in texts]

    rows = conn.execute(
        "SELECT text_hash, embedding FROM embedding_cache WHERE text_hash = ANY(%s)", (keys,)
    ).fetchall()
    vectors: dict[str, np.ndarray] = {key: emb for key, emb in rows}

    missing = list(dict.fromkeys(k for k in keys if k not in vectors))
    stats.cached = len(texts) - sum(1 for k in keys if k in missing)
    text_by_key = dict(zip(keys, texts))

    batch_size = min(EMBEDDING_BATCH_SIZE, settings.embedding_rpm or EMBEDDING_BATCH_SIZE)
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        if len(missing) > batch_size:
            log.info("Embedding %d-%d of %d new chunks", start + 1, start + len(batch), len(missing))
        texts_in_batch = [text_by_key[k] for k in batch]
        response = _within_quota(
            embedding_limiter, len(batch), "Embedding",
            lambda: get_client().embeddings.create(model=settings.embedding_model, input=texts_in_batch),
        )
        stats.tokens += _tokens(response.usage, "total_tokens")
        # Each batch is cached as soon as it arrives, so a failed upload resumes where it stopped.
        for key, item in zip(batch, response.data):
            embedding = np.array(item.embedding, dtype=np.float32)
            vectors[key] = embedding
            conn.execute(
                "INSERT INTO embedding_cache (text_hash, model, embedding) VALUES (%s, %s, %s) "
                "ON CONFLICT (text_hash) DO NOTHING",
                (key, settings.embedding_model, embedding),
            )
        stats.computed += len(batch)

    return [vectors[k] for k in keys], stats


def is_daily_quota(error: Exception) -> bool:
    return "PerDay" in str(error)


def _within_quota(limiter: RateLimiter, count: int, what: str, call, wait: bool = True):
    """Pace a provider call through `limiter`, and wait out per-minute quota errors (unless `wait` is False)."""
    for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
        limiter.acquire(count, wait)
        try:
            return call()
        except RateLimitError as e:
            # A daily quota resets hours later, so waiting and retrying is pointless.
            if not wait or attempt == RATE_LIMIT_ATTEMPTS or is_daily_quota(e):
                raise
            log.warning("%s quota reached, waiting %ss (attempt %d)", what, RATE_LIMIT_WAIT_SECONDS, attempt)
            time.sleep(RATE_LIMIT_WAIT_SECONDS)


def embed_query(conn, text: str) -> np.ndarray:
    # Chunks are embedded in Latin script, so the question must be too.
    vectors, _ = embed_texts(conn, [for_search(text)])
    return vectors[0]


def _read_reply(response, model: str) -> tuple[str, dict]:
    """The reply text ("" when there is none) and the token usage."""
    # A safety block leaves content None, and some compatible servers send no choices at all.
    choice = response.choices[0] if response.choices else None
    content = getattr(getattr(choice, "message", None), "content", None) or ""
    if not content.strip():
        log.warning("Empty chat reply from %s (finish_reason=%s)", model, getattr(choice, "finish_reason", None))
        content = ""
    return content, {
        "prompt_tokens": _tokens(response.usage, "prompt_tokens"),
        "completion_tokens": _tokens(response.usage, "completion_tokens"),
    }


def chat(messages: list[dict], model: str | None = None, wait: bool = True, **options) -> tuple[str, dict]:
    """`options` go to the API as they are, e.g. response_format={"type": "json_object"}.

    wait=False is for calls the caller can do without: no quota waits, no retries and a short timeout.
    CHAT_FALLBACK_MODEL steps in only for the default model, and never for wait=False."""
    client = get_client() if wait else get_client().with_options(max_retries=0, timeout=NO_WAIT_TIMEOUT_SECONDS)
    fallback = settings.chat_fallback_model if wait and not model else None
    model = model or settings.chat_model

    def create(name: str):
        # Gemini 3 ignores sampling parameters and later generations reject them with a 400.
        sampling = {} if name.startswith("gemini-3") else {"temperature": 0}
        return client.chat.completions.create(model=name, messages=messages, **sampling, **options)

    error, text, usage = None, "", {}
    try:
        text, usage = _read_reply(_within_quota(chat_limiter, 1, "Chat", lambda: create(model), wait), model)
    except FALLBACK_ERRORS as e:
        if not fallback:
            raise
        error = e
    if text or not fallback:
        return text, usage

    log.warning("Chat model %s failed (%s), trying fallback model %s", model, error or "empty reply", fallback)
    try:
        chat_limiter.acquire(1)
        text, fallback_usage = _read_reply(create(fallback), fallback)
    except Exception as e:
        log.warning("Fallback model %s failed too: %s", fallback, e)
        if error:
            raise error
        return "", usage
    return text, {name: usage.get(name, 0) + tokens for name, tokens in fallback_usage.items()}
