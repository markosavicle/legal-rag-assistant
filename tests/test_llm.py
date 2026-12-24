import threading
from dataclasses import replace
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from app import llm, rag
from app.search import Hit

REQUEST = httpx.Request("POST", "http://test")
TIMEOUT = openai.APITimeoutError(request=REQUEST)


def status_error(cls, status, message="failed"):
    return cls(message, response=httpx.Response(status, request=REQUEST), body=None)


def reply(content, prompt=7, completion=3):
    return NS(choices=[NS(message=NS(content=content), finish_reason="stop")],
              usage=NS(prompt_tokens=prompt, completion_tokens=completion))


NO_CHOICES = NS(choices=[], usage=None)


class FakeClient:
    """Gives each model its scripted reply or error, and records which models were called."""

    def __init__(self, **replies):
        self.replies, self.calls, self.options = replies, [], []
        self.chat = NS(completions=NS(create=self.create))
        self.embeddings = NS(create=self.create)

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, model, **kwargs):
        self.calls.append(model)
        result = self.replies[model]
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def slept(monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    return slept


@pytest.fixture
def use(monkeypatch, slept):
    def use(fallback="backup", **replies):
        client = FakeClient(**replies)
        monkeypatch.setattr(llm, "get_client", lambda: client)
        monkeypatch.setattr(llm, "settings", replace(
            llm.settings, chat_model="main", embedding_model="embed", chat_fallback_model=fallback))
        monkeypatch.setattr(llm, "chat_limiter", llm.RateLimiter(0))
        monkeypatch.setattr(llm, "embedding_limiter", llm.RateLimiter(0))
        return client
    return use


@pytest.mark.parametrize("error, attempts", [
    (openai.APIConnectionError(request=REQUEST), 1),
    (TIMEOUT, 1),
    (status_error(openai.InternalServerError, 503), 1),
    (status_error(openai.RateLimitError, 429, "PerMinute"), llm.RATE_LIMIT_ATTEMPTS),
    (status_error(openai.RateLimitError, 429, "PerDay"), 1),
])
def test_fallback_after_an_error(use, slept, caplog, error, attempts):
    client = use(main=error, backup=reply("hi"))
    assert llm.chat([]) == ("hi", {"prompt_tokens": 7, "completion_tokens": 3})
    assert client.calls == ["main"] * attempts + ["backup"]
    assert slept == [llm.RATE_LIMIT_WAIT_SECONDS] * (attempts - 1)
    assert any("main" in r.getMessage() and "backup" in r.getMessage() and r.levelname == "WARNING"
               for r in caplog.records)


@pytest.mark.parametrize("empty", [None, "", "\n"])
def test_fallback_after_an_empty_reply_adds_up_the_tokens(use, empty):
    use(main=reply(empty, 10, 1), backup=reply("hi"))
    assert llm.chat([]) == ("hi", {"prompt_tokens": 17, "completion_tokens": 4})


def test_both_replies_empty(use):
    client = use(main=NO_CHOICES, backup=reply(None))
    assert llm.chat([]) == ("", {"prompt_tokens": 7, "completion_tokens": 3})
    assert client.calls == ["main", "backup"]


@pytest.mark.parametrize("second", [
    status_error(openai.NotFoundError, 404), status_error(openai.RateLimitError, 429, "PerMinute")])
def test_fallback_failing_too_keeps_the_original_outcome(use, second):
    client = use(main=TIMEOUT, backup=second)
    with pytest.raises(openai.APITimeoutError) as raised:
        llm.chat([])
    assert raised.value is TIMEOUT
    assert client.calls == ["main", "backup"]  # once, even when the fallback is rate limited

    use(main=reply(None), backup=second)
    assert llm.chat([]) == ("", {"prompt_tokens": 7, "completion_tokens": 3})


@pytest.mark.parametrize("error", [
    status_error(openai.BadRequestError, 400), status_error(openai.AuthenticationError, 401),
    status_error(openai.PermissionDeniedError, 403), status_error(openai.NotFoundError, 404)])
def test_no_fallback_on_request_errors(use, error):
    client = use(main=error, backup=reply("hi"))
    with pytest.raises(type(error)):
        llm.chat([])
    assert client.calls == ["main"]


@pytest.mark.parametrize("fallback, kwargs", [
    (None, {}), ("backup", {"model": "main"}), ("backup", {"wait": False})])
def test_no_fallback_when_off_or_for_an_explicit_model_or_without_waiting(use, fallback, kwargs):
    client = use(fallback, main=TIMEOUT, backup=reply("hi"))
    with pytest.raises(openai.APITimeoutError):
        llm.chat([], **kwargs)
    client.replies["main"] = NO_CHOICES
    assert llm.chat([], **kwargs) == ("", {"prompt_tokens": 0, "completion_tokens": 0})
    assert client.calls == ["main", "main"]
    no_wait = {"max_retries": 0, "timeout": llm.NO_WAIT_TIMEOUT_SECONDS}
    assert client.options == ([no_wait] * 2 if "wait" in kwargs else [])


def test_no_fallback_for_embeddings(use):
    client = use(embed=TIMEOUT, backup=reply("hi"))
    conn = NS(execute=lambda *args: NS(fetchall=lambda: []))
    with pytest.raises(openai.APITimeoutError):
        llm.embed_texts(conn, ["text"])
    assert client.calls == ["embed"]


@pytest.mark.parametrize("question, message", [
    ("What is the notice period?", "The model returned no answer. Try again or rephrase the question."),
    ("Koliki je otkazni rok?", "Model nije vratio odgovor. Pokušajte ponovo ili preformulišite pitanje."),
    ("Колики је отказни рок?", "Модел није вратио одговор. Покушајте поново или преформулишите питање."),
])
@pytest.mark.parametrize("response", [reply(None), NO_CHOICES])
def test_empty_reply_is_explained_to_the_user(use, monkeypatch, response, question, message):
    use(None, main=response)
    monkeypatch.setattr(rag, "search", lambda *args: [Hit(1, "a.pdf", 1, 0, "text", 0.9)])
    result = rag.answer(None, question, k=1, mode="keyword")
    assert result["answer"] == message and result["answered"] is False
    # The eval must not score a failed reply as a correct "not in the documents".
    assert not rag.is_refusal(message)


OLLAMA = "http://localhost:11434/v1"


@pytest.mark.parametrize("azure_endpoint, base_url, configured, name, expected", [
    (None, None, 0, "OpenAI", 60),
    (None, OLLAMA, 0, "OpenAI", 600),
    (None, OLLAMA, 90, "OpenAI", 90),
    ("https://x.example", None, 0, "AzureOpenAI", 60),
])
def test_client_timeout(monkeypatch, azure_endpoint, base_url, configured, name, expected):
    monkeypatch.setattr(llm, "settings", replace(
        llm.settings, azure_endpoint=azure_endpoint, openai_base_url=base_url, llm_timeout=configured))
    monkeypatch.setattr(llm, name, lambda **kwargs: kwargs)
    kwargs = llm.get_client.__wrapped__()  # past the cache
    assert (kwargs["timeout"], kwargs["max_retries"]) == (expected, 2)


def test_caller_with_free_quota_is_not_blocked_by_a_sleeping_one():
    now = [0.0]
    sleeping, wake = threading.Event(), threading.Event()

    def sleep(seconds):
        sleeping.set()
        assert wake.wait(5)
        now[0] += seconds

    limiter = llm.RateLimiter(10, clock=lambda: now[0], sleep=sleep)
    limiter.acquire(6)
    large = threading.Thread(target=limiter.acquire, args=(8,), daemon=True)
    large.start()
    assert sleeping.wait(5)
    try:
        limiter.acquire(3, wait=False)  # raises TimeoutError if the sleeper holds the lock
        with pytest.raises(TimeoutError):
            limiter.acquire(3, wait=False)  # full now
    finally:
        wake.set()
        large.join(5)
    assert list(limiter.sent) == [(60.5, 8)]


@pytest.mark.parametrize("model, sampling", [("gemini-3.5-flash-lite", {}), ("gpt-4o-mini", {"temperature": 0})])
def test_sampling_parameters_are_not_sent_to_gemini_3(monkeypatch, model, sampling):
    sent = {}
    client = NS(chat=NS(completions=NS(create=lambda **kwargs: sent.update(kwargs) or reply("hi"))))
    monkeypatch.setattr(llm, "get_client", lambda: client)
    monkeypatch.setattr(llm, "chat_limiter", llm.RateLimiter(0))
    llm.chat([], model=model)
    assert sent == {"model": model, "messages": [], **sampling}
