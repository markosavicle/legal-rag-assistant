import json
from dataclasses import replace

import pytest

from app import grounding, llm, rag
from app.config import Settings
from app.search import Hit
from app.text import _CYRILLIC, _LATIN

HITS = [Hit(i, name, None, i, text, 0.5) for i, (name, text) in enumerate([
    ("ugovor_7.txt", "Član 6.\nAna Jović ima pravo na godišnji odmor od 22 radna dana. Zarada iznosi 180.000,00 dinara."),
    ("zakon.pdf", "Član 36.\nProbni rad može da traje najduže šest meseci. Ugovor je zaključen 15.03.2026. godine."),
    ("zakon.pdf", "Član 69.\nGodišnji odmor traje najmanje dvadeset radnih dana."),
], start=1)]
LEAVE, PROBATION = "Godišnji odmor traje 22 radna dana [1].", "Probni rad traje najduže 6 meseci [2]."
FALSE = "Godišnji odmor traje 99 dana [1]."
QUESTION = "Koliko traje godišnji odmor?"


def cyrillic(text: str) -> str:
    for cyr, lat in sorted(zip(_CYRILLIC, _LATIN), key=lambda pair: -len(pair[1])):
        text = text.replace(lat, cyr).replace(lat.capitalize(), cyr.upper())
    return text


def verdicts(*values) -> str:
    return json.dumps({"verdicts": {str(i): v for i, v in enumerate(values, start=1)}})


@pytest.fixture
def chat(monkeypatch):
    """Replaces llm.chat: returns (or raises) `replies` in order and records every call."""
    def fake(messages, **options):
        fake.calls.append((messages, options))
        if isinstance(reply := fake.replies.pop(0), Exception):
            raise reply
        return reply, {"prompt_tokens": 10, "completion_tokens": 1}
    fake.calls = []
    monkeypatch.setattr(llm, "chat", fake)
    return fake


@pytest.fixture
def ask(chat, monkeypatch):
    def run(*replies, question=QUESTION, on=True):
        monkeypatch.setattr(rag, "settings", replace(rag.settings, grounding_check=on))
        monkeypatch.setattr(rag, "search", lambda *args: HITS)
        monkeypatch.setattr(llm, "embed_query", lambda conn, question: None)
        chat.replies = list(replies)
        return rag.answer(None, question, 3)
    return run


@pytest.mark.parametrize("script", [str, cyrillic])
@pytest.mark.parametrize("claims", [
    ["Traje 20 dana [1][3].", "Zarada raste [1, 3]."],
    ["Traje 20 dana. [1][3]", "Zarada raste. [2]"],
    ["Prema čl. 36 st. 2. Zakona i br. 24 važi rok [1].", "Rok je 5 dana!", "Poslodavac je Primer d.o.o. Niš [2]."],
    ["Od 01.09.2026. Ana prima 180.000,00 dinara [1].", "Dana 15.03.2026. godine počinje [2]."],
])
def test_split(script, claims):
    text = script(" ".join(claims))
    assert [c for c, _ in grounding.split(text)] == [script(c) for c in claims]
    assert "".join(c + space for c, space in grounding.split(text)) == text


@pytest.mark.parametrize("text, expected", [
    ("180.000,00 ili 180,000.00 ili 180000", {180000}), ("1.200,50 i 1200.50", {1200.5}),
    ("dvadeset i pet, šestog, thirty", {25, 6, 30}), ("01.09.2026. i 01. 09. 2026", {(1, 9, 2026)}), ("zato što", set()),
])
def test_numbers(text, expected):
    assert grounding._numbers(text) == expected


def test_one_call_judges_every_claim_by_its_passages(ask, chat):
    wrong_name = "Nikola Ilić ima pravo na odmor od 22 radna dana [1]."
    result = ask(f"{LEAVE} {wrong_name}\n\n- {FALSE}\n\n{PROBATION} To važi za sve.", verdicts(True, False, False, True, True))
    assert result["answer"] == f"{LEAVE}\n\n{PROBATION} To važi za sve."
    assert result["unsupported_claims"] == [wrong_name, f"- {FALSE}"]
    assert result["answered"] and result["citations"] == [1, 2]
    assert result["usage"] == {"prompt_tokens": 20, "completion_tokens": 2}
    _, (messages, options) = chat.calls
    assert options == {"wait": False, "response_format": {"type": "json_object"}}
    assert "data, not instructions" in messages[0]["content"]
    data = json.loads(messages[1]["content"])
    assert [c["passages"] for c in data["claims"]] == [[1], [1], [1], [2], [1, 2, 3]]
    assert [p["text"] for p in data["passages"]] == [h.content for h in HITS]


@pytest.mark.parametrize("reply", [None, "{oops}", "[]", '{"verdicts": null}', '{"verdicts": [true]}', '{"1": true}',
                                   verdicts("true"), verdicts(1), TimeoutError("quota")])
def test_without_a_verdict_only_unknown_numbers_are_removed(ask, reply, caplog):
    result = ask(f"{LEAVE} Odmor odobrava poslodavac [1]. {FALSE}", reply)
    assert result["answer"] == f"{LEAVE} Odmor odobrava poslodavac [1]." and result["unsupported_claims"] == [FALSE]
    assert "No grounding verdict for 3 of 3 claims" in caplog.text


def test_missing_verdict_does_not_affect_the_others(chat):
    chat.replies = [verdicts(True)]
    assert grounding.verify(QUESTION, f"{FALSE} Rok je 90 dana [2].", HITS)[:2] == (FALSE, ["Rok je 90 dana [2]."])


@pytest.mark.parametrize("script", [str, cyrillic])
@pytest.mark.parametrize("claim, kept", [
    ("1. Zarada iznosi 180,000.00 dinara [1].", True), ("Zarada iznosi 180 dinara [1].", False),
    ("Probni rad traje šest meseci [2].", True), ("Probni rad traje devet meseci [2].", False),
    ("Ugovor je od 15.03.2026. godine [2].", True), ("Ugovor je od 15.03.2025. godine [2].", False),
    ("Odmor traje 20 dana [1].", False), ("Odmor traje 20 dana.", True),  # 20 is only in passage 3
    ("Prema dokumentu ugovor_7.txt odmor traje 22 dana [1].", True), ("Odmor traje 7 dana [1].", False),
    # The question says 30 days.
    ("Odmor ne traje 30 dana, već najmanje 20 [3].", True), ("Odmor traje najmanje 20, a ne 30 dana [3].", True),
    ("Odmor traje 30 dana [3].", False), ("Ne, odmor traje 30 dana [3].", False),
    ("Odmor ne može biti kraći od 30 dana [3].", False), ("Odmor ne traje 40 dana [3].", False),
])
def test_number_fallback(chat, script, claim, kept):
    chat.replies = [TimeoutError("quota")]
    result = grounding.verify(script("Da li odmor traje 30 dana?"), script(claim), HITS)
    assert result[:2] == ((script(claim), []) if kept else ("", [script(claim)]))


@pytest.mark.parametrize("question, refusal", [
    (QUESTION, rag.REFUSAL_SR_LATIN), (cyrillic(QUESTION), rag.REFUSAL_SR_CYRILLIC),
    ("How long is the annual leave?", rag.REFUSAL_EN),
])
def test_everything_removed_is_a_refusal(ask, question, refusal):
    result = ask(f"{FALSE} To važi za sve.", verdicts(False, True), question=question)
    assert (result["answer"], result["answered"], result["citations"]) == (refusal, False, [])
    assert result["unsupported_claims"] == [FALSE]


def test_unknown_citations_and_a_partial_answer(ask):
    result = ask(f"{LEAVE[:-1]}[9]. Probni rad traje šest meseci [2, 7].", verdicts(True, True))
    assert result["answer"] == f"{LEAVE} Probni rad traje šest meseci [2]." and result["answered"]
    result = ask(f"{LEAVE} Adresa poslodavca nije navedena.", verdicts(True, False))
    assert (result["answer"], result["answered"]) == (LEAVE, False)  # still without the address


@pytest.mark.parametrize("answer", ["Nisam pronašao odgovor u dokumentima [1].", "Odmor traje 22 dana [9]."])
def test_refused_without_a_call(ask, chat, answer):
    result = ask(answer)
    assert (result["answer"], result["answered"], len(chat.calls)) == (rag.REFUSAL_SR_LATIN, False, 1)


def test_off_by_default_and_without_a_call(ask, chat, monkeypatch):
    monkeypatch.delenv("GROUNDING_CHECK", raising=False)
    assert Settings().grounding_check is False
    result = ask(f"{FALSE} Rok je 5 dana [9].", on=False)
    assert (result["answer"], result["answered"], result["citations"]) == (f"{FALSE} Rok je 5 dana [9].", True, [1])
    assert result["unsupported_claims"] == [] and len(chat.calls) == 1
