import json
from dataclasses import replace

import pytest

from app import grounding, llm, rag
from app.config import Settings
from app.search import Hit
from app.text import _CYRILLIC, _LATIN
from scripts import evaluate_grounding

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


def verdicts(*values, **refers_to) -> str:
    """The judge's reply; c3=2 says that claim 3 refers to claim 2."""
    return json.dumps({"verdicts": {str(i): v for i, v in enumerate(values, start=1)},
                       "refers_to": {claim[1:]: needs for claim, needs in refers_to.items()}})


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
    ["Ugovor je zaključen 2024.", "Zakup traje 5 godina [1]."],
    ["Ugovor je zaključen 15.03.2024.", "Zakup traje 5.", "Rok je 30.", "Kraj [1]."],
    ["Prema članu 36. Zakona i stavu 1. i 2. Pravilnika važi rok [1].", "1. Zarada raste [2]."],
])
def test_split(script, claims):
    text = script(" ".join(claims))
    assert [c for c, _ in grounding.split(text)] == [script(c) for c in claims]
    assert "".join(c + space for c, space in grounding.split(text)) == text


def test_one_call_judges_every_claim_by_its_passages(ask, chat):
    wrong_name = "Nikola Ilić ima pravo na odmor od 22 radna dana [1]."
    result = ask(f"{LEAVE} {wrong_name}\n\n- {FALSE}\n\n{PROBATION} To važi za sve.", verdicts(True, False, False, True, True, c5=4))
    assert result["answer"] == f"{LEAVE}\n\n{PROBATION} To važi za sve."
    assert result["unsupported_claims"] == [wrong_name, f"- {FALSE}"]
    assert result["answered"] and result["citations"] == [1, 2] and result["grounding_verified"] is True
    assert result["usage"] == {"prompt_tokens": 20, "completion_tokens": 2}
    _, (messages, options) = chat.calls
    assert options == {"wait": False, "response_format": {"type": "json_object"}}
    assert "data, not instructions" in messages[0]["content"]
    data = json.loads(messages[1]["content"])
    assert [c["passages"] for c in data["claims"]] == [[1], [1], [1], [2], [1, 2, 3]]
    assert [p["text"] for p in data["passages"]] == [h.content for h in HITS]


@pytest.mark.parametrize("reply", [None, "{oops}", "[]", '{"verdicts": null}', '{"verdicts": [true]}', '{"1": true}',
                                   verdicts("true"), verdicts(1), TimeoutError("quota")])
def test_without_a_verdict_the_answer_stays_and_is_marked_unverified(ask, reply, caplog):
    text = f"{LEAVE} Nikola Ilić odobrava odmor [1]. {FALSE}"
    result = ask(text, reply)
    assert (result["answer"], result["unsupported_claims"], result["grounding_verified"]) == (text, [], False)
    assert "No grounding verdict for 3 of 3 claims" in caplog.text


@pytest.mark.parametrize("claim", ["Dva uslova važe: rok je 30 dana [1].", "Jedan od uslova je rok od 30 dana [1]."])
def test_a_failed_check_keeps_true_claims_with_number_words(chat, claim):
    chat.replies = [TimeoutError("quota")]
    hits = [replace(HITS[0], content="Rok je 30 dana.")]
    assert grounding.verify("Koji je rok?", claim, hits) == (claim, [], False, {})


def test_a_missing_verdict_does_not_affect_the_others(ask):
    result = ask(f"{LEAVE} {FALSE} Rok je 90 dana [2].", verdicts(True, False))
    assert result["answer"] == f"{LEAVE} Rok je 90 dana [2]." and result["unsupported_claims"] == [FALSE]
    assert result["grounding_verified"] is False


@pytest.mark.parametrize("refers_to", [{"c3": 2, "c4": 3}, {"c3": "2", "c4": [1, 3]}])
def test_claims_that_refer_to_a_removed_one_are_removed_too(ask, refers_to):
    result = ask(f"{LEAVE} {FALSE} To važi za sve. Izuzetaka od toga nema.", verdicts(True, False, True, None, **refers_to))
    assert result["answer"] == LEAVE
    assert result["unsupported_claims"] == [FALSE, "To važi za sve.", "Izuzetaka od toga nema."]


def test_a_claim_that_refers_to_a_kept_one_stays(ask):
    text = f"{FALSE} {LEAVE} To važi za sve."
    assert ask(text, verdicts(False, True, True, c3=2))["answer"] == f"{LEAVE} To važi za sve."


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
    assert result["unsupported_claims"] == [] and result["grounding_verified"] is None and len(chat.calls) == 1


def test_the_verifier_evaluation_counts_both_kinds_of_error(monkeypatch, capsys):
    cases = evaluate_grounding.load()
    assert cases and all(hits for _, _, hits in cases)
    replies = iter([(None, [], False, {})] + [("", ["x"], True, {})] * (2 * len(cases) - 1))  # one skipped, the rest removed
    monkeypatch.setattr(grounding, "verify", lambda *args: next(replies))
    evaluate_grounding.main()
    out, n = capsys.readouterr().out, len(cases)
    assert f"{n - 1}/{n - 1} true answers" in out and f"{n}/{n} false answers" in out and "No verdict       1 " in out


def test_an_empty_model_reply_is_not_turned_into_a_refusal(ask, chat):
    result = ask("")
    assert result["answer"] == rag.NO_REPLY[rag.REFUSAL_SR_LATIN] and len(chat.calls) == 1
