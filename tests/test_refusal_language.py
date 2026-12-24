import json
from pathlib import Path

import pytest

from app import rag
from app.rag import (
    REFUSAL_EN, REFUSAL_SR_CYRILLIC, REFUSAL_SR_LATIN, answer_status, is_english, is_pure_refusal,
    is_refusal, localize_refusal,
)

# Real answers from eval/runs/final/results.json (oos-02, oos-04, fp-02).
ENGLISH_REFUSALS = [
    "Could not find the answer in the documents.",
    "could not find the answer in the documents.",
    "I could not find anything relevant in the uploaded documents.",
]


def test_english_refusal_to_latin_question_becomes_serbian_latin():
    for refusal in ENGLISH_REFUSALS:
        assert localize_refusal("Kolika je stopa PDV-a u Srbiji?", refusal) == REFUSAL_SR_LATIN


def test_english_refusal_to_cyrillic_question_becomes_serbian_cyrillic():
    assert localize_refusal("Колика је стопа ПДВ-а?", ENGLISH_REFUSALS[0]) == REFUSAL_SR_CYRILLIC


def test_english_question_gets_fixed_english_refusal():
    question = "What is the VAT rate in Serbia?"
    assert is_english(question)
    for refusal in ENGLISH_REFUSALS:
        assert localize_refusal(question, refusal) == REFUSAL_EN


def test_serbian_questions_are_not_english():
    for question in ["Koliko najmanje traje godišnji odmor?", "Šta propisuje član 62?", "Kolika je zarada?",
                     "Da li je otkazni rok od 15 dana u skladu sa Zakonom o radu?",
                     # "do" and "a" are Serbian words too (cf-06, cmp-02)
                     "Ugovor Ane Jović kaže da se zarada isplaćuje do 10. u mesecu, a zakon do kraja meseca. Koji rok važi?",
                     "Koliko dana godišnjeg odmora ima Ana Jović, a koliko Nikola Ilić?"]:
        assert not is_english(question)


def test_answers_and_partial_answers_are_left_alone():
    question = "Koliko dana godišnjeg odmora ima Ana Jović?"
    for answer in ["Godišnji odmor traje najmanje 20 radnih dana [1].",
                   "Za Nikolu Ilića u dokumentima piše samo da je iz Beograda, dok adresa nije navedena [1].",
                   # oos-07: a partial answer with a number must keep its facts and citation
                   "U dostavljenim dokumentima se navodi samo bruto zarada Nikole Ilića koja iznosi "
                   "145.000,00 dinara, dok podatak o neto zaradi nije naveden [2].",
                   "Nisam pronašao podatak o neto zaradi, ali bruto zarada iznosi 145.000,00 dinara [2]."]:
        assert not is_pure_refusal(answer)
        assert localize_refusal(question, answer) == answer


def test_ungrammatical_serbian_refusal_is_fixed_and_drops_citations():
    # oos-01 in eval/runs/final/results.json
    raw = "Ne mogao sam da pronađem odgovor u dokumentima [1][2][3][4][5]."
    assert localize_refusal("Koja je kazna za prebrzu vožnju?", raw) == REFUSAL_SR_LATIN
    assert localize_refusal("Која је казна за пребрзу вожњу?", "Не могао сам да пронађем одговор у документима [1].") \
        == REFUSAL_SR_CYRILLIC
    for raw in ["Nisam mogao da pronađem odgovor u dokumentima.", "Nisam uspeo da nađem odgovor u dokumentima [2]."]:
        assert localize_refusal("Kolika je stopa PDV-a?", raw) == REFUSAL_SR_LATIN


def test_localized_refusals_still_count_as_unanswered():
    assert answer_status(REFUSAL_SR_LATIN, 5) == (False, [])
    assert answer_status(REFUSAL_SR_CYRILLIC, 5) == (False, [])
    assert answer_status(REFUSAL_EN, 5) == (False, [])


@pytest.mark.parametrize("answer", [
    "Ako rok nije naveden u ugovoru, otkazni rok je 15 dana [1].",
    "Ukoliko u ugovoru nije navedeno 2,5 dana, primenjuje se zakon [1].",
    "Zarada se isplaćuje do 10. [1]. Kada datum nije naveden, važi kraj meseca [2].",
    "Otkazni rok je 15 dana, ako ugovorom nije drugačije navedeno [1].",
    "Важи законски рок, уколико у уговору није наведен други [1].",
    "Ако рок није наведен у уговору, отказни рок је 15 дана [1].",
    "If the contract does not specify a term, the notice period is 15 days [1].",
    "When no date is mentioned, the salary is due at month end [1].",
    "Unless a period is not specified, it is 2.5 days per month [1].",
    "The notice period is 15 days unless the contract does not mention one [1].",
    "Prema čl. 5, ako rok nije naveden u ugovoru, rok je 15 dana [1].",
    "According to art. 5, if the contract does not mention a term, it is 15 days [1].",
])
def test_conditional_rules_are_answers(answer):
    assert answer_status(answer, 5)[0] is True


@pytest.mark.parametrize("answer", [
    "Ako mislite na bonus, on nije naveden u ugovoru [1].",
    "Ако мислите на бонус, он није наведен у уговору [1].",
    "If you mean the bonus, it is not mentioned in the contract [1].",
    "Otkazni rok je 15 dana [1]. Bonus nije naveden u ugovoru [1].",
    "Отказни рок је 15 дана [1]. Бонус није наведен у уговору [1].",
    "The notice period is 15 days [1]. The bonus is not mentioned [1].",
    "Bonus, ako postoji, nije naveden u ugovoru [1].",
    # No comma, so the clause boundary is unclear.
    "Ako mislite na bonus on nije naveden u ugovoru [1].",
    "Kada će bonus biti isplaćen nije navedeno, ali iznos je 5.000 dinara [1].",
    "I checked if there is a bonus: it is not mentioned [1].",
    "If the bonus is what you mean [1].  It is not mentioned [1].",
    "I cannot say if the contract does not mention it [1].",
    "The documents do not say if the bonus is not mentioned elsewhere [1].",
    "I can't determine if the term is not specified [1].",
    "It is unclear if the bonus is not mentioned [1].",
    "I am unable to say under art. 5 if the term is not specified [1].",
    "The bonus is not mentioned unless it is in an annex [1].",
    "The salary is not specified if you mean the net amount [1].",
    "Nije jasno, ako postoji aneks koji nije naveden [1].",
    "Prema ugovoru, ako mislite na bonus, on nije naveden [1].",
])
def test_missing_information_stays_a_refusal(answer):
    assert is_refusal(answer)


# Saved answers whose result the conditional-clause rule changes, each confirmed by reading it.
# Empty: no saved run has such an answer, so this only guards against unintended changes.
CONFIRMED_CHANGES: set[tuple[str, str]] = set()


def test_conditional_rule_changes_no_other_saved_answer(monkeypatch):
    runs = sorted((Path(__file__).parents[1] / "eval" / "runs").glob("*/results.json"))
    assert runs
    answers = {
        (path.parent.name, result["id"]): result["answer"]
        for path in runs
        for result in json.loads(path.read_text(encoding="utf-8"))
    }
    with_rule = {key: is_refusal(answer) for key, answer in answers.items()}
    monkeypatch.setattr(rag, "_without_conditions", lambda text: text)
    assert {key for key, answer in answers.items() if is_refusal(answer) != with_rule[key]} == CONFIRMED_CHANGES
