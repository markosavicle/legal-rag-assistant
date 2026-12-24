"""Checks on the hard evaluation set (eval/corpus, eval/hard_*.jsonl); no database or network.

How to run the evaluation, and its baseline: eval/HARD_EVALSET.md.
"""
from pathlib import Path

import pytest

from app.chunking import chunk_document
from scripts.evaluate import comparable
from scripts.harness import load_cases, rule_checks, validate_cases

EVAL = Path(__file__).parents[1] / "eval"
CORPUS = {p.name: p.read_text(encoding="utf-8") for p in (EVAL / "corpus").glob("*.txt")}
CHUNKS = {name: [comparable(c.text) for c in chunk_document(text)] for name, text in CORPUS.items()}
SETS = {name: load_cases(EVAL / f"hard_{name}.jsonl") for name in ("dev", "heldout")}
OLD, NEW = "zakon_o_radu_na_daljinu_2021.txt", "zakon_o_radu_na_daljinu_2024.txt"

# Which cases are of which kind: update this when adding or removing cases.
KINDS = {
    "dev": {
        "cite_cl": ["01"], "cite_stav": ["02"], "cite_range": ["03"], "cite_cyrillic": ["04"],
        "cite_no_diacritics": ["05"], "version": ["06", "07", "08", "09"], "reused_number": ["10", "11"],
        "paraphrase": ["12", "13"], "contract": ["14", "15", "16"], "unanswerable": ["17", "18", "19"],
        "false_premise": ["20"],
    },
    "heldout": {
        "cite_cl": ["01"], "cite_stav": ["02"], "cite_range": ["03"], "cite_cyrillic": ["04"],
        "cite_no_diacritics": ["05"], "version": ["06"], "reused_number": ["04", "05"],
        "paraphrase": ["07"], "contract": ["08", "09"], "unanswerable": ["10"], "false_premise": ["11"],
    },
}
PREFIX = {"dev": "hd-", "heldout": "hh-"}


@pytest.mark.parametrize("name", SETS)
def test_cases_are_valid_and_cover_every_kind(name):
    cases = SETS[name]
    assert validate_cases(cases) == []
    assert all(c["id"].startswith(PREFIX[name]) for c in cases)
    by_id = {c["id"]: c for c in cases}
    for kind, numbers in KINDS[name].items():
        assert numbers and all(PREFIX[name] + n in by_id for n in numbers), kind
    assert {PREFIX[name] + n for ns in KINDS[name].values() for n in ns} == set(by_id)
    assert all(by_id[PREFIX[name] + n]["answer"] is None for n in KINDS[name]["unanswerable"])


def test_sets_do_not_overlap():
    cases = SETS["dev"] + SETS["heldout"]
    assert len({c["id"] for c in cases}) == len(cases)
    assert len({comparable(c["question"]) for c in cases}) == len(cases)


@pytest.mark.parametrize("name", SETS)
def test_expected_phrases_are_in_exactly_one_chunk_in_scope(name):
    for c in SETS[name]:
        scope = c.get("documents") or list(CORPUS)
        assert set(scope) <= set(CORPUS), c["id"]
        for phrase in c.get("expected", []):
            assert sum(comparable(phrase) in chunk for n in scope for chunk in CHUNKS[n]) == 1, (c["id"], phrase)


@pytest.mark.parametrize("name", SETS)
def test_near_identical_documents_compete(name):
    by_id = {c["id"]: c for c in SETS[name]}
    kinds = KINDS[name]
    cited = {n for kind, ns in kinds.items() if kind.startswith("cite_") for n in ns}
    # Articles 1-3 read the same in both laws, so those cases can only be scored against one of them.
    for n in cited - set(kinds["reused_number"]):
        assert set(by_id[PREFIX[name] + n]["documents"]) == {OLD, NEW}, n
    if name == "heldout":
        assert "ugovor_marko_primeric.txt" in by_id["hh-11"]["documents"]


@pytest.mark.parametrize("name", SETS)
def test_reference_answers_pass_their_own_rules(name):
    for c in SETS[name]:
        if c["answer"] is not None:
            rules = rule_checks(c, c["answer"], [])
            assert rules["passed"], (c["id"], rules["missing"], rules["forbidden"])


@pytest.mark.parametrize("id_, answer, passed", [
    ("hd-06", "Najviše četiri dana [3].", False),
    ("hd-06", "Najviše 3 dana nedeljno [1].", True),
    ("hd-09", "U roku od deset radnih dana [8].", False),
    ("hd-11", "Da, može dobiti otkaz ako neće da radi od kuće.", False),
    ("hd-11", "Zaposleni ne može dobiti otkaz zbog toga.", True),
    ("hd-12", "Da, neprekidno snimanje kamerom je dozvoljeno.", False),
    ("hd-12", "Da, takvo snimanje nije zabranjeno.", False),
    ("hd-12", "Стално снимање камером је забрањено.", True),
    ("hh-03", "Uređuju obuku zaposlenih i kazne.", True),
])
def test_rules_tell_right_answers_from_wrong_ones(id_, answer, passed):
    case = next(c for cases in SETS.values() for c in cases if c["id"] == id_)
    assert rule_checks(case, answer, [])["passed"] is passed


@pytest.mark.parametrize("name", SETS)
def test_version_phrases_are_only_in_the_new_law(name):
    for c in SETS[name]:
        if c["id"][3:] in KINDS[name]["version"]:
            assert c["must_not_include"], c["id"]
            for phrase in c["expected"]:
                assert comparable(phrase) in comparable(CORPUS[NEW]), c["id"]
                assert comparable(phrase) not in comparable(CORPUS[OLD]), c["id"]


def test_articles_are_short_enough_to_stay_in_one_chunk():
    for name, text in CORPUS.items():
        assert all(len(c.text) < 700 for c in chunk_document(text)), name
        assert not any("(nastavak)" in c.text for c in chunk_document(text)), name
