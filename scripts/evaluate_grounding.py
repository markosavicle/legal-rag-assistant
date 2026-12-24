"""Measure the real verifier of the grounding gate (app/grounding.py): what it removes wrongly and what it misses.

For every case in eval/grounding.jsonl the gate judges two answers against the passages with the case's `expected`
phrases: the reference answer of the hard evalset (must stay) and a hand-written false one (must be removed).
Needs a chat model but no database, at two chat calls per case.

Usage: python -m scripts.evaluate_grounding
"""
from pathlib import Path

from app import grounding
from app.chunking import chunk_document
from app.config import settings
from app.search import Hit
from scripts.evaluate import comparable
from scripts.harness import load_cases

EVAL = Path(__file__).parents[1] / "eval"


def load() -> list[tuple[dict, dict, list[Hit]]]:
    """Each grounding case with its evalset question and passages."""
    questions = {c["id"]: c for name in ("dev", "heldout") for c in load_cases(EVAL / f"hard_{name}.jsonl")}
    cases = []
    for case in load_cases(EVAL / "grounding.jsonl"):
        question = questions[case["id"]]
        texts = [(name, chunk.text) for name in question["documents"]
                 for chunk in chunk_document((EVAL / "corpus" / name).read_text(encoding="utf-8"))
                 if any(comparable(phrase) in comparable(chunk.text) for phrase in question["expected"])]
        cases.append((case, question, [Hit(i, name, None, i, text, 1.0) for i, (name, text) in enumerate(texts, start=1)]))
    return cases


def main() -> None:
    wrong, checked, skipped = {"false removal": 0, "missed": 0}, {"false removal": 0, "missed": 0}, 0
    for case, question, hits in load():
        for failure, claim, keep in (("false removal", question["answer"], True), ("missed", case["unsupported"], False)):
            _, removed, verified, _ = grounding.verify(question["question"], claim, hits)
            if not verified:
                skipped += 1
                continue
            checked[failure] += 1
            if bool(removed) == keep:
                wrong[failure] += 1
                print(f"{failure} ({case['id']}, {case['error']}): {claim}")
    print(f"\nModel            {settings.chat_model}")
    print(f"False removals   {wrong['false removal']}/{checked['false removal']} true answers")
    print(f"Caught           {checked['missed'] - wrong['missed']}/{checked['missed']} false answers")
    print(f"No verdict       {skipped} (outage, quota or bad reply; not counted above)")


if __name__ == "__main__":
    main()
