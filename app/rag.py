import re
import time

from app import grounding, llm
from app.config import settings
from app.search import Hit, cited_articles_note, search
from app.rerank import candidate_count, rerank
from app.text import to_latin

SYSTEM_PROMPT = """You are an assistant for questions about legal documents.
Answer ONLY using the numbered context passages provided by the user.
End every sentence with the number of the passage it comes from, in square brackets, e.g. [2].
For several passages write [1][3], not [1, 3].
Each passage is labelled with its document. When passages come from several documents:
- If the question does not say which document or person it means, answer for each relevant document separately and name it.
- If the documents disagree, say so. An annex (aneks) changes the contract it amends: give the annex's value as the one that applies, and mention the original.
- If a contract gives an employee less than the law requires, say so.
A passage labelled "transitional" is a transitional provision of an amending law, not the general rule: never present it as the general rule.
If the question assumes something the passages contradict, correct it: lead with what the passages say, with its citation. This includes asking which article gives a right, number or duration that the passages set differently (the question says 10 days where the passages say at least 15): give the passages' value. That correction is an answer, not a refusal.
If the passages do not mention what is asked about at all, that is not a correction: reply with the refusal sentence below, and do not offer related facts instead.
When asked what an article regulates or says, summarise all of it: every rule in it, with its durations, deadlines and limits.
If the passages answer only part of the question, give that part and say what is missing. Never present a related fact (a city) as the requested one (an address).
Only if no passage is relevant, do not guess and reply with exactly one sentence and no citations:
"Nisam pronašao odgovor u dokumentima." for a Serbian Latin question, "Нисам пронашао одговор у документима." for a Serbian Cyrillic question, or "I could not find the answer in the documents." for an English question.
Answer in the same language and script (Latin or Cyrillic) as the question, even if the passages use the other script."""

CYRILLIC = re.compile(r"[Ѐ-ӿ]")
CITATION = grounding.CITATION

# Ways the model says the documents do not answer the question (Serbian and English), matched on
# Latin, lower-case text without diacritics. Partial answers ("the address is not given") count too:
# a caller routing on `answered` should send those to a person.
_FOLD = str.maketrans({"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj"})
REFUSAL = re.compile(
    r"(nisam|nismo|ne mogu|ne mogao|ne mogla|ne mozemo|nije moguce)\b.{0,40}\b(pronac|pronas|nac|nas|naci|nadj|da odgovor|pronadj)"
    r"|(nije|nisu)\s+(pronadjen|naveden|navedeno|navedena|pomenut|sadrzan)"
    r"|(dokument|kontekst|odlom|pasus|tekst|ugovor|zakon|aneks)\w*\b.{0,60}\b(ne sadrz|ne navod|ne pominj|ne spominj|ne propisuj|ne uredjuj|ne regulis|ne daje informac|nema (podat|informac|odredb))"
    r"|nema (podataka|informacija|odredb)"
    # "Nijedan dokument ne daje zabranu konkurencije": nothing in the documents covers it.
    r"|nijedan (clan|dokument|odlom|pasus|tekst|ugovor|zakon|aneks)\w* ne (daje|sadrz|navod|pominj|spominj|propisuj|predvidj|uredjuj)"
    r"|could not find|couldn't find|cannot find|can't find|not (found|mentioned|covered|specified)|does not (contain|mention|specify)|no information"
    r"|(none of the|no) (passage|document|article)s? (gives?|mentions?|contains?|states?|specif)"
)

# Conditional clauses say when a rule applies ("if the contract names no term, it is 15 days"), not
# that the answer is missing. Matched on the same folded text. Anything unclear is left in place.
_CLAUSE = r"(?:[^,.!?;:\[\]]|\[[\d, ]+\]|(?<=\d)[.,](?=\d))*"
# At the start of a sentence, or after an opening "according to art. 5,", up to its comma, with a main
# clause after it.
# shortcut: a missing comma before a later one is not detected; that needs a parser.
_INTRO = (
    r"(?:(?:prema|po|u skladu sa|shodno|na osnovu|according to|under|pursuant to|in accordance with)\b"
    r"(?:[^,.!?;:]|\b(?:cl|st|tac|art|sec)\.|(?<=\d)\.(?=\d))*, )?"
)
_LEADING_CONDITION = re.compile(
    r"((?:^[-*• ]*|[.!?] (?:\[[\d, ]+\] )*[-*• ]*)" + _INTRO + r")(?:ako|ukoliko|kada|if|unless|when)\b"
    + _CLAUSE + r",(?= (?!(?:a|ali|dok|but) )[a-z])"
)
# At the end of a sentence or before its citation. English needs no comma.
_TRAILING_CONDITION = re.compile(
    r"(?:, (?:ako|ukoliko|if|unless)|(?<![.!?\]]) (?:if|unless))\b"
    r"(?:[^,.!?;:\[]|(?<=\d)[.,](?=\d))*(?=$|[.!?](?: |$)| ?\[)"
)
# "I cannot say if ..." is an indirect question, not a condition: keep the tail when the sentence before
# it is negated, uncertain or about knowing something.
_HEDGE = re.compile(
    r"n['’]t\b|\b(not|no|cannot|unable|impossible|unclear|uncertain|unsure|unknown|nothing|neither|nowhere"
    r"|silent|say|says|tell|know|determine|confirm|clear|check|checked|see|sure|verify|wonder|ask|asked"
    r"|ne|nije|nisu|nisam|nema|nejasno)\b"
)


# The prompt asks for refusals in the question's language, but small models often fall back to
# English ("Could not find the answer in the documents.") for a Serbian question. A refusal carries
# no facts, so it is safe to replace it with a fixed Serbian sentence in the question's script.
_ENGLISH_REFUSAL = re.compile(r"\b(could not|couldn't|cannot|can't) find\b|\bno information\b", re.IGNORECASE)
_ENGLISH_WORDS = re.compile(
    r"\b(what|which|who|whom|whose|when|where|why|how|is|are|does|did|can|could|should|the|of)\b",
    re.IGNORECASE,
)
REFUSAL_SR_LATIN = "Nisam pronašao odgovor u dokumentima."
REFUSAL_SR_CYRILLIC = "Нисам пронашао одговор у документима."
REFUSAL_EN = "I could not find the answer in the documents."
# For an empty model reply (e.g. a safety block). Not a refusal: the documents may well have the answer.
NO_REPLY = {
    REFUSAL_SR_LATIN: "Model nije vratio odgovor. Pokušajte ponovo ili preformulišite pitanje.",
    REFUSAL_SR_CYRILLIC: "Модел није вратио одговор. Покушајте поново или преформулишите питање.",
    REFUSAL_EN: "The model returned no answer. Try again or rephrase the question.",
}

# A whole answer that is nothing but "could not find it", in any wording. Small models write
# ungrammatical Serbian here ("Ne mogao sam da pronađem odgovor u dokumentima [1][2][3].") and cite
# passages they just said were irrelevant. Such an answer carries no facts, so it is replaced with the
# fixed sentence. Partial answers ("only the gross salary is given") never match: they must start with
# the refusal and contain no digits.
_PURE_REFUSAL = re.compile(
    r"^(ja )?(ne mogao|ne mogla|nisam mogao|nisam mogla|nisam uspeo|nisam uspela|ne mogu|nisam|nismo"
    r"|i could not|i couldn't|i cannot|i can't|could not|couldn't|cannot|can't)\b"
    r"[^.!?\d]{0,80}\b(pronac|pronas|pronadj|naci|nadj|find)[^.!?\d]{0,80}[.!]?$"
)


def is_english(question: str) -> bool:
    """Rough check: a Latin question with at least two common English function words."""
    return not CYRILLIC.search(question) and len(_ENGLISH_WORDS.findall(question)) >= 2


def _fixed_refusal(question: str) -> str:
    if is_english(question):
        return REFUSAL_EN
    return REFUSAL_SR_CYRILLIC if CYRILLIC.search(question) else REFUSAL_SR_LATIN


def is_pure_refusal(answer: str) -> bool:
    """The whole answer is one "could not find it" sentence (citations ignored), with no facts in it."""
    text = " ".join(CITATION.sub("", to_latin(answer)).lower().split()).translate(_FOLD).strip()
    return bool(_PURE_REFUSAL.match(text)) and is_refusal(answer)


def localize_refusal(question: str, answer: str) -> str:
    """Normalise refusals to one fixed, grammatical sentence in the question's language and script.

    An answer that is only a refusal ("Ne mogao sam da pronađem odgovor [1][2].") becomes the fixed
    sentence without citations. An English refusal to a Serbian question becomes the Serbian one.
    Answers with facts in them, including partial answers, are left alone."""
    if is_pure_refusal(answer):
        return _fixed_refusal(question)
    if is_english(question) or not _ENGLISH_REFUSAL.search(answer) or not is_refusal(answer):
        return answer
    return _fixed_refusal(question)


def cited_numbers(answer: str) -> set[int]:
    """Passage numbers cited as [1], [1][3] or [1, 3]."""
    return {int(n) for group in CITATION.findall(answer) for n in re.findall(r"\d+", group)}


def _drop_condition(match: re.Match) -> str:
    sentence = re.split(r"[.!?] (?=[a-z\[*•-])", match.string[:match.start()])[-1]
    return match[0] if _HEDGE.search(sentence) else ""


def _without_conditions(text: str) -> str:
    return _TRAILING_CONDITION.sub(_drop_condition, _LEADING_CONDITION.sub(r"\1", text))


def is_refusal(answer: str) -> bool:
    text = " ".join(to_latin(answer).lower().split()).translate(_FOLD)
    return bool(REFUSAL.search(_without_conditions(text)))


def answer_status(answer: str, source_count: int) -> tuple[bool, list[int]]:
    """Whether the answer answers the question, and which existing passages it cites.

    Answered means it cites at least one retrieved passage and does not say the answer is missing.
    """
    citations = sorted(n for n in cited_numbers(answer) if 1 <= n <= source_count)
    return bool(citations) and not is_refusal(answer), citations


def match_script(question: str, answer: str) -> str:
    """Models sometimes copy Cyrillic passages into a Latin answer. Serbian Cyrillic converts to
    Latin exactly, so a Latin question always gets a fully Latin answer. (Latin to Cyrillic is
    ambiguous, e.g. "nj", so Cyrillic questions rely on the prompt.)"""
    return answer if CYRILLIC.search(question) else to_latin(answer)


def format_source(hit: Hit) -> str:
    location = f", page {hit.page}" if hit.page else ""
    return f"{hit.filename}{location}{', transitional' if hit.transitional else ''}"


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] ({format_source(hit)})\n{hit.content}" for i, hit in enumerate(hits, start=1)
    )
    if note := cited_articles_note(question, hits):
        context += f"\n\n{note}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def answer(conn, question: str, k: int, mode: str = "vector", documents: list[int] | None = None) -> dict:
    started = time.perf_counter()
    query_embedding = llm.embed_query(conn, question) if mode != "keyword" else None
    hits = search(conn, question, query_embedding, candidate_count(k), mode, documents)
    retrieved = time.perf_counter()
    hits, rerank_usage = rerank(question, hits, k)
    reranked = time.perf_counter()

    if not hits:
        text, usage = "I could not find anything relevant in the uploaded documents.", {}
    else:
        text, usage = llm.chat(build_messages(question, hits))
        text = match_script(question, text) if text else NO_REPLY[_fixed_refusal(question)]
    text = localize_refusal(question, text)
    generated, unsupported, verified, check_usage = text, [], None, {}
    if settings.grounding_check and hits and not is_pure_refusal(text) and text not in NO_REPLY.values():
        if answer_status(text, len(hits))[1]:  # without a valid citation it is refused below, checked or not
            text, unsupported, verified, check_usage = grounding.verify(question, text, hits)
        if not answer_status(text, len(hits))[1]:
            text = _fixed_refusal(question)
    finished = time.perf_counter()
    answered, citations = answer_status(text, len(hits))
    # Removing "the address is not given" does not make a partial answer complete.
    answered = answered and not is_refusal(generated)

    return {
        "answer": text,
        "answered": answered,
        "citations": citations,
        "unsupported_claims": unsupported,
        # False: the check failed for some or all claims, which stayed in the answer. None: no check was made.
        "grounding_verified": verified,
        "sources": [
            {"n": i, "source": format_source(h), "chunk_id": h.chunk_id, "score": round(h.score, 4), "text": h.content}
            for i, h in enumerate(hits, start=1)
        ],
        "usage": {n: sum(u.get(n, 0) for u in (usage, rerank_usage, check_usage)) for n in usage | rerank_usage | check_usage},
        "latency_ms": round((finished - started) * 1000),
        "retrieval_ms": round((retrieved - started) * 1000),
        "rerank_ms": round((reranked - retrieved) * 1000),
        "generation_ms": round((finished - reranked) * 1000),
    }
