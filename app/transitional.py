"""Finds the transitional articles of amending laws at the end of a consolidated law."""
import re
from itertools import takewhile

from app.stemmer import stem_text
from app.text import for_search

# Fewer articles than this before a restart is a contract or a short document, not a consolidated law.
MIN_ARTICLES = 20

# The headings of CHUNK_HEADING in app/search.py, which imports this module; here the number and letter are separate.
_ARTICLE = re.compile(r"č(?:lan|l\.) (\d+)(\w*)\.?\s*(\(nastavak\))?")
# A line that starts like a law's title ("zakona" does not: contracts open with "Na osnovu Zakona o radu").
_TITLE = re.compile(r"^\W*(?:zakon(?:ik)?\b|(?P<contract>(?:\w+ ){0,3}ugovor\b|aneks\b))", re.MULTILINE)
_ANNEX = re.compile(r"^\W*aneks\b", re.MULTILINE)
# On stems, which are the same in every case and script; "odredab" is from "odredaba".
_QUESTION = re.compile(r"\b(?:prelazn|zavrsn) odreda?b\b")


def asks_about_transitional(query: str) -> bool:
    """Whether a question is about "prelazne odredbe" or "završne odredbe"."""
    return bool(_QUESTION.search(stem_text(for_search(query))))


def transitional_start(contents: list[str]) -> int | None:
    """Index of the chunk where article numbering restarts for good: the amending laws' own articles.
    An article quoted mid-law does not count, because the law's numbering resumes after it. Neither
    does a contract's annex, which restarts the numbering too but is the text in force."""
    texts = [for_search(content).lower() for content in contents]
    law, highest, start, after = set(), 0, None, 0
    article = previous = last = 0  # chunks where this article, the one before, and the law's last one begin
    for index, text in enumerate(texts):
        m = _ARTICLE.match(text)
        if not m or m.group(3):
            continue
        previous, article = article, index
        # Only numbers are compared: Cyrillic letters (2а, 2б, 2в, 2г) are not in Latin order.
        number = int(m.group(1))
        if start is not None:
            after += 1
            # An amending law with more articles than the law itself counts past `highest` too.
            if number <= highest or after >= MIN_ARTICLES:
                continue
            start = None
        if number < highest and len(law) >= MIN_ARTICLES:
            start, after, last = index, 0, previous
            continue
        law.add((number, m.group(2)))
        highest = max(highest, number)
    if start is None:
        return None
    title = _TITLE.search("\n".join(takewhile(lambda text: not _ARTICLE.match(text), texts)))
    # An annex's own title is in the chunks of the article before it: chunks are cut at article headings.
    if (title and title["contract"]) or _ANNEX.search("\n".join(texts[last:start])):
        return None
    return start


def store_transitional_start(conn, document_id: int, contents: list[str]) -> None:
    """Call in the transaction that writes the document's chunks. Without transitional articles the
    chunk count is stored (one past the last chunk), so NULL always means "not checked yet"."""
    start = transitional_start(contents)
    conn.execute("UPDATE documents SET transitional_from = %s WHERE id = %s",
                 (len(contents) if start is None else start, document_id))


def backfill_transitional_start(conn) -> None:
    for (document_id,) in conn.execute("SELECT id FROM documents WHERE transitional_from IS NULL").fetchall():
        rows = conn.execute("SELECT content FROM chunks WHERE document_id = %s ORDER BY chunk_index", (document_id,)).fetchall()
        store_transitional_start(conn, document_id, [content for (content,) in rows])
