import re
from dataclasses import dataclass

from app.references import article_numbers, cited_files
from app.stemmer import stem
from app.text import for_search
from app.transitional import asks_about_transitional

# Reciprocal Rank Fusion constant from the original paper (Cormack et al., 2009).
RRF_K = 60
# Each retriever fetches more candidates than we return, so fusion has something to work with.
CANDIDATE_MULTIPLIER = 4
# pgvector's default and maximum hnsw.ef_search. An index scan returns at most ef_search rows.
EF_SEARCH_DEFAULT, EF_SEARCH_MAX = 40, 1000

MODES = ("vector", "keyword", "hybrid")


@dataclass
class Hit:
    chunk_id: int
    filename: str
    page: int | None
    chunk_index: int
    content: str
    score: float
    transitional: bool = False  # an amending law's own article, not a rule of the law it amends


_SELECT = ("SELECT c.id, d.filename, c.page, c.chunk_index, c.content, {score} AS score, "
           "COALESCE(c.chunk_index >= d.transitional_from, FALSE) FROM chunks c JOIN documents d ON d.id = c.document_id")


def _in_scope(documents: list[int] | None) -> str:
    """SQL condition limiting a search to the selected documents (all documents when None)."""
    return "c.document_id = ANY(%(documents)s)" if documents else "TRUE"


def vector_search(conn, query_embedding, k: int, documents: list[int] | None = None) -> list[Hit]:
    ef_search = min(max(k, EF_SEARCH_DEFAULT), EF_SEARCH_MAX)
    conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(ef_search),))
    rows = conn.execute(
        _SELECT.format(score="1 - (c.embedding <=> %(q)s)")
        + f" WHERE {_in_scope(documents)} ORDER BY c.embedding <=> %(q)s LIMIT %(k)s",
        {"q": query_embedding, "k": k, "documents": documents},
    ).fetchall()
    return [Hit(*row) for row in rows]


# Question words that appear in almost every question but say nothing about the topic.
# (Words of 1-2 letters are dropped anyway.)
STOPWORDS = {
    "koliko", "koji", "koja", "koje", "kojeg", "kojem", "kojim", "kojoj", "kojih", "kako", "kada",
    "gde", "šta", "što", "zašto", "čemu", "kome", "koga", "može", "mogu", "sme", "ima", "imaju",
    "ili", "ako", "biti", "jeste", "nije", "ovog", "ovaj", "ova", "ovo", "taj", "neki", "neka",
}


def build_or_tsquery(query: str) -> str | None:
    """Turn a natural-language question into an OR tsquery of stems, so a chunk does not need every
    word to match and any grammatical form of a word matches the others.

    The index is built from stemmed Latin-script text, so the query is transliterated and stemmed the same way.
    """
    words = re.findall(r"\w+", for_search(query).lower())
    # Numbers are kept whatever their length: "član 62" is all about the 62.
    terms = dict.fromkeys(stem(w) for w in words if (len(w) > 2 or w.isdigit()) and w not in STOPWORDS)
    return " | ".join(terms) or None


def article_lookup(conn, query: str, k: int, documents: list[int] | None = None) -> list[Hit]:
    """Chunks of the articles a question names explicitly. Every chunk starts with its article heading."""
    numbers = article_numbers(query)
    if not numbers:
        return []
    rows = conn.execute(
        _SELECT.format(score="1.0")
        + f" WHERE c.search_text ~* %(pattern)s AND {_in_scope(documents)} ORDER BY c.document_id, c.chunk_index",
        {"pattern": rf"^[Čč](lan|l\.) ({'|'.join(numbers)})\.?(\s|$)", "documents": documents},
    ).fetchall()
    # Every indexed file, not only those in scope or with this article, so that a longer law name can win.
    filenames = {name for name, in conn.execute("SELECT filename FROM documents").fetchall()}
    hits = _from_cited_files(query, [Hit(*row) for row in rows], filenames)
    return _interleave(first_occurrences(hits), numbers)[:k]


def _article(hit: Hit) -> str | None:
    """The article number in the heading a chunk starts with."""
    m = CHUNK_HEADING.match(for_search(hit.content).lower())
    return m.group(1) if m else None


def _from_cited_files(query: str, hits: list[Hit], filenames: set[str]) -> list[Hit]:
    """Only the hits with a cited article, each from the statute the question names for that article.

    No matching file means no hits: the same article number in another law is not what was asked.
    """
    files = cited_files(query, filenames)
    return [h for h in hits if (n := _article(h)) in files and (files[n] is None or h.filename in files[n])]


def _interleave(hits: list[Hit], numbers: list[str]) -> list[Hit]:
    """Round-robin over (document, article) groups, so one long article cannot fill every slot."""
    groups: dict[tuple[str, str], list[Hit]] = {}
    for hit in hits:
        groups.setdefault((hit.filename, _article(hit)), []).append(hit)
    ordered = [groups[key] for key in sorted(groups, key=lambda key: numbers.index(key[1]))]
    longest = max(map(len, ordered), default=0)
    return [group[i] for i in range(longest) for group in ordered if i < len(group)]


# The heading a chunk starts with, on lower-case Latin text: "član 5", "čl. 5", "član 5. (nastavak)".
CHUNK_HEADING = re.compile(r"^č(?:lan|l\.) (\d+[a-z]?)\.?\s*(\(nastavak\))?")


def first_occurrences(hits: list[Hit]) -> list[Hit]:
    """Keep each article number's first occurrence per document, with its continuation chunks.

    Consolidated laws end with the transitional articles of the amending laws, which reuse low
    numbers ("Član 11." of the 2005 amendment). A question about "član 11" means the law's own
    article, so later articles with the same number are dropped. Hits must be in document order.
    """
    kept, last_index = [], {}
    for hit in hits:
        m = CHUNK_HEADING.match(for_search(hit.content).lower())
        if not m:
            continue
        key = (hit.filename, m.group(1))
        if not m.group(2) and key not in last_index:
            last_index[key] = hit.chunk_index
            kept.append(hit)
        elif m.group(2) and last_index.get(key) == hit.chunk_index - 1:
            last_index[key] = hit.chunk_index
            kept.append(hit)
    return kept


def named_article_ids(query: str, hits: list[Hit]) -> set[int]:
    """Chunk ids, among `hits`, of the articles a question names: what article_lookup() found."""
    named = _from_cited_files(query, hits, {h.filename for h in hits})
    return {h.chunk_id for h in first_occurrences(sorted(named, key=lambda h: (h.filename, h.chunk_index)))}


def cited_articles_note(query: str, hits: list[Hit]) -> str:
    """A line for the LLM when some articles the question cites are not among the hits, else ""."""
    filenames = {h.filename for h in hits}
    files = cited_files(query, filenames)
    # The law may be uploaded as "zakon.pdf", so when no filename matches it, do not claim that it is missing.
    unknown = [n for n, names in files.items() if names is not None and not names]
    found = {_article(h) for h in _from_cited_files(query, hits, filenames)}
    if found.issuperset(files.keys() - set(unknown)):
        return ""
    present = ", ".join(n for n in files if n in found) or "none"
    exempt = f" This does not apply to article {', '.join(unknown)}: check the passages for it." if unknown else ""
    return (f"Note: of the articles the question cites, the passages contain only: {present}. Say that the other "
            f"cited articles were not found. The same article number in another law is not the cited article.{exempt}")


def full_text_search(conn, query: str, k: int, documents: list[int] | None = None) -> list[Hit]:
    tsquery = build_or_tsquery(query)
    if tsquery is None:
        return []
    rows = conn.execute(
        _SELECT.format(score="ts_rank_cd(c.tsv, to_tsquery('simple', %(q)s))")
        + f" WHERE c.tsv @@ to_tsquery('simple', %(q)s) AND {_in_scope(documents)} ORDER BY score DESC, c.id LIMIT %(k)s",
        {"q": tsquery, "k": k, "documents": documents},
    ).fetchall()
    return [Hit(*row) for row in rows]


def keyword_search(conn, query: str, k: int, documents: list[int] | None = None) -> list[Hit]:
    """Exact matching: articles named in the question first, then full-text matches."""
    hits = {h.chunk_id: h for h in article_lookup(conn, query, k, documents)}
    for hit in full_text_search(conn, query, k, documents):
        hits.setdefault(hit.chunk_id, hit)
    return list(hits.values())[:k]


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Merge ranked lists by summing 1 / (k + rank). Rewards chunks that rank well in several retrievers."""
    scores: dict[int, float] = {}
    hits: dict[int, Hit] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            hits.setdefault(hit.chunk_id, hit)
    fused = sorted(scores, key=scores.get, reverse=True)
    return [Hit(**{**hits[cid].__dict__, "score": scores[cid]}) for cid in fused]


def _ranked(conn, query: str, query_embedding, k: int, mode: str, documents: list[int] | None) -> list[Hit]:
    """The top k chunks by relevance alone, transitional articles included."""
    if mode == "vector":
        # An article the question names is fetched whole, ahead of the semantic matches: similarity
        # alone may return only one chunk of a long article.
        hits = {h.chunk_id: h for h in article_lookup(conn, query, k, documents)}
        for hit in vector_search(conn, query_embedding, k, documents):
            hits.setdefault(hit.chunk_id, hit)
        return list(hits.values())[:k]
    if mode == "keyword":
        return keyword_search(conn, query, k, documents)
    if mode == "hybrid":
        candidates = k * CANDIDATE_MULTIPLIER
        # Both lists start with the articles the question names, so fusion cannot rank other chunks above them.
        return reciprocal_rank_fusion([
            _ranked(conn, query, query_embedding, candidates, "vector", documents),
            keyword_search(conn, query, candidates, documents),
        ])[:k]
    raise ValueError(f"Unknown search mode: {mode}")


def search(conn, query: str, query_embedding, k: int, mode: str = "vector", documents: list[int] | None = None) -> list[Hit]:
    """Retrieve the top k chunks. `documents` limits the search to those document ids (None = all).

    Transitional articles come after all other chunks, unless the question asks about them."""
    fetch = k
    hits = _ranked(conn, query, query_embedding, fetch, mode, documents)
    if asks_about_transitional(query):
        return hits
    # Even when fewer than `fetch` came back there may be more: an index scan limited to some documents
    # returns only the ones of theirs among the ef_search nearest chunks.
    while any(h.transitional for h in hits) and sum(not h.transitional for h in hits) < k and fetch < EF_SEARCH_MAX:
        fetch *= CANDIDATE_MULTIPLIER
        hits = _ranked(conn, query, query_embedding, fetch, mode, documents)
    # An article the question names keeps a place, though the last one, when only an amending law has that number.
    named = named_article_ids(query, hits)
    kept = [h for h in hits if h.transitional and h.chunk_id in named]
    ordinary = [h for h in hits if not h.transitional][:max(k - len(kept), 0)]
    return (ordinary + kept + [h for h in hits if h.transitional and h.chunk_id not in named])[:k]
