"""Deterministic parser for the articles and statutes a question cites, in Serbian or English."""
import re
from pathlib import Path

from app.stemmer import stem_text
from app.text import for_search

# Bounds the work for "čl. 1-999999999". More than any k, so an answer over a cut range always
# carries the note from search.cited_articles_note.
MAX_RANGE = 100

_HEAD = r"\b(?:član(?:ovima|ovi|ova|ove|om|a|u|e)?(?![^\W\d])|čl(?![^\W\d])\.?|articles?(?![^\W\d])|art\.)"
_CITATION = re.compile(rf"{_HEAD}\s*(?:(?:od|from)\s+)?")
_NUMBER = r"\d+(?:[a-z](?![^\W_]))?(?![^\W_])"
_FIRST = re.compile(_NUMBER)

# A later number in a list is not an article if it is a date, a decimal or counts something.
# shortcut: a fixed list of units and months, extend it when a new kind of quantity slips through.
_QUANTITY = (
    r"(?:dan(?:a|i|u|e|om|ima)?\b|mesec|nedelj|godin|sat[ia]?\b|čas|dinar|din\b|rsd\b|eur|evr|€|%|posto\b"
    r"|zarad|plat[aei]\b|zaposlen|radnik|radnic|januar|februar|mart|april|maj[au]?\b|jun|jul|avgust|septemb"
    r"|oktob|novemb|decemb|days?\b|weeks?\b|months?\b|years?\b|hours?\b|percent|employees?\b|january"
    r"|february|march|may\b|august|minut|sekund|opomen|puta?\b|osob|hiljad|milion|times\b|people\b|warnings?\b)"
)
_ADJECTIVE = r"(?:(?:radn|kalendarsk|uzastopn|pun|working|calendar|business|consecutive)\w*\s+)?"
_NEXT = re.compile(
    rf"\.?\s*(?P<sep>[-–—]|,?\s*\b(?:kao i|i|ili|te|and|or|do|to)(?![^\W\d])|,?\s*&|,)"
    rf"\s*(?P<head>{_HEAD}\s*)?(?P<number>{_NUMBER})"
    # The quantity may follow a decimal or a range: "2,5 zarade", "3 do 5 dana".
    rf"(?![.:/]\d|\.\s+\d|(?:(?:,|\s*(?:[-–—]|do\b|to\b)\s*)\d+)*\.?\s*{_ADJECTIVE}{_QUANTITY})"
)

# "član 36 i 30 <word>": after a singular head the next number usually counts the word, so it is an
# article only before punctuation or one of these. Plural heads ("članovi", "čl.") announce a list.
# shortcut: a verb missing here drops the later article, extend it when a real question needs one.
_SINGULAR = re.compile(r"(?:član(?:a|u|om|e)?|article)(?![^\W\d])")
_AFTER_ARTICLE = re.compile(
    r"\.?\s*(?:$|[^\w\s%€$]|(?:i|ili|te|kao|do|and|or|to|of|in|under|st|t|al|je|su|se)\b|stav|tač|zakon|ugovor"
    r"|aneks|pravilnik|ustav|statut|ov(?:og|ih)\b|tog\b|ist(?:og|ih)\b|propis|kaž|uređ|predvi|reguli|navod|određ"
    r"|utvrđ|definiš|govor|važ|odnos|primenj|garant|say|state|provide|appl|regulate|require|mean)"
)

_LATIN = "abcdefghijklmnopqrstuvwxyz"
_AZBUKA = "abvgdezijklmnoprstufhcqwxy"  # Serbian laws often go 36a, 36b, 36v, 36g


def _expand(start: str, end: str) -> list[str]:
    """Articles from start to end, at most MAX_RANGE numbers; none for a reversed range. May repeat."""
    first, last = (int(re.match(r"\d+", n).group()) for n in (start, end))
    if last < first:
        return []
    if first == last and start[-1].isalpha() and end[-1].isalpha():
        spans = [abc[abc.index(start[-1]):abc.index(end[-1]) + 1] for abc in (_LATIN, _AZBUKA)]
        # "a-d" fits both alphabets, so take both: a number the law does not have matches nothing.
        return [f"{first}{x}" for span in spans if len(span) <= 10 for x in span] or [start, end]
    if last - first >= MAX_RANGE:
        return [start, *map(str, range(first + 1, first + MAX_RANGE))]
    return [start, *map(str, range(first + 1, last + 1)), end]


def article_numbers(query: str) -> list[str]:
    """Article numbers the question cites, without duplicates, in the order asked.

    Only numbers that follow "član", "čl." or "article" count, so stav and tačka numbers are never read.
    """
    text = for_search(query).lower()
    found: list[str] = []
    for citation in _CITATION.finditer(text):
        number = _FIRST.match(text, citation.end())
        if not number:
            continue
        singular = _SINGULAR.match(text, citation.start())
        numbers, last, pos = [number.group()], number.group(), number.end()
        while item := _NEXT.match(text, pos):
            sep, number = item["sep"].lstrip(", "), item["number"]
            if singular and not item["head"] and not _AFTER_ARTICLE.match(text, item.end()):
                break
            if sep in ("-", "–", "—", "do", "to"):
                numbers.pop()
                numbers += _expand(last, number)
            else:
                numbers.append(number)
            last, pos = number, item.end()
        found += numbers
    return list(dict.fromkeys(found))


_ENGLISH_STATUTE = (
    r"\b(?:law\s+on\s+\w+|(?!(?:the|this|that|which|what|a|new|current|applicable|same|serbian|by|of|in|under|per)\b)"
    r"[^\W\d]+\s+(?:law|code)\b)"
)
# "Zakon o izmenama i dopunama Zakona o radu" is one statute, not also "Zakon o radu".
# shortcut: other adjective names and abbreviations ("ZOR") are not recognised, add them here when questions use them.
_STATUTE = re.compile(
    r"\bzakon(?:ik)?(?:a|u|om)?\s+o\s+(?:izmen\w*\s+(?:i\s+dopun\w*\s+)?zakon\w*\s+o\s+)?\w+"
    r"|\b(?:porodi[čc]n|krivi[čc]n|carinsk)\w*\s+zakon(?:ik)?(?:a|u|om)?\b|\bustav(?:a|u|om)?\b|" + _ENGLISH_STATUTE
)
# Stems that follow the statute's name in a filename: "zakon_o_radu_precisceni_tekst.pdf".
_EDITION = {"rs", "republik", "srb", "sl", "sluzben", "preciscen", "konsolidovan", "tekst"}
# "član 5 ugovora": an article of a document that is not a statute.
_OTHER_ARTICLE = re.compile(
    rf"{_NUMBER}\.?\s+(?:stav\w*\s+\d+\.?\s+)?(?:of\s+the\s+)?(?:ugovor|aneks|pravilnik|contract|agreement|annex)")


def statute_stems(query: str) -> list[list[str]]:
    """For each statute the question names, the stems of the question from that name on.

    Where the name ends is left to files_named, which knows the filenames.
    """
    text = for_search(query).lower()
    return [stem_text(text[match.start():]).split() for match in _STATUTE.finditer(text)]


def names_english_statute(query: str) -> bool:
    return bool(re.search(_ENGLISH_STATUTE, for_search(query).lower()))


def filename_statute(filename: str) -> list[str]:
    """Stems of the statute a file is named after ("01_zakon_o_radu_2024.pdf" -> zakon o rad), or []."""
    name = re.sub(r"[\W_]+", " ", for_search(Path(filename).stem).lower()).lstrip(" 0123456789")
    match = _STATUTE.match(name)
    if not match:
        return []
    stems, start = stem_text(name).split(), len(match.group().split())
    end = next((i for i, s in enumerate(stems) if i >= start and (s in _EDITION or re.search(r"\d", s))), len(stems))
    return stems[:end]


def files_named(statute: list[str], filenames: set[str]) -> set[str]:
    """Files whose whole statute name starts the given stems; the longest name wins.

    shortcut: a law missing from the index whose name extends an indexed one ("Zakon o osiguranju
    depozita" / "Zakon o osiguranju") matches the shorter; needs a list of statute names to tell.
    """
    lengths = {f: len(name) for f in filenames if (name := filename_statute(f)) and statute[:len(name)] == name}
    return {f for f, length in lengths.items() if length == max(lengths.values())}


def cited_files(query: str, filenames: set[str]) -> set[str] | None:
    """The files whose articles the question can mean, or None (any file) when it names no statute."""
    statutes = statute_stems(query)
    if not statutes:
        return None
    named = set().union(*(files_named(statute, filenames) for statute in statutes))
    text = for_search(query).lower()
    # "zakona ... iz 2024" picks that edition when the filenames tell editions apart.
    years = re.findall(r"\b(?:iz|from)\s+((?:19|20)\d\d)\b", text)
    named = {f for f in named if any(year in f for year in years)} or named
    if _OTHER_ARTICLE.search(text):
        named |= {f for f in filenames if not filename_statute(f)}
    return named
