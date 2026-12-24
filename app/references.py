"""Deterministic parser for the articles and statutes a question cites, in Serbian or English."""
import re
from pathlib import Path

from app.stemmer import stem, stem_text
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
    r"|february|march|may\b|august|minut|sekund|opomen|puta?\b|osob|hiljad|milion|times\b|people\b|ljudi\b|warnings?\b)"
)
_ADJECTIVE = r"(?:(?:radn|kalendarsk|uzastopn|pun|working|calendar|business|consecutive)\w*\s+)?"
_NEXT = re.compile(
    rf"\.?\s*(?P<sep>[-–—]|,?\s*\b(?:kao i|i|ili|te|and|or|do|to)(?![^\W\d])|,?\s*&|,)"
    rf"\s*(?P<head>{_HEAD}\s*)?(?P<number>{_NUMBER})"
    # The quantity may follow a decimal or a range: "2,5 zarade", "3 do 5 dana".
    rf"(?![.:/]\d|\.\s+\d|(?:(?:,|\s*(?:[-–—]|do\b|to\b)\s*)\d+)*\.?\s*{_ADJECTIVE}{_QUANTITY})"
)

# "član 36 i 30 <word>": after a singular head the next number usually counts the word, so it is an
# article only if it follows on (36 i 37), or before punctuation, a statute or one of these words.
# Serbian verbs are told from counted nouns by their ending: "štite", "propisuju", but "svedoka".
# Plural heads ("članovi", "čl.") announce a list.
_SINGULAR = re.compile(r"(?:član(?:a|u|om|e)?|article)(?![^\W\d])")
_AFTER_ARTICLE = re.compile(
    r"\.?\s*(?:$|[^\w\s%€$]|(?:kao|do|and|or|to|of|in|under|st|t|al)\b|[^\W\d]*(?:[eiu]|no)\b"
    r"|stav|tač|zakon|ugovor|aneks|pravilnik|ustav|statut|ov(?:og|ih)\b|tog\b|ist(?:og|ih)\b"
    r"|say|state|provide|appl|regulate|require|mean)"
)
# "član 36 i 3 kopije": after 2, 3 and 4 a counted noun can end in -e, like a verb.
_PAUCAL = re.compile(r"\s*(?!(?:\w*uje|kaže|te|je|se)\b)[^\W\d]+e\b")

# "stav 2", "st. 2", "tačka 3" after an article; more numbers may follow ("st. 1, 2 i 3").
_PARAGRAPH = re.compile(
    r"\.?\s*,?\s*(?:(?:i|ili|and|or)\s+)?(?:stav\w*|st|tač\w*|t|al|alinej\w*|paragraphs?)\b\.?\s*(\d+)(?![^\W_])")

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


def _is_article(text: str, item: re.Match, last: str, statute_starts: set[int]) -> bool:
    """Whether a later number after a singular head is an article, not a count of the next word."""
    number, end = int(re.match(r"\d+", item["number"]).group()), item.end()
    previous = int(re.match(r"\d+", last).group())
    if number == previous + 1 or re.compile(r"\.?\s*").match(text, end).end() in statute_starts:
        return True
    if number in (2, 3, 4) and _PAUCAL.match(text, end):
        return False
    return bool(_AFTER_ARTICLE.match(text, end))


def _citations(query: str) -> list[tuple[list[str], int, int]]:
    """Each citation in the question: its article numbers, and where it starts and ends in the text."""
    text = for_search(query).lower()
    statute_starts = {start for start, _, _ in _statutes(query)}
    citations = []
    for citation in _CITATION.finditer(text):
        number = _FIRST.match(text, citation.end())
        if not number:
            continue
        singular = _SINGULAR.match(text, citation.start())
        numbers, last, pos = [number.group()], number.group(), number.end()
        paragraph = None  # the last stav or tačka number, while reading a list of those
        while True:
            if stav := _PARAGRAPH.match(text, pos):
                paragraph, pos = int(stav[1]), stav.end()
                continue
            if not (item := _NEXT.match(text, pos)):
                break
            sep, number = item["sep"].lstrip(", "), item["number"]
            is_range = sep in ("-", "–", "—", "do", "to")
            if paragraph is not None and not item["head"]:
                value = int(re.match(r"\d+", number).group())
                # "član 36 st. 2 i 37" goes back to articles, "član 36 st. 2 i 3" does not.
                # shortcut: told apart by size, so "član 9 tačka 3 i 12" reads 12 as an article.
                if is_range or value < 10 or value <= paragraph + 1 or value <= int(re.match(r"\d+", last).group()):
                    paragraph, pos = value, item.end()
                    continue
            if singular and not item["head"] and not _is_article(text, item, last, statute_starts):
                break
            if is_range and paragraph is None:
                numbers.pop()
                numbers += _expand(last, number)
            else:
                numbers.append(number)
            last, pos, paragraph = number, item.end(), None
        citations.append((numbers, citation.start(), pos))
    return citations


def article_numbers(query: str) -> list[str]:
    """Article numbers the question cites, without duplicates, in the order asked.

    Only numbers that follow "član", "čl." or "article" count, so stav and tačka numbers are never read.
    """
    return list(dict.fromkeys(n for numbers, _, _ in _citations(query) for n in numbers))


_ENGLISH_STATUTE = (
    r"\b(?:law\s+on\s+\w+|(?!(?:the|this|that|which|what|a|new|current|applicable|same|serbian|by|of|in|under|per)\b)"
    r"[^\W\d]+\s+(?:law|code)\b)"
)
# "radnog zakona", "Krivičnog zakonika": adjectives in -n or -sk, but not "navedenog" or "spornog zakona".
_ADJECTIVE_STATUTE = (
    r"\b(?!(?:srpsk|sporn|predmetn|jedn|posebn|trenutn|aktueln|relevantn|glavn|osnovn)(?:i|og|om|im)\b)"
    r"[^\W\d]*(?:[^\W\daeiou]n|sk|porodicn|krivicn)(?:i|og|om|im)\s+zakon(?:ik)?(?:a|u|om)?\b(?!\s+o\b)"
)
# "Zakon o izmenama i dopunama Zakona o radu" is one statute, not also "Zakon o radu".
_STATUTE = re.compile(
    r"\bzakon(?:ik)?(?:a|u|om)?\s+o\s+(?:izmen\w*\s+(?:i\s+dopun\w*\s+)?zakon\w*\s+o\s+)?\w+"
    r"|" + _ADJECTIVE_STATUTE + r"|\bustav(?:a|u|om)?\b|" + _ENGLISH_STATUTE
)
# "ZOR", "ZOR-a", "KZ": matched on the original case. Capitalised "ZA..." is an emphasised word.
_ABBREVIATION = re.compile(r"\b(?:Z(?!A)[A-ZČĆŠŽĐ]{1,5}|[KPC]Z|GDPR)\b")
# shortcut: only the English names questions use most, add a law here when its articles are not pinned.
_ENGLISH_NAMES = {
    "labour": "zakon o radu", "labor": "zakon o radu", "family": "porodični zakon", "criminal": "krivični zakonik",
    "obligations": "zakon o obligacionim odnosima",
}
# Stems that follow the statute's name in a filename: "zakon_o_radu_precisceni_tekst.pdf".
_EDITION = {"rs", "republik", "srb", "sl", "sluzben", "preciscen", "konsolidovan", "tekst"}
# "član 5 ugovora": an article of a document that is not a statute. Matched where the citation ends.
_DOCUMENT = re.compile(r"\.?\s*(?:of\s+the\s+)?(?:ugovor|aneks|pravilnik|contract|agreement|annex)")
# What may stand between an article and its statute: "član 36 stav drugi Zakona o radu".
_BEFORE_STATUTE = re.compile(r"\.?\s*(?:(?:of|the|under)\s+)*(?:(?!(?:i|a|ili|and|or)\b)[^\W\d]+\s+){0,2}")
_JOINED = re.compile(r"(?:,|\b(?:i|ili|and|or))\s*(?:the\s+)?$")


def _statutes(query: str) -> list[tuple[int, int, list[str]]]:
    """Where each statute the question names starts and ends, and the stems from that name on."""
    original = for_search(query)
    text = original.lower()
    found = [(m.start(), m.end(), stem_text(text[m.start():]).split()) for m in _STATUTE.finditer(text)]
    if not original.isupper():
        found += [(m.start(), m.end(), ["".join(map(stem, m.group()))]) for m in _ABBREVIATION.finditer(original)]
    return sorted(found)


def statute_stems(query: str) -> list[list[str]]:
    """For each statute the question names, the stems of the question from that name on.

    Where the name ends is left to files_named, which knows the filenames. An abbreviation is one stem.
    """
    return [stems for _, _, stems in _statutes(query)]


def filename_statute(filename: str) -> list[str]:
    """Stems of the statute a file is named after ("01_zakon_o_radu_2024.pdf" -> zakon o rad), or []."""
    name = re.sub(r"[\W_]+", " ", for_search(Path(filename).stem).lower()).lstrip(" 0123456789")
    match = _STATUTE.match(name)
    if not match:
        return []
    stems, start = stem_text(name).split(), len(match.group().split())
    end = next((i for i, s in enumerate(stems) if i >= start and (s in _EDITION or re.search(r"\d", s))), len(stems))
    return stems[:end]


def _abbreviations(filename: str) -> set[str]:
    """What the law in a file may be called for short: "zakon_o_radu.pdf" -> zor, zr; "ZOR_2024.pdf" -> zor."""
    if stems := filename_statute(filename):
        return {"".join(s[0] for s in stems), "".join(s[0] for s in stems if len(s) > 2)}
    return set(re.findall(r"[^\W\d_]+", stem_text(Path(filename).stem.replace("_", " ")))[:1])


def _translated(statute: list[str]) -> list[str]:
    """Serbian stems of an English statute name ("labour law", "law on labour"), or []."""
    on = statute[:2] == ["law", "on"]
    if on and statute[3:4] == ["records"]:  # the Law on Labour Records is another law
        return []
    word = "".join(statute[2:3] if on else statute[:1])
    return stem_text(_ENGLISH_NAMES.get(word, "")).split()


def files_named(statute: list[str], filenames: set[str]) -> set[str]:
    """Files whose whole statute name starts the given stems; the longest name wins.

    shortcut: a law missing from the index whose name extends an indexed one ("Zakon o osiguranju
    depozita" / "Zakon o osiguranju") matches the shorter; needs a list of statute names to tell.
    """
    if len(statute) == 1 and (short := {f for f in filenames if statute[0] in _abbreviations(f)}):
        return short
    lengths = {f: len(name) for f in filenames if (name := filename_statute(f)) and statute[:len(name)] == name}
    if lengths:
        return {f for f, length in lengths.items() if length == max(lengths.values())}
    if translated := _translated(statute):
        return files_named(translated, filenames)
    if statute[1:2] == ["zakon"]:  # "radni zakon" is "zakon o radu"
        return {f for f in filenames
                if len(name := filename_statute(f)) == 3 and name[:2] == ["zakon", "o"] and statute[0].startswith(name[2])}
    return set()


def cited_files(query: str, filenames: set[str]) -> dict[str, set[str] | None]:
    """For each article the question cites, the files it can be in, or None (any file) if no statute is named."""
    citations, statutes = _citations(query), _statutes(query)
    if not statutes:
        return dict.fromkeys(article_numbers(query))
    text = for_search(query).lower()

    # "član 36 Zakona o radu i Zakona o porezu" means both, so statutes joined like that form one group.
    groups = [[statutes[0]]]
    for previous, statute in zip(statutes, statutes[1:]):
        between = text[previous[1]:statute[0]]
        forms = {"".join(re.findall(r"\b(?:zakon|ustav)\w*", text[s[0]:s[1]])[:1]) for s in (previous, statute)}
        if len(forms) == 1 and _JOINED.search(between) and not _CITATION.search(between):
            groups[-1].append(statute)
        else:
            groups.append([statute])

    def files_of(index: int) -> set[str]:
        group = groups[index]
        named = set().union(*(files_named(stems, filenames) for _, _, stems in group))
        # "zakona ... iz 2024" picks that edition when the filenames tell editions apart.
        near = text if len(groups) == 1 else text[group[0][0]:groups[index + 1][0][0] if index + 1 < len(groups) else None]
        years = re.findall(r"\b(?:iz|from)\s+((?:19|20)\d\d)\b", near)
        return {f for f in named if any(year in f for year in years)} or named

    files: dict[str, set[str]] = {}
    for numbers, start, end in citations:
        if _DOCUMENT.match(text, end):
            own = {f for f in filenames if not filename_statute(f)}
        else:
            before = [i for i, group in enumerate(groups) if group[0][0] < start]
            after = [i for i, group in enumerate(groups) if group[0][0] >= end]
            attached = after and _BEFORE_STATUTE.fullmatch(text, end, groups[after[0]][0][0])
            own = files_of(after[0] if attached or not before else before[-1])
        for number in numbers:
            files[number] = files.get(number, set()) | own
    return files
