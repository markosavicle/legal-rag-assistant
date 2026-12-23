"""Split a legal text into chunks that each belong to one article and name the headings above it.

How _articles() classifies a line, in this order:
1. Article heading: "Član 5", "ČLAN 5", "Čl. 5", optionally with a title on the same line ("Član 6. Naslov").
   A titled one is rejected when it cites another act (_CITED) or continues the line above it (_continues()).
2. Structural heading: deo, glava, odeljak, a Roman number or "3. Title" (_LEVELS), unless it is a list item
   (_is_list_item()). It counts only when an article follows it with no other text in between.
3. Anything else is text of the current article.
A line wrongly taken for text only loses a breadcrumb; one wrongly taken for a heading is cited as the wrong
article. So when in doubt, a rule should answer "text".
"""
import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass
from os.path import commonprefix

from app.text import to_latin

# Serbian legislation is structured as "Član 1", "Član 2a" (or Cyrillic "Члан 1.") on their own lines,
# sometimes followed by footnote asterisks marking amendments ("Član 111.*").
# The asterisk may be separated by a space ("Члан 147. *"). "ČLAN 5", "Čl. 7" and "Član 6. Naslov" also occur.
_HEADING = r"(?:Č(?:lan|LAN|[lL]\.)|Ч(?:лан|ЛАН|[лЛ]\.))[ \t]+\d+[a-zA-Zа-я]?\.?"
_UPPER = "A-ZČĆŠĐŽЀ-Я"
# What follows the number when a wrapped sentence cites another act: "Član 36. Zakona o radu", "Krivičnog zakonika".
_CITED = (
    r"(?i:(?:zakon(?:a|ika)|ustava|pravilnika|uredbe|ugovora|statuta|konvencije|direktive|poslovnika|kodeksa|aneksa"
    r"|sporazuma|odluke o|stav[aou]?|tačk[aeiu]|\w*(?:[^\Wl]og|eg|ih)"
    r"|закон(?:а|ика)|устава|правилника|уредбе|уговора|статута|конвенције|директиве|пословника|кодекса|анекса"
    r"|споразума|одлуке о|став[аоу]?|тачк[аеиу]|\w*(?:[^\Wл]ог|ег|их))\b)"
)
# A title is short, starts with a capital and does not end like a sentence, nor in a verb ("primenjuje se").
# "..." is a table of contents line.
_TITLE = rf"(?!{_CITED}|[^\n]*(?:\.\.\.| (?:se|je|su|će|се|је|су|ће)[ \t]*$))[{_UPPER}](?:[^\n|›⟨⟩]{{0,99}}[^\n|›⟨⟩.;,:\s])?"
ARTICLE_HEADING = re.compile(
    rf"^[ \t]*({_HEADING})[ \t]*\**(?:[ \t]+(?:[-–—][ \t]+)?(?P<title>{_TITLE}))?[ \t]*$", re.MULTILINE)

# Headings above the articles, highest level first, matched on a Latin copy of the line, where the
# Cyrillic Х that texts use for the Roman X becomes H.
_ROMAN_NUMBER = "[IVXLHІ]+"
_ORDINAL = rf"(?:{_ROMAN_NUMBER}|\d{{1,2}}|(?i:prv|drug|treć|četvrt|pet|šest|sedm|osm|devet|deset)(?i:[iao]))"
_LEVELS = [
    re.compile(rf"(?=[{_UPPER}\d])(?:(?i:{noun}) {_ORDINAL}|{_ORDINAL}\.? (?i:{noun}))(?P<title>[.:]?(?: [-–—])? {_TITLE})?\.?")
    for noun in ("deo|dio", "glava", "odeljak")
] + [
    re.compile(rf"{_ROMAN_NUMBER}(?P<title>\.?(?: [-–—])? {_TITLE})?\.?"),
    re.compile(rf"\d{{1,2}}\. ?(?P<title>{_TITLE})"),
]
ROMAN, NUMBERED, SUBTITLE = 3, 4, 5
_CLOSING = re.compile(r"(?=[A-Z])(?i:(?:prelazne|završne)(?: i (?:prelazne|završne))? odredbe)")

# "(2)", "2)" or "tačka 2)" opening a line, unless the line only continues a reference ("tačka 2) ovog zakona").
_CLAUSE = re.compile(r"^[ \t]*(\(\d{1,2}\)|(?:(?:[Tt]ačka|[Тт]ачка)[ \t]+)?\d{1,2}\))"
                     r"(?!\s*(?:[,.;)]|(?:i|ili|do|ovoga?|stava|člana|zakona|и|или|до|овога?|става|члана|закона)\b))",
                     re.MULTILINE)
# A point "2)" is over once a new paragraph starts after a full stop.
_NEW_PARAGRAPH = re.compile(rf"\.\s*\n\s*[{_UPPER}]")
# The words a line ends with when its sentence must go on ("U skladu sa").
_PREPOSITION = re.compile(r"\b(?:sa|u|o|od|na|iz|po|za|i|ili|prema|kao)$", re.IGNORECASE)

# Preferred break points, best first.
SEPARATORS = ("\n\n", ". ", "\n", " ")


@dataclass(frozen=True)
class Chunk:
    start: int  # offset in the normalised document text, used to find the page
    text: str


def normalize(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _level(line: str) -> int | None:
    """Index in _LEVELS of a structural heading line, None for any other line."""
    for level, pattern in enumerate(_LEVELS):
        if m := pattern.fullmatch(to_latin(line)):
            if level == NUMBERED and ":" in line:  # "2. Zaposlena: Ana Jović"
                return None
            # "I Poslodavac ..." is more often the conjunction than chapter one.
            if level == ROMAN and line.startswith("I ") and not line.isupper():
                return None
            return level
    return None


def _new_parents(previous: tuple[str, ...], current: tuple[str, ...]) -> tuple[str, ...]:
    """The headings that stand between two articles with these parents."""
    return current[len(commonprefix([previous, current])):]


def _ends_sentence(line: str) -> bool:
    return line.rstrip("*\"'“”»]").endswith((".", "!", "?", ":", ";", ")"))


def _continues(text: str, m: re.Match, before: str) -> bool:
    """Whether the line `m` ("Član 7. Republika Srbija garantuje") goes on with the sentence of the line before it."""
    if not before or _ends_sentence(before) or text.endswith("\n\n", 0, m.start()):
        return False
    after = text[m.end() + 1:m.end() + 3]
    return bool(_PREPOSITION.search(to_latin(before))) or after[:1].islower() and after[1:] != ")"  # "a)" opens a list


def _is_list_item(number: int, item: int | None, before: str, in_article: bool, numbered: bool) -> bool:
    """Whether "N. Laptop" is an item of a list in the text rather than the title of a section."""
    # shortcut: "2. Title" right after an empty section "1. Title" is taken for a list too.
    if before.endswith(":") or item == number - 1:
        return True
    # Section 1 opens a chapter. Inside an article, "1." is a list when it follows an unfinished sentence
    # or when the chapter already has numbered sections.
    return number == 1 and in_article and (numbered or not _ends_sentence(before))


def _articles(text: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """(start, end, parent headings) of the preamble and of each article, without the heading lines between them."""
    articles, start, parents = [], 0, ()
    path: dict[int, str] = {}  # current heading of each level, highest first
    block: list[tuple[int, int]] = []  # (offset, level) of the headings directly above the current line
    item, before = None, ""  # last "N." seen since the last article or chapter; the previous line if it was text
    for m in re.finditer(r"\S[^\n]*", text):
        line = m.group().rstrip()
        heading = ARTICLE_HEADING.match(line)
        if heading and not (heading["title"] and _continues(text, m, before)):
            new = _new_parents(parents, tuple(path.values()))
            # A repeated heading would not be restored by rebuild_text(), so it stays in the previous article.
            articles.append((start, block[-len(new)][0] if new else m.start(), parents))
            start, parents = m.start(), tuple(path.values())
            path.pop(SUBTITLE, None)  # it belongs to one article only
            block, item, before = [], None, ""
            continue
        level = _level(line)
        if number := re.match(r"(\d{1,2})\. ?\D", line):
            in_article = bool(articles) and not block
            if level == NUMBERED and _is_list_item(int(number[1]), item, before, in_article, NUMBERED in path):
                level = None
            item = int(number[1])
        if block and block[-1][1] <= ROMAN:
            above = block[-1][1]
            joined = f"{path[above]} {line}"
            wraps = level is None or level == above == ROMAN and line.startswith("I ")
            match = _LEVELS[above].fullmatch(to_latin(path[above]))
            bare = match and not match["title"]
            if wraps and (bare or line.isupper()) and _level(joined) == above:
                path[above] = joined  # "GLAVA II / ZARADA", or a long heading wrapped onto a second line
                continue
        if level is None and _CLOSING.fullmatch(to_latin(line)):
            level = 0
        if level is None and block and block[-1][1] <= ROMAN and re.fullmatch(_TITLE, line):
            level = SUBTITLE  # "VIII ZARADA / Pojam zarade / Član 104"
        if block and (level is None or level <= block[-1][1]):
            path = {k: v for k, v in path.items() if k < block[0][1]}  # no article follows: they stay in the text
            block = []
        if level is not None:
            path = {k: v for k, v in path.items() if k < level} | {level: line}
            block.append((m.start(), level))
            if level <= ROMAN:
                item = None
        before = line if level is None else ""
    return [*articles, (start, len(text), parents)]


def split_articles(text: str) -> list[str]:
    """Split a legal text on article headings so a chunk never mixes two articles."""
    parts = [text[a:b].strip() for a, b, _ in _articles(text)]
    return [p for p in parts if p]


def chunk_spans(text: str, size: int = 800, overlap: int = 150) -> list[tuple[int, int]]:
    """(start, end) spans of at most `size` characters with `overlap` characters of shared context.

    Cuts prefer paragraph, then sentence, then line, then word boundaries in the back half of the window.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in SEPARATORS:
                cut = window.rfind(sep)
                if cut > size // 2:
                    end = start + cut + len(sep)
                    break
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        if end >= len(text):
            break
        # Start on a word: the one the overlap begins in, or the next one if that would not move forward.
        words = [start + m.start() for m in re.finditer(r"(?<=\s)\S", text[start:end + 1])]
        target = max(end - overlap, start + 1)
        start = max((w for w in words if w <= target), default=min(words, default=target))
    return spans


def _clauses(article: str) -> list[tuple[int, str]]:
    """(offset, marker) of every place where the explicitly numbered clause changes; "" is no clause."""
    events = [(m.end() - 1, "") for m in _NEW_PARAGRAPH.finditer(article)]
    events += [(m.start(1), m[1]) for m in _CLAUSE.finditer(article)]
    changes, paragraph = [(0, "")], ""
    for offset, marker in sorted(events):
        if marker.startswith("("):  # "(2)" lasts until "(3)", also after its points
            paragraph = marker
        changes.append((offset, marker or paragraph))
    return changes


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    text = normalize(text)
    return [text[s:e] for s, e in chunk_spans(text, size, overlap)]


def chunk_document(text: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Chunk a whole document article by article.

    When a long article needs several chunks, the later ones are prefixed with the article
    heading, so every chunk says which article it belongs to (for citations and keyword search).
    The second line of each chunk names the headings above the article: "⟨VIII ZARADA › 3. Minimalna zarada⟩",
    and in later chunks the numbered clause they start in: "⟨VIII ZARADA › (2)⟩", or "⟨(2)⟩" without headings.
    """
    text = normalize(text)
    chunks: list[Chunk] = []
    for a, b, parents in _articles(text):
        article = text[a:b].rstrip()
        match = ARTICLE_HEADING.match(article)
        clauses = _clauses(article)
        for i, (s, e) in enumerate(chunk_spans(article, size, overlap)):
            first, newline, rest = article[s:e].partition("\n")
            crumbs = parents
            if i > 0 and match:
                first, newline, rest = match[1], "\n", article[s:e]
                first += " (наставак)" if first.startswith("Ч") else " (nastavak)"
                if clause := clauses[bisect_right(clauses, s, key=lambda c: c[0]) - 1][1]:
                    crumbs = (*parents, clause)
            if crumbs:
                first += f"\n⟨{' › '.join(crumbs)}⟩"
            chunks.append(Chunk(a + s, first + newline + rest))
    return chunks


def text_hash(text: str) -> str:
    """SHA-256 of the text with line endings and whitespace normalised: a CRLF and an LF copy of the
    same document, or a re-saved one, hash the same even though their bytes differ."""
    return hashlib.sha256(" ".join(normalize(text).split()).encode()).hexdigest()


# Used by scripts/rechunk.py and by app/db.py to rebuild a document's text from its chunks.
_CONTINUATION = re.compile(rf"^{_HEADING}[ \t]*\((?:nastavak|наставак)\)\n")
_BREADCRUMB = re.compile(rf"({_HEADING}[^\n]*)\n⟨([^\n]*)⟩(?=\n|$)")
# The only headings that chunks stored before breadcrumbs were split on.
_OLD_HEADING = re.compile(r"[ \t]*(?:Član|Члан)[ \t]+\d+[a-zA-Zа-я]?\.?[ \t]*\**[ \t]*$", re.MULTILINE)


def overlap(previous: str, current: str) -> int:
    """Length of the longest prefix of `current` that `previous` ends with."""
    for n in range(min(len(previous), len(current)), 0, -1):
        if previous.endswith(current[:n]):
            return n
    return 0


def rebuild_text(chunks: list[tuple[int | None, str]]) -> tuple[str, list[int], list[int | None]]:
    """Document text from (page, content) chunks in order, plus each old chunk's start offset and page."""
    text, starts, pages = "", [], []
    previous, parents = None, ()
    for page, content in chunks:
        crumb = _BREADCRUMB.match(content)
        if crumb:
            content = crumb[1] + content[crumb.end():]
        body = _CONTINUATION.sub("", content, count=1)
        shared = overlap(previous or "", body)
        heading = body == content and ARTICLE_HEADING.match(content)
        # An old chunk of unsplit text can start at a heading like "ČLAN 5" by chance: then it overlaps the previous
        # one. A real overlap is never a whole chunk; that is the same short article standing there twice.
        starts_article = heading and (
            crumb or _OLD_HEADING.match(content) or not len(heading[0]) < shared < min(len(previous or ""), len(body)))
        if previous is not None and not starts_article:
            # A continuation (labelled, or of text before the first article): drop the shared part.
            starts.append(len(text) - shared)
            text += body[shared:]
        else:
            if text:
                text += "\n\n"
            starts.append(len(text))
            if heading:
                current = tuple(crumb[2].split(" › ")) if crumb else ()
                text += "".join(f"{line}\n" for line in _new_parents(parents, current))
                parents = current
            text += body
        pages.append(page)
        previous = body
    return text, starts, pages
