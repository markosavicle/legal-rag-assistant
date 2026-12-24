import gc
import hashlib
import io
import logging
import re
import zlib
from bisect import bisect_right
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from docx import Document as DocxDocument
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import nsmap, qn
from docx.oxml.parser import OxmlElement, parse_xml
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader

from app import llm
from app.chunking import ARTICLE_HEADING, chunk_document, normalize, text_hash
from app.config import settings
from app.stemmer import stem_text
from app.text import for_search, script
from app.transitional import store_transitional_start

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}
log = logging.getLogger("uvicorn.error")
# A DOCX is a zip: a small upload can unpack to gigabytes.
MAX_DOCX_EXPANDED_BYTES = 200 * 1024 * 1024
# Parsed XML takes about 25 times its size in memory, so it gets a much lower limit than images.
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024
# One DOCX in memory at a time, however many uploads arrive together.
_docx_lock = Lock()


class DuplicateDocumentError(Exception):
    def __init__(self, filename: str, document_id: int):
        super().__init__(f"This file is already indexed as '{filename}' (document {document_id}).")


# A header or footer line that is only a page number: "3", "- 3 -", "3/5", "3 | 5", "Strana 3 od 5.".
_PAGE_NUMBER = re.compile(r"(?:(?:strana|str\.|страна|стр\.|page)\s*)?[-–—]?\s*\d{0,3}\s*(?:(?:[/|]|od|од|of)\s*\d{0,3})?\s*[-–—]?\.?",
                          re.IGNORECASE)


def _block_lines(container) -> list[str]:
    """Paragraphs and table rows of a document, header, footer or table cell, in reading order."""
    lines = []
    for block in container.iter_inner_content():
        if not isinstance(block, Table):
            lines.append(block.text)
            continue
        for tr in block._tbl.tr_lst:
            cells, skipped = [], tr.grid_before
            # The row's own XML cells, so a merged cell comes once (row.cells repeats it).
            for tc in tr.tc_lst:
                text = "\n".join(_block_lines(_Cell(tc, block))).strip()
                # Empty and spanned columns keep their place, so a value stays under its column's header.
                cells += [""] * skipped
                cells.append(text if ARTICLE_HEADING.search(text) else " ".join(text.split()))
                skipped = tc.grid_span - 1
            # A layout table can hold a whole article: its heading must stay on its own line. A bare
            # "Član 118" after a label ("Topli obrok | Član 118 | 5.000") only cites the article.
            label = next((c for c in cells if any(map(str.isalpha, c))), "")
            if any(ARTICLE_HEADING.search(c) and (c is label or "\n" in c) for c in cells):
                lines.extend(c for c in cells if c)
            elif any(cells):
                lines.append(" | ".join(cells))
    return lines


def _unwrap_controls(root) -> None:
    """Replace each content control (w:sdt) with its content: python-docx skips controls at every level."""
    for sdt in list(root.iter(qn("w:sdt"))):
        gallery = sdt.find("w:sdtPr/w:docPartObj/w:docPartGallery", nsmap)
        # A table of contents only repeats the headings.
        if gallery is None or gallery.get(qn("w:val")) != "Table of Contents":
            for child in sdt.findall("w:sdtContent/*", nsmap):
                sdt.addprevious(child)
        sdt.getparent().remove(sdt)


def _inline_footnotes(doc) -> None:
    """Mark each footnote reference "[n]" and put the note's text right after its paragraph, so it is
    chunked and cited with the article it belongs to."""
    try:
        root = parse_xml(doc.part.part_related_by(RT.FOOTNOTES).blob)
    except KeyError:  # the file has no footnotes part
        return
    _unwrap_controls(root)
    notes = {
        note.get(qn("w:id")): " ".join(" ".join(Paragraph(p, None).text for p in note.iter(qn("w:p"))).split())
        for note in root.iterchildren(qn("w:footnote"))
    }
    references = list(doc.element.iter(qn("w:footnoteReference")))
    for n, ref in reversed(list(enumerate(references, 1))):  # reversed: each note is inserted before the later ones
        p = next(ref.iterancestors(qn("w:p")))
        if not ARTICLE_HEADING.search(Paragraph(p, None).text):  # a marked heading would no longer match
            mark = OxmlElement("w:t")
            mark.text = f"[{n}]"
            ref.addnext(mark)
        note = OxmlElement("w:p")
        Paragraph(note, None).add_run(f"[{n}] {notes.get(ref.get(qn('w:id')), '')}")
        p.addnext(note)


def _open_docx(path: Path):
    # In memory: python-docx leaves a file it cannot read open, and Windows then cannot delete the temporary copy.
    data = io.BytesIO(path.read_bytes())
    try:
        with ZipFile(data) as package:
            if sum(entry.file_size for entry in package.infolist()) > MAX_DOCX_EXPANDED_BYTES:
                raise ValueError(f"the DOCX unpacks to more than {MAX_DOCX_EXPANDED_BYTES // (1024 * 1024)} MB")
            if sum(_checked_xml_size(package, entry) for entry in package.infolist()) > MAX_DOCX_XML_BYTES:
                raise ValueError(f"the DOCX holds more than {MAX_DOCX_XML_BYTES // (1024 * 1024)} MB of XML")
        return DocxDocument(data)
    # RuntimeError: an encrypted entry or an unknown compression.
    except (BadZipFile, zlib.error, EOFError, KeyError, RuntimeError, XMLSyntaxError) as e:
        raise ValueError("the DOCX is corrupt or incomplete") from e


def _checked_xml_size(package: ZipFile, entry: ZipInfo) -> int:
    """Return the entry's unpacked size if it is XML, else 0, after checking that it is no larger than declared:
    the zip directory can lie, and zipfile unpacks a whole entry before cutting it to the declared size."""
    if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):  # the only ones DOCX allows; others unpack unbounded
        raise BadZipFile("unexpected compression")
    declared, entry.file_size = entry.file_size, MAX_DOCX_EXPANDED_BYTES + 1  # lets the read go past the declared size
    actual, is_xml = 0, False
    with package.open(entry) as part:
        while block := part.read(1024 * 1024):
            if not actual:
                # By content, not name: [Content_Types].xml can declare any file name to be XML.
                # Skips byte order marks, UTF-16/32 padding and blanks; the second prefix is "<?xm" in EBCDIC.
                start = block.lstrip(b"\xef\xbb\xbf\xff\xfe\0 \t\r\n")
                is_xml = not start or start.startswith((b"<", b"\x4c\x6f\xa7\x94"))
            actual += len(block)
            if actual > declared:
                raise BadZipFile("an entry is larger than declared")
    return actual if is_xml else 0


def _docx_text(path: Path) -> str:
    doc = _open_docx(path)
    _unwrap_controls(doc.element)
    _inline_footnotes(doc)
    headers, footers = {}, {}  # dicts as ordered sets: each distinct text once
    for section in doc.sections:
        first = section.different_first_page_header_footer
        even = doc.settings.odd_and_even_pages_header_footer
        for found, part, shown in (
            (headers, section.first_page_header, first), (headers, section.header, True),
            (headers, section.even_page_header, even), (footers, section.first_page_footer, first),
            (footers, section.footer, True), (footers, section.even_page_footer, even),
        ):
            if shown and not part.is_linked_to_previous:
                _unwrap_controls(part._element)
                lines = [x for x in _block_lines(part) if not _PAGE_NUMBER.fullmatch(x.strip().strip("| "))]
                if lines:
                    found["\n".join(lines)] = None
    body = _block_lines(doc)
    # Footers go before the first article: at the end they would be cited as part of the last one.
    first = next((i for i, x in enumerate(body) if ARTICLE_HEADING.search(x)), len(body))
    return "\n".join([*headers, *body[:first], *footers, *body[first:]])


def extract_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return (page number, text) pairs. Formats without pages yield a single (None, text) pair."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix == ".docx":
        with _docx_lock:
            try:
                return [(None, _docx_text(path))]
            finally:
                gc.collect()  # python-docx objects refer to each other, so the document would outlive the lock
    if suffix in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8"))]
    raise ValueError(f"Unsupported file type: {suffix}")


def join_pages(pages: list[tuple[int | None, str]]) -> tuple[str, list[int], list[int | None]]:
    """Join pages into one text so articles that cross a page break stay together.

    Returns the text plus each page's start offset and number, to map a chunk back to its page.
    """
    parts, starts, numbers, offset = [], [], [], 0
    for number, text in pages:
        text = normalize(text)
        if not text:
            continue
        starts.append(offset)
        numbers.append(number)
        parts.append(text)
        offset += len(text) + 2  # the "\n\n" separator
    return "\n\n".join(parts), starts, numbers


def ingest_file(conn, path: Path, filename: str | None = None) -> dict:
    filename = filename or path.name
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    extracted = extract_pages(path)
    text, page_starts, page_numbers = join_pages(extracted)
    pages_without_text = [number for number, _ in extracted if number is not None and number not in page_numbers]
    content_hash = text_hash(text)
    existing = conn.execute(
        "SELECT id, filename FROM documents WHERE file_hash = %s OR text_hash = %s ORDER BY id LIMIT 1",
        (file_hash, content_hash),
    ).fetchone()
    if existing:
        raise DuplicateDocumentError(existing[1], existing[0])

    chunks = chunk_document(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        scanned = ": it looks scanned and needs OCR first" if pages_without_text else ""
        raise ValueError(f"No text could be extracted from {filename}{scanned}")
    if pages_without_text:
        log.warning("%s: no extractable text on pages %s (scanned?), they are not indexed", filename, pages_without_text)
    pages = [page_numbers[bisect_right(page_starts, c.start) - 1] for c in chunks]

    search_texts = [for_search(c.text) for c in chunks]
    embeddings, stats = llm.embed_texts(conn, search_texts)

    with conn.transaction():
        document_id = conn.execute(
            "INSERT INTO documents (filename, file_hash, text_hash) VALUES (%s, %s, %s) RETURNING id",
            (filename, file_hash, content_hash),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, content, search_text, stems, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (document_id, i, page, chunk.text, search_text, stem_text(search_text), emb)
                    for i, (chunk, page, search_text, emb) in enumerate(zip(chunks, pages, search_texts, embeddings))
                ],
            )
        store_transitional_start(conn, document_id, [c.text for c in chunks])

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks": len(chunks),
        "language_script": script(text),
        "pages_without_text": pages_without_text,
        "embeddings_cached": stats.cached,
        "embeddings_computed": stats.computed,
        "embedding_tokens": stats.tokens,
    }
