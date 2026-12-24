from datetime import datetime

import pytest
from docx import Document
from docx.enum.section import WD_SECTION
from docx.opc.constants import CONTENT_TYPE as CT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from app import compliance
from app.chunking import Chunk, chunk_document, text_hash
from app.ingest import extract_pages, join_pages


def extract(doc, tmp_path) -> str:
    path = tmp_path / "doc.docx"
    doc.save(path)
    [(page, text)] = extract_pages(path)
    assert page is None
    return text


def table(container, rows):
    t = container.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            t.cell(r, c).text = value
    return t


def test_paragraph_only_document_is_unchanged(tmp_path):
    doc = Document()
    for line in ("UGOVOR O RADU", "", "Član 1", "Zaposleni  radi\tpuno vreme.", "3"):
        doc.add_paragraph(line)
    before = "\n".join(p.text for p in doc.paragraphs)
    text = extract(doc, tmp_path)
    assert text == before
    assert text_hash(join_pages([(None, text)])[0]) == text_hash(join_pages([(None, before)])[0])


def test_salary_table_keeps_its_position(tmp_path):
    doc = Document()
    doc.add_paragraph("Član 5")
    table(doc, [["Stavka", "Iznos"], ["Bruto\nzarada", "180.000"], ["", ""], ["Bonus", ""]])
    doc.add_paragraph("Član 6")
    assert extract(doc, tmp_path) == "Član 5\nStavka | Iznos\nBruto zarada | 180.000\nBonus | \nČlan 6"


def test_merged_cells_once_and_equal_values_twice(tmp_path):
    doc = Document()
    t = table(doc, [["", "", ""], ["", "100", "100"], ["", "x", "y"]])
    t.cell(0, 0).merge(t.cell(0, 2)).text = "Zarada"
    t.cell(1, 0).merge(t.cell(2, 0)).text = "Bruto"
    assert extract(doc, tmp_path) == "Zarada\nBruto | 100 | 100\n | x | y"


def test_empty_and_spanned_columns_keep_their_place(tmp_path):
    doc = Document()
    t = table(doc, [["Stavka", "Bruto", "Neto"], ["Bonus", "", "5000"], ["", "", "7000"]])
    t.cell(2, 0).merge(t.cell(2, 1)).text = "Ukupno"
    assert extract(doc, tmp_path) == "Stavka | Bruto | Neto\nBonus |  | 5000\nUkupno |  | 7000"


def test_article_heading_in_any_cell_starts_an_article(tmp_path):
    doc = Document()
    table(doc, [["1.", "Član 7\nTekst."], ["Član 8", "Drugi tekst."], ["", "Član 9"]])
    chunks = [c.text for c in chunk_document(extract(doc, tmp_path))]
    assert chunks == ["1.", "Član 7\nTekst.", "Član 8\nDrugi tekst.", "Član 9"]


def test_article_cited_in_a_data_row_does_not_start_an_article(tmp_path):
    doc = Document()
    table(doc, [["Topli obrok", "Član 118", "5.000"]])
    assert extract(doc, tmp_path) == "Topli obrok | Član 118 | 5.000"


def control(element, properties=""):
    """Wrap an element of the document in a content control (w:sdt)."""
    sdt = parse_xml(f"<w:sdt {nsdecls('w')}><w:sdtPr>{properties}</w:sdtPr><w:sdtContent/></w:sdt>")
    element.addprevious(sdt)
    sdt[1].append(element)
    return sdt


def test_content_controls_are_kept_at_every_level(tmp_path):
    doc = Document()
    control(control(doc.add_paragraph("Blok")._p))  # nested
    p = doc.add_paragraph("Zaposleni: ")
    control(p.add_run("Ana")._r)
    t = table(doc, [["Bruto", "100"], ["Neto", "70"]])
    control(t.cell(0, 1)._tc)
    control(t.rows[1]._tr)
    toc = '<w:docPartObj><w:docPartGallery w:val="Table of Contents"/></w:docPartObj>'
    control(doc.add_paragraph("Sadržaj")._p, toc)
    footer = doc.sections[0].footer
    control(footer.paragraphs[0]._p)
    footer.add_paragraph("Poverljivo")
    control(footer.paragraphs[-1]._p)
    assert extract(doc, tmp_path) == "Blok\nZaposleni: Ana\nBruto | 100\nNeto | 70\nPoverljivo"


def test_nested_table_and_article_inside_a_cell(tmp_path):
    doc = Document()
    outer = table(doc, [["Dodaci", ""]])
    table(outer.cell(0, 1), [["Topli obrok", "5.000"]])
    table(doc, [["Član 7\nZaposleni ima pravo na odmor."]])
    assert extract(doc, tmp_path) == "Dodaci | Topli obrok | 5.000\nČlan 7\nZaposleni ima pravo na odmor."


def test_headers_and_footers_once_without_page_numbers(tmp_path):
    doc = Document()
    doc.add_paragraph("Prvi deo")
    doc.sections[0].header.paragraphs[0].text = "Primer d.o.o."
    doc.sections[0].footer.paragraphs[0].text = "Poverljivo"
    doc.sections[0].footer.add_paragraph("Strana 1 od 2")
    doc.add_section(WD_SECTION.NEW_PAGE)  # linked to the previous section
    third = doc.add_section(WD_SECTION.NEW_PAGE)
    third.header.is_linked_to_previous = False
    third.header.paragraphs[0].text = "Primer d.o.o."  # its own definition, same text
    doc.add_paragraph("Drugi deo")
    lines = [x for x in extract(doc, tmp_path).split("\n") if x]
    assert lines == ["Primer d.o.o.", "Prvi deo", "Drugi deo", "Poverljivo"]


def test_footer_is_not_part_of_the_last_article(tmp_path):
    doc = Document()
    for line in ("UGOVOR", "Član 1", "A.", "Član 2", "B."):
        doc.add_paragraph(line)
    doc.sections[0].footer.paragraphs[0].text = "Poverljivo"
    assert extract(doc, tmp_path) == "UGOVOR\nPoverljivo\nČlan 1\nA.\nČlan 2\nB."


@pytest.mark.parametrize("line", ["3", "- 3 -", "3/5", "3 | 5", "Strana 3 od 5", "Strana 3 od 5.", "|  | 3"])
def test_page_number_lines_are_dropped(tmp_path, line):
    doc = Document()
    doc.add_paragraph("Telo")
    doc.sections[0].footer.paragraphs[0].text = line
    assert extract(doc, tmp_path) == "Telo"


def test_footnotes_stay_with_the_article_that_refers_to_them(tmp_path):
    doc = Document()
    paragraphs = [doc.add_paragraph(x) for x in ("Član 1", "Zarada je 100", "Član 2", "B.")]
    assert extract(doc, tmp_path) == "Član 1\nZarada je 100\nČlan 2\nB."  # no footnotes part
    notes = "".join(f'<w:footnote w:id="{i}"><w:p><w:r><w:t xml:space="preserve"> {text}</w:t></w:r></w:p></w:footnote>'
                    for i, text in ((1, "Neto iznos."), (2, "Bez bonusa."), (3, "Izmenjen aneksom.")))
    xml = (f"<w:footnotes {nsdecls('w')}>"
           '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>SEPARATOR</w:t></w:r></w:p></w:footnote>'
           f"{notes}</w:footnotes>")
    part = Part(PackURI("/word/footnotes.xml"), CT.WML_FOOTNOTES, xml.encode(), doc.part.package)
    doc.part.relate_to(part, RT.FOOTNOTES)
    for paragraph, note_id in ((paragraphs[1], "1"), (paragraphs[1], "2"), (paragraphs[2], "3")):
        ref = OxmlElement("w:footnoteReference")
        ref.set(qn("w:id"), note_id)
        paragraph.add_run()._r.append(ref)
    paragraphs[1].add_run(" dinara.")
    assert [c.text for c in chunk_document(extract(doc, tmp_path))] == [
        "Član 1\nZarada je 100[1][2] dinara.\n[1] Neto iznos.\n[2] Bez bonusa.",
        "Član 2\n[3] Izmenjen aneksom.\nB.",
    ]


class FakeConn:
    def __init__(self, chunks):
        self.chunks = chunks

    def execute(self, sql, params):
        self.sql = sql
        return self

    def fetchone(self):
        return "ugovor.docx", datetime(2026, 1, 1)

    def fetchall(self):
        return [(None, c.text) for c in self.chunks]


def audit_prompt(monkeypatch, chunks) -> tuple[dict, str]:
    prompts = []

    def chat(messages, **kwargs):
        prompts.append(messages[-1]["content"])
        return '{"document_type": "other"}', {}

    monkeypatch.setattr(compliance.llm, "chat", chat)
    return compliance.audit(FakeConn(chunks), 1), prompts[0]


def test_audit_sends_each_sentence_once(monkeypatch):
    sentences = [f"Rečenica broj {i} opisuje obavezu zaposlenog." for i in range(60)]
    text = "Uvod.\n\nČlan 1\n" + " ".join(sentences[:30]) + "\n\nČlan 2\n" + " ".join(sentences[30:])
    chunks = chunk_document(text)
    assert any("(nastavak)" in c.text for c in chunks)
    _, prompt = audit_prompt(monkeypatch, chunks)
    assert [prompt.count(s) for s in sentences] == [1] * len(sentences)
    assert "(nastavak)" not in prompt


@pytest.mark.parametrize("extra, truncated", [(0, False), (1, True)])
def test_audit_says_when_the_text_was_cut(monkeypatch, extra, truncated):
    result, prompt = audit_prompt(monkeypatch, [Chunk(0, "a" * (compliance.MAX_CHARS + extra))])
    assert result["truncated"] is truncated and len(prompt) == compliance.MAX_CHARS
