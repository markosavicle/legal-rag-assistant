from datetime import datetime

from docx import Document
from docx.enum.section import WD_SECTION
from docx.opc.constants import CONTENT_TYPE as CT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part

from app import compliance
from app.chunking import chunk_document, text_hash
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
    assert extract(doc, tmp_path) == "Član 5\nStavka | Iznos\nBruto zarada | 180.000\nBonus\nČlan 6"


def test_merged_cells_once_and_equal_values_twice(tmp_path):
    doc = Document()
    t = table(doc, [["", "", ""], ["", "100", "100"], ["", "x", "y"]])
    t.cell(0, 0).merge(t.cell(0, 2)).text = "Zarada"
    t.cell(1, 0).merge(t.cell(2, 0)).text = "Bruto"
    assert extract(doc, tmp_path) == "Zarada\nBruto | 100 | 100\nx | y"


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


def test_footnotes_follow_the_body_without_separators(tmp_path):
    doc = Document()
    doc.add_paragraph("Telo")
    assert extract(doc, tmp_path) == "Telo"  # no footnotes part
    xml = (
        '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>SEPARATOR</w:t></w:r></w:p></w:footnote>'
        '<w:footnote w:id="1"><w:p><w:r><w:t xml:space="preserve"> Neto iznos.</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )
    part = Part(PackURI("/word/footnotes.xml"), CT.WML_FOOTNOTES, xml.encode(), doc.part.package)
    doc.part.relate_to(part, RT.FOOTNOTES)
    assert extract(doc, tmp_path) == "Telo\nNeto iznos."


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


def test_audit_sends_each_sentence_once(monkeypatch):
    sentences = [f"Rečenica broj {i} opisuje obavezu zaposlenog." for i in range(60)]
    text = "Uvod.\n\nČlan 1\n" + " ".join(sentences[:30]) + "\n\nČlan 2\n" + " ".join(sentences[30:])
    chunks = chunk_document(text)
    assert any("(nastavak)" in c.text for c in chunks)
    prompts = []

    def chat(messages, **kwargs):
        prompts.append(messages[-1]["content"])
        return '{"document_type": "other"}', {}

    monkeypatch.setattr(compliance.llm, "chat", chat)
    compliance.audit(FakeConn(chunks), 1)
    assert [prompts[0].count(s) for s in sentences] == [1] * len(sentences)
    assert "(nastavak)" not in prompts[0]
