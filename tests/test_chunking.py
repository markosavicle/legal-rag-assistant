from pathlib import Path

import pytest

from app import chunking
from app.chunking import _clauses, chunk_document, chunk_text, normalize, split_articles

LAW = """ZAKON O PRIMERU

Član 1
Ovim zakonom uređuju se prava i obaveze.

Član 2
Zaposleni ima pravo na odmor.

Član 2a
Dodatna odredba.
"""


def test_short_text_is_one_chunk():
    assert chunk_text("Kratak tekst.", size=100, overlap=10) == ["Kratak tekst."]


def test_empty_text_has_no_chunks():
    assert chunk_text("   \n\n  ", size=100, overlap=10) == []


def test_chunks_respect_size():
    text = " ".join(f"Rečenica broj {i}." for i in range(300))
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_overlap():
    text = " ".join(f"reč{i}" for i in range(500))
    chunks = chunk_text(text, size=200, overlap=50)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.split()[0] in previous


def test_whole_text_is_covered():
    words = [f"reč{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), size=200, overlap=50)
    covered = set(" ".join(chunks).split())
    assert set(words) <= covered


def test_prefers_sentence_boundaries():
    text = "Prva rečenica je ovde. " * 20
    chunks = chunk_text(text, size=100, overlap=20)
    assert all(c.endswith(".") for c in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("tekst", size=50, overlap=50)


def test_split_articles():
    parts = split_articles(LAW)
    assert parts[0] == "ZAKON O PRIMERU"
    assert [p.splitlines()[0] for p in parts[1:]] == ["Član 1", "Član 2", "Član 2a"]


def test_article_mention_inside_sentence_does_not_split():
    text = "Član 1\nKao što je navedeno u Član 5 ovog zakona, pravilo važi."
    assert len(split_articles(text)) == 1


def test_chunk_document_never_mixes_articles():
    chunks = chunk_document(LAW, size=500, overlap=50)
    assert all(c.text.count("Član") <= 1 for c in chunks)


def test_heading_with_footnote_asterisk_still_splits():
    text = "Član 110.\nZarada se isplaćuje mesečno.\n3. Minimalna zarada\nČlan 111.*\nZaposleni ima pravo na minimalnu zaradu."
    assert [p.splitlines()[0] for p in split_articles(text)] == ["Član 110.", "Član 111.*"]


def test_long_article_continuations_carry_the_heading():
    article = "Član 7.\n" + " ".join(f"Rečenica broj {i}." for i in range(80))
    chunks = chunk_document(article, size=200, overlap=40)
    assert len(chunks) > 2
    assert chunks[0].text.startswith("Član 7.\n")
    assert all(c.text.startswith("Član 7. (nastavak)\n") for c in chunks[1:])


def test_cyrillic_continuation_label():
    article = "Члан 7.\n" + " ".join(f"Реченица број {i}." for i in range(80))
    chunks = chunk_document(article, size=200, overlap=40)
    assert chunks[1].text.startswith("Члан 7. (наставак)\n")


def test_chunk_start_offsets_point_into_the_text():
    from app.chunking import normalize
    text = normalize(LAW)
    for chunk in chunk_document(LAW, size=500, overlap=50):
        assert text[chunk.start:chunk.start + len(chunk.text)] == chunk.text


def test_heading_with_spaced_footnote_asterisk_splits():
    # The Zakon o radu PDF has "Члан 147. *": without this, article 147 was merged into article 146.
    text = "Члан 146.\nНадзор врши министарство.\nХ. ПРАВА ЗАПОСЛЕНИХ\nЧлан 147. *\nПослодавац следбеник преузима акт."
    assert [p.splitlines()[0] for p in split_articles(text)] == ["Члан 146.", "Члан 147. *"]


def first_lines(text):
    return [p.splitlines()[0] for p in split_articles(text)]


def words(prefix, count=60):
    return " ".join(f"{prefix}{i}" for i in range(count))


@pytest.mark.parametrize("heading", [
    "ČLAN 5", "Član 6. Naslov", "Čl. 7", "Član 8 – Razlog za otkaz", "ЧЛАН 5", "Члан 6. Наслов", "Чл. 7",
])
def test_heading_variants_split(heading):
    assert first_lines(f"Član 1.\nTekst.\n{heading}\nJoš teksta.") == ["Član 1.", heading]


@pytest.mark.parametrize("line", [
    "Član 36. Zakona o radu", "Član 5 ovog zakona", "član 5. stav 2", "Član 12. Krivičnog zakonika",
    "Члан 36. Закона о раду", "Члан 5 овог закона",
])
def test_wrapped_reference_is_not_a_heading(line):
    assert first_lines(f"Član 1.\nU skladu sa odredbama\n{line}\nzaposleni ima pravo na odmor.") == ["Član 1."]


@pytest.mark.parametrize("text", [
    "Član 1.\nU skladu sa\nČlan 7. Republika Srbija garantuje\nprava.",
    "Član 1.\nU skladu sa\nČlan 7. Zakon o radu\nZaposleni ima pravo.",
    "Član 1.\nU skladu sa odredbama\nČlan 7. Republika Srbija garantuje\nprava.",
    "Član 1.\nTekst.\nČlan 5 Zakon o radu primenjuje se\nna sve zaposlene.",
    "Члан 1.\nУ складу са\nЧлан 7. Република Србија гарантује\nправа.",
    "Члан 1.\nТекст.\nЧлан 5 Закон о раду примењује се\nна све запослене.",
])
def test_wrapped_sentence_with_a_capital_is_not_a_heading(text):
    assert split_articles(text) == [text]


@pytest.mark.parametrize("before", ["Tekst.", "1) laptop\n2) telefon", "Bonus | 5.000", "GLAVA II", "Tekst\n"])
def test_titled_heading_splits_whatever_the_line_before(before):
    text = f"Član 1.\n{before}\nČlan 2. Naslov\nZaposleni ima pravo."
    assert first_lines(text) == ["Član 1.", "Član 2. Naslov"]


@pytest.mark.parametrize("body", ["Član 1.\nTekst.\n", "Član 1.\nTekst\n\n"])
def test_title_wrapped_onto_a_second_line_still_splits(body):
    text = body + "Član 2. Razlog za otkaz ugovora\no radu\nTekst."
    assert first_lines(text) == ["Član 1.", "Član 2. Razlog za otkaz ugovora"]


def test_titled_heading_with_a_lettered_list_splits():
    assert first_lines("Član 1.\nTekst\nČlan 2. Pojmovi\na) zaposleni") == ["Član 1.", "Član 2. Pojmovi"]


@pytest.mark.parametrize("article", [
    "Član 1.\nPoslodavac obezbeđuje\n1. Laptop", "Član 1.\n1. Laptop", "Члан 1.\nПослодавац обезбеђује\n1. Лаптоп",
])
def test_single_item_list_stays_in_its_article(article):
    assert [c.text for c in chunk_document(f"{article}\nČlan 2.\nTekst.")] == [article, "Član 2.\nTekst."]


def test_single_item_list_inside_a_numbered_section_stays():
    chunks = chunk_document("GLAVA I\n1. Oprema\nČlan 1.\nPoslodavac daje opremu.\n1. Laptop\nČlan 2.\nTekst.")
    assert [c.text for c in chunks] == [
        "Član 1.\n⟨GLAVA I › 1. Oprema⟩\nPoslodavac daje opremu.\n1. Laptop", "Član 2.\n⟨GLAVA I › 1. Oprema⟩\nTekst."]


@pytest.mark.parametrize("before", ["PRAVILNIK O RADU", "GLAVA I", "Član 1.\nTekst.", "Član 1.\n(brisan)"])
def test_first_numbered_section_is_a_title(before):
    assert chunk_document(f"{before}\n1. Zarada\nČlan 2.\nTekst.")[-1].text.splitlines()[1].endswith("1. Zarada⟩")


@pytest.mark.parametrize("heading", [
    "3. Minimalna zarada", "VIII ZARADA", "GLAVA II", "X. PRAVA ZAPOSLENIH", "ČETVRTI DEO", "Odeljak 2. Naknade",
    "3. Минимална зарада", "ГЛАВА II", "Х. ПРАВА ЗАПОСЛЕНИХ", "ШЕСТИ ДЕО",
])
def test_heading_moves_to_the_breadcrumb_of_the_next_article(heading):
    chunks = chunk_document(f"Član 1.\nTekst.\n{heading}\nČlan 2.\nJoš teksta.")
    assert [c.text for c in chunks] == ["Član 1.\nTekst.", f"Član 2.\n⟨{heading}⟩\nJoš teksta."]


def test_higher_heading_clears_the_lower_levels():
    text = ("GLAVA I\n1. Prva\nČlan 1\na\n2. Druga\nČlan 2\nb\nČlan 3\nc\n"
            "GLAVA II\nZARADA\nČlan 4\nd\nDEO DRUGI\nČlan 5\ne")
    assert [c.text.splitlines()[1] for c in chunk_document(text)] == [
        "⟨GLAVA I › 1. Prva⟩", "⟨GLAVA I › 2. Druga⟩", "⟨GLAVA I › 2. Druga⟩", "⟨GLAVA II ZARADA⟩", "⟨DEO DRUGI⟩"]


@pytest.mark.parametrize("parents, heading, label, crumb", [
    ("VIII ZARADA\n3. Minimalna zarada", "Član 6. Naslov", "Član 6. (nastavak)", "⟨VIII ZARADA › 3. Minimalna zarada⟩"),
    ("VIII ЗАРАДА\n3. Минимална зарада", "Члан 6. Наслов", "Члан 6. (наставак)", "⟨VIII ЗАРАДА › 3. Минимална зарада⟩"),
])
def test_every_chunk_has_the_heading_then_the_breadcrumb(parents, heading, label, crumb):
    chunks = chunk_document(f"{parents}\n{heading}\n{words('reč')}", size=200, overlap=40)
    assert len(chunks) > 2
    assert [c.text.splitlines()[:2] for c in chunks] == [[heading, crumb]] + [[label, crumb]] * (len(chunks) - 1)


def test_headings_without_an_article_after_them_stay():
    text = "Član 1.\nTekst.\n4. Naknada zarade\nUvodni tekst.\nČlan 2.\nKraj.\nGLAVA III"
    assert split_articles(text) == [text[:text.index("Član 2.")].strip(), "Član 2.\nKraj.\nGLAVA III"]


@pytest.mark.parametrize("markers", [("(2)", "2)", "tačka 3)"), ("(2)", "2)", "тачка 3)")])
def test_continuations_name_the_marked_clause(markers):
    parts = [words("a"), *(f"{m} {words(p)}" for m, p in zip(markers, "bcd"))]
    chunks = chunk_document("VIII ZARADA\nČlan 1.\n" + "\n".join(parts), size=200, overlap=40)
    clause = dict(zip("abcd", ["", *(f" › {m}" for m in markers)]))
    assert chunks[0].text.splitlines()[1] == "⟨VIII ZARADA⟩"
    seen = set()
    for chunk in chunks[1:]:
        _, crumb, body = chunk.text.split("\n", 2)
        if body[0] in clause and body[1].isdigit():
            assert crumb == f"⟨VIII ZARADA{clause[body[0]]}⟩"
            seen.add(body[0])
    assert seen == set("abcd")


def test_no_breadcrumb_without_parents_and_clauses():
    chunks = chunk_document(f"Član 1.\n{words('reč')}", size=200, overlap=40)
    assert len(chunks) > 1 and not any("⟨" in c.text for c in chunks)


def test_clause_is_named_without_parents():
    chunks = chunk_document(f"Član 1.\n(2) {words('reč')}", size=200, overlap=40)
    assert "⟨" not in chunks[0].text
    assert len(chunks) > 1 and all(c.text.startswith("Član 1. (nastavak)\n⟨(2)⟩\n") for c in chunks[1:])


def test_point_ends_with_its_paragraph_and_the_numbered_paragraph_goes_on():
    article = "Član 1.\n1) a.\nNovi stav.\n(2) b:\n1) c;\n2) d.\nNastavak stava.\n(3) e"
    markers = [marker for _, marker in _clauses(article)]
    assert markers == ["", "1)", "", "(2)", "1)", "2)", "(2)", "(3)"]


def test_clauses_of_a_huge_article_are_scanned_once(monkeypatch):
    calls = []
    monkeypatch.setattr(chunking, "_clauses", lambda article: calls.append(article) or _clauses(article))
    chunks = chunk_document("Član 1.\n" + "\n".join(f"{i % 99 + 1}) {words('reč', 10)}." for i in range(500)))
    assert len(chunks) > 20 and len([c for c in calls if c]) == 1  # the other call is the empty preamble


def test_bom_does_not_hide_the_first_article():
    chunks = chunk_document("\ufeffČlan 1.\nTekst.\nČlan 2.\nTekst.")
    assert [c.text for c in chunks] == ["Član 1.\nTekst.", "Član 2.\nTekst."]


def test_continuations_start_on_a_word():
    text = words("zaposleni", 200)
    assert all(c.split()[0] in text.split() for c in chunk_text(text, size=200, overlap=45))


@pytest.mark.parametrize("path", sorted(Path("samples").glob("*.txt")), ids=lambda p: p.stem)
def test_sample_contracts_have_no_parents(path):
    text = path.read_text(encoding="utf-8")
    chunks = chunk_document(text, size=2000)
    assert not any("⟨" in c.text for c in chunks)
    assert chunks[0].text == normalize(text[:text.index("Član 1.")])  # the parties stay in the preamble


def test_document_title_stays_in_the_preamble():
    chunks = chunk_document("ZAKON O PRIMERU\nGLAVA I\nČlan 1\nTekst.")
    assert [c.text for c in chunks] == ["ZAKON O PRIMERU", "Član 1\n⟨GLAVA I⟩\nTekst."]
    assert [c.start for c in chunks] == [0, 24]
