from app.chunking import chunk_document, normalize
from scripts.rechunk import overlap, rebuild_text

LAW = "ZAKON O PRIMERU\n\n" + "\n".join(
    f"Član {n}.\n" + " ".join(f"Rečenica {n}-{i} o pravima zaposlenih." for i in range(n * 7)) for n in range(1, 6)
)


def test_overlap():
    assert overlap("abc def", "def ghi") == 3
    assert overlap("abc", "xyz") == 0


def test_rebuilt_text_chunks_exactly_like_the_original():
    chunks = chunk_document(LAW, size=300, overlap=60)
    text, starts, pages = rebuild_text([(1, c.text) for c in chunks])
    assert [c.text for c in chunk_document(text, size=300, overlap=60)] == [c.text for c in chunks]
    assert len(starts) == len(pages) == len(chunks)


def test_rebuilt_text_keeps_every_word():
    chunks = chunk_document(LAW, size=300, overlap=60)
    text, _, _ = rebuild_text([(None, c.text) for c in chunks])
    assert text.split() == normalize(LAW).split()


STRUCTURED = "ZAKON O PRIMERU\n\n" + "\n".join(
    f"{heading}\n" + " ".join(f"Rečenica {n}-{i} o pravima zaposlenih." for i in range(n * 7))
    for n, heading in enumerate([
        "GLAVA I\nOSNOVNE ODREDBE\n1. Predmet\nČlan 1.", "ČLAN 2", "2. Pojmovi\nČl. 3", "GLAVA II\nČlan 4. Zarada",
        "GLAVA II\nČlan 5.",  # a repeated heading
    ], 1)
) + "\nGLAVA III"


def test_rebuild_restores_the_headings():
    chunks = chunk_document(STRUCTURED, size=300, overlap=60)
    assert sum("⟨" in c.text for c in chunks) == len(chunks) - 1
    text, starts, _ = rebuild_text([(None, c.text) for c in chunks])
    assert text.split() == normalize(STRUCTURED).split()
    assert starts == sorted(starts)
    assert [c.text for c in chunk_document(text, size=300, overlap=60)] == [c.text for c in chunks]


def test_rebuild_of_a_contract_with_named_clauses():
    contract = "Član 1.\n" + "\n".join(f"({n}) " + " ".join(f"reč{n}-{i}" for i in range(40)) for n in range(1, 4))
    chunks = chunk_document(contract, size=200, overlap=40)
    assert any("⟨(3)⟩" in c.text for c in chunks)
    assert rebuild_text([(None, c.text) for c in chunks])[0] == contract


def test_same_short_article_twice_is_kept():
    law = "ČLAN 5\nBriše se.\nČLAN 5\nBriše se."
    assert rebuild_text([(None, c.text) for c in chunk_document(law)])[0].split() == law.split()


def test_old_format_chunks_rebuild_as_before():
    # Stored before breadcrumbs: headings at the end of the previous article, overlap starting mid-word or at "ČLAN 2".
    old = [(1, "Član 1.\nPrvi deo teksta.\nČLAN 2\nDrugi deo"), (1, "Član 1. (nastavak)\nČLAN 2\nDrugi deo teksta."),
           (2, "Član 1. (nastavak)\nksta.\nVIII ZARADA"), (2, "Član 3.\nKraj.")]
    text, starts, pages = rebuild_text(old)
    assert text == "Član 1.\nPrvi deo teksta.\nČLAN 2\nDrugi deo teksta.\nVIII ZARADA\n\nČlan 3.\nKraj."
    assert (starts, pages) == ([0, 25, 44, 63], [1, 1, 2, 2])
    assert [c.text for c in chunk_document(text)] == [
        "Član 1.\nPrvi deo teksta.", "ČLAN 2\nDrugi deo teksta.", "Član 3.\n⟨VIII ZARADA⟩\nKraj."]


def test_old_unlabelled_chunk_starting_at_a_heading_is_not_a_new_article():
    old = [(None, "ČLAN 1\nPrvi.\nČLAN 2\nDrugi deo"), (None, "ČLAN 2\nDrugi deo teksta.")]
    assert rebuild_text(old)[0] == "ČLAN 1\nPrvi.\nČLAN 2\nDrugi deo teksta."
