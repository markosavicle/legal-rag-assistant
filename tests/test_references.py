import pytest

from app import llm, rerank
from app.references import MAX_RANGE, article_numbers, files_named, statute_stems
from app.rag import build_messages
from app.search import Hit, article_lookup, named_article_ids

CITATIONS = [
    ("član 36", "36"), ("člana 36", "36"), ("članu 36", "36"), ("članom 36", "36"), ("člane 36", "36"),
    ("članovi 36", "36"), ("članova 36", "36"), ("članovima 36", "36"), ("članove 36", "36"), ("čl. 36", "36"),
    ("čl 36", "36"), ("чл. 36", "36"), ("члана 36", "36"), ("Article 36", "36"),
    ("Articles 36, 37, and 40", "36 37 40"), ("Art. 36", "36"), ("članove 36 i 37", "36 37"),
    ("članovi 36, 37 i 40", "36 37 40"), ("чланови 36, 37 и 40", "36 37 40"), ("čl. 36-38", "36 37 38"),
    ("čl. 36–38", "36 37 38"), ("чл. 36-38", "36 37 38"), ("članovi od 36 do 38", "36 37 38"),
    ("од члана 36 до члана 38", "36 37 38"), ("član 2a", "2a"), ("члан 2а", "2a"), ("čl. 37 i 36 i član 37", "37 36"),
    ("čl. 1-12", "1 2 3 4 5 6 7 8 9 10 11 12"), ("čl. 38-36", ""), ("član 36 stav 2", "36"),
    ("члан 36. став 2. и 3. тачка 1", "36"), ("čl. 36 st. 1, 2 i 3 t. 4 i 5", "36"),
    ("član 36 i 20 radnih dana", "36"), ("члан 36 и 20 радних дана", "36"), ("član 5 od 15.03.2026", "5"),
    ("član 5 i 15.03.2026", "5"), ("član 5, 15. marta", "5"), ("član 5 i 20.000 dinara", "5"), ("član 5 i 50%", "5"),
    ("Article 5 and 30 days", "5"), ("član 5 do 30 dana", "5"), ("članak 5", ""), ("чланак 5", ""), ("članka 5", ""),
    ("stav 2 tačka 3", ""), ("čl. 5 do 8", "5 6 7 8"), ("članovi 5 do 8", "5 6 7 8"), ("члан 5 до 8", "5 6 7 8"),
    ("Articles 5 to 8", "5 6 7 8"), ("čl. 5 do 8 meseci", "5"), ("Article 5 to 30 days", "5"),
    ("član 36 i 30 minuta", "36"), ("član 179 i 3 opomene", "179"), ("čl. 179 i 3 opomene", "179"),
    ("član 179 i 3 svedoka", "179"), ("član 36 i 3 do 5 dana", "36"), ("član 5 i 2,5 zarade", "5"),
    ("član 36 i 37 Zakona o radu", "36 37"), ("Šta kaže član 36 ili 37?", "36 37"),
    ("član 36 i 37 propisuje", "36 37"), ("članovi 36 i 37 štite", "36 37"),
    ("od člana 36 do člana 38 štiti", "36 37 38"), ("čl. 36a-36c", "36a 36b 36c"), ("чл. 36а-36в", "36a 36b 36v"),
    ("čl. 36a-38", "36a 37 38"), ("čl. 35-36a", "35 36 36a"), ("član 36,37", "36 37"), ("čl. 36,37,40", "36 37 40"),
    ("član 5,30 dana", "5"),
]


@pytest.mark.parametrize("question, expected", CITATIONS)
def test_article_numbers(question, expected):
    assert article_numbers(question) == expected.split()


def test_huge_range_is_bounded():
    assert len(article_numbers("čl. 1-999999999")) == MAX_RANGE


@pytest.mark.parametrize("question, filename", [
    ("član 36 Zakona o radu", "zakon_o_radu.pdf"), ("члан 36 Закона о раду", "Закон о раду.pdf"),
    ("Šta Zakonom o radu nije uređeno?", "zakon o radu.txt"),
    ("čl. 5 Zakona o zaštiti podataka o ličnosti", "zakon-o-zastiti-podataka-o-licnosti.pdf"),
    ("Da li Zakon o radu Republike Srbije važi?", "zakon_o_radu.pdf"),
    ("član 36 Zakona o radu", "01_Zakon_o_radu_prečišćen_tekst_2024.pdf"),
    ("Zakon o službenoj upotrebi jezika i pisama", "zakon_o_sluzbenoj_upotrebi_jezika_i_pisama.pdf"),
    ("član 5 Porodičnog zakona", "porodicni-zakon.pdf"), ("члан 5 Кривичног законика", "krivicni_zakonik_2019.pdf"),
    ("član 60 Ustava Srbije", "ustav_republike_srbije.pdf"), ("article 5 of the Labour Law", "labour_law.pdf"),
])
def test_statute_matches_filename_in_any_case(question, filename):
    [statute] = statute_stems(question)
    assert files_named(statute, {filename}) == {filename}


@pytest.mark.parametrize("question, filename", [
    ("član 36 Zakona o radu", "zakon_o_bezbednosti_i_zdravlju_na_radu.pdf"),
    ("član 36 Zakona o radu", "pravilnik_uz_zakon_o_radu.pdf"), ("član 36 Zakona o radu", "zakon.pdf"),
    ("član 3 Zakona o izmenama i dopunama Zakona o radu", "zakon_o_radu.pdf"),
])
def test_statute_does_not_match_another_document(question, filename):
    [statute] = statute_stems(question)
    assert files_named(statute, {filename}) == set()


def test_no_statute():
    for question in ("Šta propisuje član 36 ovog zakona?", "član 3 važećeg zakona", "What does article 36 of the law say?"):
        assert statute_stems(question) == []


def make_hits(*chunks, heading="Član"):
    """chunks: (filename, article, part) in document order; part 0 carries the heading."""
    return [Hit(i, filename, 1, i, f"{heading} {article}.{' (nastavak)' if part else ''}\ntekst", 1.0)
            for i, (filename, article, part) in enumerate(chunks)]


class FakeConnection:
    def __init__(self, *chunks, other_files=(), heading="Član"):
        self.hits = make_hits(*chunks, heading=heading)
        self.files = {h.filename for h in self.hits} | set(other_files)

    def execute(self, sql, params=None):
        self.rows = [tuple(vars(h).values()) for h in self.hits] if params else [(f,) for f in self.files]
        return self

    def fetchall(self):
        return self.rows


def ids(conn, question, k=10):
    return [hit.chunk_id for hit in article_lookup(conn, question, k)]


def test_lookup_interleaves_articles_in_the_order_asked():
    conn = FakeConnection(("a.pdf", "4", 0), ("a.pdf", "4", 1), ("a.pdf", "4", 2), ("a.pdf", "7", 0), ("a.pdf", "7", 1))
    assert ids(conn, "čl. 7 i 4") == [3, 0, 4, 1, 2]
    assert ids(conn, "čl. 4 i 7", k=2) == [0, 3]


LAWS = (("zakon_o_porezu.pdf", "36", 0), ("zakon_o_radu.pdf", "36", 0), ("ugovor_o_radu.pdf", "36", 0))


@pytest.mark.parametrize("question, expected", [
    ("član 36 Zakona o radu", [1]), ("члан 36 Закона о порезу", [0]), ("član 36 Zakona o strancima", []),
    ("član 36 Porodičnog zakona", []), ("article 36 of the Tax Law", []), ("Šta propisuje član 36?", [0, 1, 2]),
    ("Da li je član 36 ugovora u skladu sa Zakonom o radu?", [1, 2]),
])
@pytest.mark.parametrize("heading", ["Član", "Čl.", "Чл."])
def test_only_the_named_law_is_pinned(question, expected, heading):
    assert ids(FakeConnection(*LAWS, heading=heading), question) == expected
    assert named_article_ids(question, make_hits(*LAWS, heading=heading)) == set(expected)


def test_indexed_law_without_the_article_does_not_fall_back_to_a_shorter_name():
    conn = FakeConnection(("zakon_o_osiguranju.pdf", "99", 0), other_files=["zakon_o_osiguranju_depozita.pdf"])
    assert ids(conn, "član 99 Zakona o osiguranju depozita") == []


def test_year_picks_the_edition():
    conn = FakeConnection(("zakon_o_radu_2021.txt", "7", 0), ("zakon_o_radu_2024.txt", "7", 0))
    assert ids(conn, "čl. 7 zakona o radu iz 2024") == [1]
    assert ids(conn, "čl. 7 zakona o radu iz 2005") == [0, 1]


def test_reranker_does_not_pin_another_law(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *args, **options: ('{"ranking": [3, 1, 2]}', {}))
    ranked, _ = rerank.rerank_or_raise("član 36 Zakona o radu", make_hits(*LAWS), 2)
    assert [h.chunk_id for h in ranked] == [1, 2]


def prompt(question, *chunks):
    return build_messages(question, make_hits(*chunks))[-1]["content"]


def test_prompt_says_which_cited_articles_are_missing():
    law = ("zakon_o_radu.pdf", "4", 0)
    assert "contain only: none" in prompt("član 4 Zakona o porezu", law)
    assert "contain only: 4." in prompt("čl. 1-200 Zakona o radu", law)
    for question in ("član 4 Zakona o radu", "Koliko traje odmor?", "article 4 of the Labour Law"):
        assert "Note:" not in prompt(question, law)
