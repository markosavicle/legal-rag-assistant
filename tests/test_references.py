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
    ("član 5,30 dana", "5"), ("član 36 i 37 štite", "36 37"), ("član 36 i 40 štite", "36 40"),
    ("Article 36 and 37 protect", "36 37"), ("član 36 st. 2 i 37", "36 37"), ("član 36 stav 2 i 37 štite", "36 37"),
    ("čl. 36 st. 2 i 37", "36 37"), ("član 2 stav 1 i 3", "2"), ("član 36 stav 2 i 30 dana", "36"),
    ("član 36 stav 2 i član 37", "36 37"), ("član 36 i 3 kopije", "36"), ("član 36 i 40 ZOR", "36 40"),
    ("član 36 i 40 radnog zakona", "36 40"),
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
    ("article 5 of the Labour Law", "zakon_o_radu.pdf"), ("Does the Law on Labour apply?", "zakon_o_radu.pdf"),
    ("article 5 of the Family Law", "porodicni_zakon.pdf"), ("article 5 of the Criminal Code", "krivicni_zakonik.pdf"),
    ("article 5 of the Law on Obligations", "zakon_o_obligacionim_odnosima.pdf"),
    ("član 36 ZOR", "zakon_o_radu.pdf"), ("po ZOR-u", "zakon_o_radu_2024.pdf"), ("члан 36 ЗОР", "ZOR_2024.pdf"),
    ("član 5 ZZPL", "zakon_o_zastiti_podataka_o_licnosti.pdf"), ("član 5 KZ", "krivicni_zakonik.pdf"),
    ("član 36 radnog zakona", "zakon_o_radu.pdf"), ("član 36 radnog zakona", "radni_zakon.pdf"),
])
def test_statute_matches_filename_in_any_case(question, filename):
    [statute] = statute_stems(question)
    assert files_named(statute, {filename}) == {filename}


@pytest.mark.parametrize("question, filename", [
    ("član 36 Zakona o radu", "zakon_o_bezbednosti_i_zdravlju_na_radu.pdf"),
    ("član 36 Zakona o radu", "pravilnik_uz_zakon_o_radu.pdf"), ("član 36 Zakona o radu", "zakon.pdf"),
    ("član 3 Zakona o izmenama i dopunama Zakona o radu", "zakon_o_radu.pdf"),
    ("član 36 ZOR", "zakon_o_bezbednosti_i_zdravlju_na_radu.pdf"), ("član 36 ZOO", "zakon_o_radu.pdf"),
    ("article 5 of the Law on Labour Records", "zakon_o_radu.pdf"),
])
def test_statute_does_not_match_another_document(question, filename):
    [statute] = statute_stems(question)
    assert files_named(statute, {filename}) == set()


def test_no_statute():
    for question in ("Šta propisuje član 36 ovog zakona?", "član 3 važećeg zakona", "član 3 navedenog zakona", "ČLAN 3 ZBOG", "What does article 36 of the law say?"):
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
    ("Da li je član 36 ugovora u skladu sa Zakonom o radu?", [2]),
    ("član 36 ZOR", [1]), ("član 36 radnog zakona", [1]), ("član 36 ZKP", []), ("article 36 of the Labour Law", [1]),
])
@pytest.mark.parametrize("heading", ["Član", "Čl.", "Чл."])
def test_only_the_named_law_is_pinned(question, expected, heading):
    assert ids(FakeConnection(*LAWS, heading=heading), question) == expected
    assert named_article_ids(question, make_hits(*LAWS, heading=heading)) == set(expected)


TWO_LAWS = tuple((f, n, 0) for f in ("zakon_o_porezu.pdf", "zakon_o_radu.pdf", "ugovor.pdf") for n in ("5", "36"))
TAX_5, TAX_36, LABOUR_5, LABOUR_36, CONTRACT_5, CONTRACT_36 = range(6)


@pytest.mark.parametrize("question, expected", [
    ("član 36 Zakona o radu i član 5 Zakona o porezu", {LABOUR_36, TAX_5}),
    ("члан 36 Закона о раду и члан 5 Закона о порезу", {LABOUR_36, TAX_5}),
    ("član 36 stav 2 Zakona o radu i član 5 stav drugi Zakona o porezu", {LABOUR_36, TAX_5}),
    ("Zakon o radu, član 36 i Zakon o porezu, član 5", {LABOUR_36, TAX_5}),
    ("Šta Zakon o radu kaže u članu 36, a Zakon o porezu u članu 5?", {LABOUR_36, TAX_5}),
    ("član 36 ZOR i član 5 Zakona o porezu", {LABOUR_36, TAX_5}),
    ("article 36 of the Labour Law and član 5 Zakona o porezu", {LABOUR_36, TAX_5}),
    ("član 5 Zakona o radu i član 5 Zakona o porezu", {LABOUR_5, TAX_5}),
    ("član 36 Zakona o radu i Zakona o porezu", {LABOUR_36, TAX_36}),
    ("Uporedi Zakon o radu i Zakon o porezu po članu 36", {LABOUR_36, TAX_36}),
    ("član 36 Zakona o radu i član 5", {LABOUR_36, LABOUR_5}),
    ("Da li je član 5 Zakona o porezu u skladu sa Zakonom o radu?", {TAX_5}),
    ("član 36 Zakona o radu i član 5 ugovora", {LABOUR_36, CONTRACT_5}),
    ("član 36 Zakona o radu i član 5 Zakona o strancima", {LABOUR_36}),
])
def test_each_article_is_pinned_from_its_own_law(question, expected):
    assert set(ids(FakeConnection(*TWO_LAWS), question)) == expected
    assert named_article_ids(question, make_hits(*TWO_LAWS)) == expected


def test_indexed_law_without_the_article_does_not_fall_back_to_a_shorter_name():
    conn = FakeConnection(("zakon_o_osiguranju.pdf", "99", 0), other_files=["zakon_o_osiguranju_depozita.pdf"])
    assert ids(conn, "član 99 Zakona o osiguranju depozita") == []


def test_year_picks_the_edition():
    conn = FakeConnection(("zakon_o_radu_2021.txt", "7", 0), ("zakon_o_radu_2024.txt", "7", 0))
    assert ids(conn, "čl. 7 zakona o radu iz 2024") == [1]
    assert ids(conn, "čl. 7 zakona o radu iz 2005") == [0, 1]


def test_year_applies_to_its_own_law():
    conn = FakeConnection(*((f"zakon_o_{law}_{year}.txt", "7", 0) for law in ("radu", "porezu") for year in (2021, 2024)))
    assert ids(conn, "čl. 7 zakona o radu iz 2021 i čl. 7 zakona o porezu iz 2024") == [0, 3]


def test_reranker_does_not_pin_another_law(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *args, **options: ('{"ranking": [3, 1, 2]}', {}))
    ranked, _ = rerank.rerank_or_raise("član 36 Zakona o radu", make_hits(*LAWS), 2)
    assert [h.chunk_id for h in ranked] == [1, 2]


def prompt(question, *chunks):
    return build_messages(question, make_hits(*chunks))[-1]["content"]


def test_prompt_says_which_cited_articles_are_missing():
    law = ("zakon_o_radu.pdf", "4", 0)
    assert "contain only: none" in prompt("član 5 Zakona o radu", law)
    assert "contain only: 4." in prompt("čl. 1-200 Zakona o radu", law)
    for question in ("član 4 Zakona o radu", "Koliko traje odmor?", "article 4 of the Labour Law"):
        assert "Note:" not in prompt(question, law)


@pytest.mark.parametrize("filename", ["zakon.pdf", "zor.pdf", "scan_0012.pdf"])
def test_prompt_does_not_call_an_article_missing_when_no_filename_names_the_law(filename):
    assert "Note:" not in prompt("član 36 Zakona o radu", (filename, "36", 0))


def test_note_exempts_only_the_law_no_filename_names():
    text = prompt("član 5 Zakona o radu i član 36 Zakona o porezu", ("zakon_o_radu.pdf", "4", 0), ("scan.pdf", "36", 0))
    assert "contain only: none" in text and "does not apply to article 36:" in text


def test_note_reports_a_later_article():
    assert "contain only: 36." in prompt("član 36 st. 2 i 37 Zakona o radu", ("zakon_o_radu.pdf", "36", 0))
