from datetime import date, datetime
from pathlib import Path

import pytest

from app import compliance
from app.chunking import chunk_document
from app.compliance import check, parse_extraction
from scripts.validate_data import extract_fields

ANNEX = (Path(__file__).parent.parent / "samples" / "aneks_ugovora_ana_jovic.txt").read_text(encoding="utf-8")


def test_annex_leave_below_the_legal_minimum():
    (violation,) = check("annex", extract_fields(ANNEX), date(2026, 12, 1))
    assert violation.code == "conflicts_with_law" and violation.severity == "error"
    assert violation.field == "annual_leave_days" and violation.actual_value == 18
    assert violation.legal_limit == "at least 20 working days" and violation.law_reference == "Zakon o radu, čl. 69"


def test_every_legal_limit():
    fields = {"probation_months": 7, "fixed_term_months": 30, "annual_leave_days": 20, "notice_period_days": 45}
    found = {v.field: v.law_reference for v in check("contract", fields) if v.code == "conflicts_with_law"}
    # Exactly 20 days of leave is allowed.
    assert found == {"probation_months": "Zakon o radu, čl. 36", "fixed_term_months": "Zakon o radu, čl. 37",
                     "notice_period_days": "Zakon o radu, čl. 178"}


def test_missing_fields_and_date_order():
    fields = {"document_type": "annex", "signing_date": date(2026, 8, 20), "start_date": date(2026, 8, 1),
              "amends_contract_date": date(2026, 9, 1), "employer_pib": "123"}
    found = [(v.code, v.field) for v in check("annex", fields)]
    assert ("missing_contract_field", "employer_name") in found and ("missing_contract_field", "employee_name") in found
    assert ("invalid_pib", "employer_pib") in found
    assert ("date_order", "start_date") in found and ("date_order", "amends_contract_date") in found


def test_laws_and_other_documents_are_not_checked():
    assert check("law", {"annual_leave_days": 5}) == [] and check("other", {}) == []


def test_parse_extraction_is_strict():
    fields = parse_extraction('```json\n{"document_type": "annex", "annual_leave_days": "18", "employer_pib": 100000001,'
                              ' "signing_date": "2026-08-20"}\n```')
    assert fields.annual_leave_days == 18 and fields.employer_pib == "100000001"
    assert fields.signing_date == date(2026, 8, 20)
    for bad in ('{"annual_leave_days": 18}',                                   # no document_type
                '{"document_type": "annex", "signing_date": "2026-02-31"}',   # impossible date
                '{"document_type": "memo"}', "not json"):
        with pytest.raises(ValueError):
            parse_extraction(bad)


class FakeConn:
    def __init__(self, contents):
        self.contents = contents

    def execute(self, sql, params):
        return self

    def fetchone(self):
        return "ugovor.txt", datetime(2026, 1, 1)

    def fetchall(self):
        return [(None, content) for content in self.contents]


def audit_prompt(monkeypatch, contents) -> tuple[dict, str]:
    prompts = []

    def chat(messages, **kwargs):
        prompts.append(messages[-1]["content"])
        return '{"document_type": "other"}', {}

    monkeypatch.setattr(compliance.llm, "chat", chat)
    return compliance.audit(FakeConn(contents), 1), prompts[0]


def test_audit_reads_a_long_article_without_repeated_text(monkeypatch):
    text = "Član 1\n" + " ".join(f"Rečenica broj {i} opisuje obavezu." for i in range(60))
    chunks = chunk_document(text)
    assert len(chunks) > 1
    result, prompt = audit_prompt(monkeypatch, [c.text for c in chunks])
    assert prompt == text and result["truncated"] is False


@pytest.mark.parametrize("extra, truncated", [(0, False), (1, True)])
def test_audit_says_when_the_text_was_cut(monkeypatch, extra, truncated):
    result, prompt = audit_prompt(monkeypatch, ["a" * (compliance.MAX_CHARS + extra)])
    assert result["truncated"] is truncated and len(prompt) == compliance.MAX_CHARS
