"""Contract checks against the Serbian Labour Law (Zakon o radu), shared by the audit endpoint
(POST /documents/{id}/audit) and scripts/validate_data.py.

The rules are deterministic. Only reading the fields out of a document differs: the audit endpoint
asks the LLM for them (any wording, any template), validate_data.py uses regular expressions on the
known templates.
"""
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from app import llm
from app.chunking import rebuild_text

DATE_FIELDS = ("signing_date", "start_date", "amends_contract_date")

# Mandatory fields per document type.
REQUIRED = {
    "contract": ("signing_date", "start_date", "employer_name", "employer_pib", "employee_name", "position",
                 "gross_salary"),
    "annex": ("signing_date", "start_date", "amends_contract_date", "employer_name", "employer_pib", "employee_name"),
}

# field: (minimum, maximum, legal limit, law reference, message)
LEGAL_LIMITS = {
    "probation_months": (None, 6, "at most 6 months", "Zakon o radu, čl. 36",
                         "probation longer than the legal maximum of 6 months (čl. 36)"),
    "fixed_term_months": (None, 24, "at most 24 months", "Zakon o radu, čl. 37",
                          "fixed-term contract longer than the legal maximum of 24 months (čl. 37)"),
    "annual_leave_days": (20, None, "at least 20 working days", "Zakon o radu, čl. 69",
                          "annual leave below the legal minimum of 20 working days (čl. 69)"),
    "notice_period_days": (15, 30, "15-30 days", "Zakon o radu, čl. 178",
                           "employee notice period outside the legal 15-30 days (čl. 178)"),
}


@dataclass
class Violation:
    code: str
    severity: Literal["error", "warning"]
    field: str | None
    actual_value: Any
    legal_limit: str | None
    law_reference: str | None
    message: str


def _missing(value) -> bool:
    return value is None or value == ""


def check(kind: str, fields: dict, uploaded: date | None = None) -> list[Violation]:
    """Missing mandatory fields, invalid PIB and dates, date order, and terms outside the law, for one
    contract or annex. Dates are `date` objects, or "invalid:<text>" for a date that does not exist."""
    if kind not in REQUIRED:
        return []
    out = [Violation("missing_contract_field", "error", f, None, None, None, f"no {f} found")
           for f in REQUIRED[kind] if _missing(fields.get(f))]
    pib = fields.get("employer_pib")
    if not _missing(pib) and not re.fullmatch(r"\d{9}", str(pib)):
        out.append(Violation("invalid_pib", "error", "employer_pib", pib, "9 digits", None, f"PIB {pib} is not 9 digits"))

    for name in DATE_FIELDS:
        if str(fields.get(name, "")).startswith("invalid:"):
            out.append(Violation("invalid_date", "error", name, fields[name][8:], None, None,
                                 f"{name} {fields[name][8:]} does not exist"))
    dates = {k: v for k, v in fields.items() if isinstance(v, date)}
    signed, start, amends = dates.get("signing_date"), dates.get("start_date"), dates.get("amends_contract_date")
    if signed and start and start < signed:
        out.append(Violation("date_order", "error", "start_date", start.isoformat(), None, None,
                             f"start_date {start} is before the signing date {signed}"))
    if kind == "contract" and signed and start and (start - signed).days > 366:
        out.append(Violation("date_order", "warning", "start_date", start.isoformat(), None, None,
                             "work starts more than a year after signing"))
    if signed and amends and amends > signed:
        out.append(Violation("date_order", "error", "amends_contract_date", amends.isoformat(), None, None,
                             f"amends a contract of {amends}, after the annex itself was signed ({signed})"))
    if signed and uploaded and signed > uploaded:
        out.append(Violation("date_order", "warning", "signing_date", signed.isoformat(), None, None,
                             f"signed on {signed}, after it was uploaded ({uploaded})"))

    for name, (low, high, limit, reference, message) in LEGAL_LIMITS.items():
        value = fields.get(name)
        if value is not None and ((low is not None and value < low) or (high is not None and value > high)):
            out.append(Violation("conflicts_with_law", "error", name, value, limit, reference,
                                 f"{message}; the document says {value}"))
    return out


# ---------------------------------------------------------------------------------------------
# Audit: the LLM reads the fields, the rules above judge them
# ---------------------------------------------------------------------------------------------

class ExtractedFields(BaseModel):
    """What the model must return. Parsing is strict: a wrong type or an impossible date fails the
    audit instead of being guessed around."""
    model_config = ConfigDict(extra="ignore", coerce_numbers_to_str=True)

    document_type: Literal["contract", "annex", "law", "other"]
    employer_name: str | None = None
    employer_pib: str | None = None
    employee_name: str | None = None
    position: str | None = None
    gross_salary: float | None = None
    net_salary: float | None = None
    currency: str | None = None
    annual_leave_days: int | None = None
    probation_months: int | None = None
    contract_term_type: Literal["indefinite", "fixed"] | None = None
    fixed_term_months: int | None = None
    notice_period_days: int | None = None
    signing_date: date | None = None
    start_date: date | None = None
    amends_contract_date: date | None = None


EXTRACTION_PROMPT = """You extract fields from one Serbian employment document (a job contract, an annex to one, a law, or something else).
Reply with one JSON object and nothing else, with exactly these keys:
{"document_type": "contract" | "annex" | "law" | "other",
 "employer_name": string, "employer_pib": string, "employee_name": string, "position": string,
 "gross_salary": number, "net_salary": number, "currency": string (ISO code, e.g. "RSD"),
 "annual_leave_days": integer, "probation_months": integer,
 "contract_term_type": "indefinite" | "fixed", "fixed_term_months": integer,
 "notice_period_days": integer (notice when the EMPLOYEE resigns),
 "signing_date": "YYYY-MM-DD", "start_date": "YYYY-MM-DD" (work starts, or the annex takes effect),
 "amends_contract_date": "YYYY-MM-DD" (only for an annex: the date of the contract it amends)}
Use null for anything the document does not state. Copy values exactly as written; never fill in what the law would allow.
Write numbers as plain JSON numbers ("180.000,00 dinara" is 180000, "tri meseca" is 3) and dates as YYYY-MM-DD."""

# shortcut: only the start of a document goes to the model (contracts are a few pages; a law's
# opening is enough to call it a law). Send everything once contracts longer than this turn up.
MAX_CHARS = 12_000


def parse_extraction(text: str) -> ExtractedFields:
    """The model's reply as validated fields. Tolerates a ```json fence around the object."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return ExtractedFields.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"The model did not return valid contract fields: {e}") from e


def extract(document_text: str) -> tuple[ExtractedFields, dict]:
    reply, usage = llm.chat(
        [{"role": "system", "content": EXTRACTION_PROMPT},
         {"role": "user", "content": document_text[:MAX_CHARS]}],
        response_format={"type": "json_object"},
    )
    return parse_extraction(reply), usage


def audit(conn, document_id: int) -> dict | None:
    """Extract the document's contract fields and check them against the Labour Law. None if the
    document does not exist."""
    row = conn.execute("SELECT filename, created_at FROM documents WHERE id = %s", (document_id,)).fetchone()
    if row is None:
        return None
    filename, created_at = row
    chunks = conn.execute("SELECT page, content FROM chunks WHERE document_id = %s ORDER BY chunk_index",
                          (document_id,)).fetchall()
    text = rebuild_text(chunks)[0]
    fields, usage = extract(text)
    violations = check(fields.document_type, fields.model_dump(), created_at.date())
    return {
        "document_id": document_id,
        "filename": filename,
        "extracted": fields.model_dump(mode="json"),
        "violations": [asdict(v) for v in violations],
        "has_violations": bool(violations),
        "truncated": len(text) > MAX_CHARS,  # a "missing field" may be in the part the model never saw
        "usage": usage,
    }
