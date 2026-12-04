"""Preflight check: is this Legal RAG deployment safe to put traffic (and n8n) on?

Checks, each printed as PASS / FAIL:
  1. health      GET /health answers 200 (the API is up and reaches its database).
  2. duplicates  no two documents hold the same text (same text_hash), e.g. a CRLF and an LF copy.
  3. webhooks    every subscription has a valid URL and events, and its latest delivery did not fail.
  4. audit       dry run, no LLM calls: the Labour Law rules flag a known-bad annex, and every indexed
                 contract or annex can be read and checked (its findings are listed, not failed on).

Exit code 0 when everything passes, 1 otherwise, so CI and deploy scripts can gate on it.

Usage: python -m scripts.preflight_check [--api http://localhost:8000]
Reads API_KEY (sent as X-API-Key) and DATABASE_URL from the environment, like the API does.
Inside Docker: docker compose exec api python -m scripts.preflight_check
"""
import argparse
import os
import sys

import httpx

from app import db
from app.chunking import rebuild_text
from app.compliance import check
from app.webhooks import Event
from scripts.validate_data import document_type, extract_fields

EVENTS = set(Event.__args__)

# A known-bad annex: 18 days of annual leave is below the 20-day minimum (Zakon o radu, čl. 69).
KNOWN_BAD_ANNEX = """ANEKS I UGOVORA O RADU

Zaključen dana 20.08.2026. godine u Nišu između:
1. Poslodavca: Primer Softver d.o.o., Niš, PIB 100000001, i
2. Zaposlene: Ana Jović iz Niša.

Član 1.
Ovim aneksom menja se Ugovor o radu zaključen dana 15.03.2026. godine.

Član 4.
Zaposlena ima pravo na godišnji odmor u trajanju od 18 radnih dana u kalendarskoj godini.
"""


def check_health(api: httpx.Client) -> list[str]:
    response = api.get("/health")
    return [] if response.status_code == 200 else [f"/health answered {response.status_code}: {response.text[:200]}"]


def check_duplicates(conn) -> list[str]:
    rows = conn.execute(
        "SELECT array_agg(id ORDER BY id), array_agg(filename ORDER BY id) FROM documents "
        "WHERE text_hash IS NOT NULL GROUP BY text_hash HAVING count(*) > 1"
    ).fetchall()
    return [
        f"documents {ids} hold the same text ({', '.join(dict.fromkeys(names))}); keep {ids[0]}, "
        f"delete the rest with DELETE /documents/{{id}}"
        for ids, names in rows
    ]


def check_webhooks(api: httpx.Client) -> list[str]:
    response = api.get("/webhooks")
    if response.status_code != 200:
        return [f"GET /webhooks answered {response.status_code}: {response.text[:200]}"]
    problems = []
    for sub in response.json():
        name = f"webhook {sub['id']} ({sub['url']})"
        if not sub["url"].startswith(("http://", "https://")):
            problems.append(f"{name}: URL is not http(s)")
        if not sub["events"] or set(sub["events"]) - EVENTS:
            problems.append(f"{name}: events {sub['events']} are not all in {sorted(EVENTS)}")
        deliveries = api.get(f"/webhooks/{sub['id']}/deliveries", params={"limit": 1}).json()
        if deliveries and deliveries[0]["status"] == "failed":
            last = deliveries[0]
            problems.append(f"{name}: latest delivery failed after {last['attempts']} attempt(s) "
                            f"(HTTP {last['response_code']}, {last['error']}); is the n8n workflow still published?")
    return problems


def check_audit(conn) -> tuple[list[str], list[str]]:
    """Problems, and notes on what the dry run found in the indexed documents."""
    problems, notes = [], []
    codes = {(v.code, v.field) for v in check("annex", extract_fields(KNOWN_BAD_ANNEX))}
    if ("conflicts_with_law", "annual_leave_days") not in codes:
        problems.append(f"the rules did not flag 18 days of annual leave in the known-bad annex (got {sorted(codes)})")
    for document_id, filename in conn.execute("SELECT id, filename FROM documents ORDER BY id").fetchall():
        chunks = conn.execute(
            "SELECT page, content FROM chunks WHERE document_id = %s ORDER BY chunk_index", (document_id,)
        ).fetchall()
        text, _, _ = rebuild_text(chunks)
        kind = document_type(text)
        if kind not in ("contract", "annex"):
            continue
        try:
            violations = check(kind, extract_fields(text))
        except Exception as e:  # one unreadable document must not hide the others
            problems.append(f"document {document_id} ({filename}): audit rules raised {e!r}")
            continue
        found = "; ".join(v.message for v in violations) or "no findings"
        notes.append(f"document {document_id} ({filename}, {kind}): {found}")
    return problems, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=os.getenv("LEGAL_RAG_API", "http://localhost:8000"))
    args = parser.parse_args()
    headers = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}

    failed = False

    def report(name: str, problems: list[str]) -> None:
        nonlocal failed
        failed |= bool(problems)
        print(f"{'FAIL' if problems else 'PASS'}  {name}")
        for p in problems:
            print(f"      - {p}")

    with httpx.Client(base_url=args.api, headers=headers, timeout=10) as api, db.connect() as conn:
        try:
            report("health", check_health(api))
        except httpx.HTTPError as e:
            report("health", [f"{args.api} is not reachable: {e}"])
            return 1
        report("duplicates", check_duplicates(conn))
        report("webhooks", check_webhooks(api))
        problems, notes = check_audit(conn)
        report("audit (dry run)", problems)
        for n in notes:
            print(f"      · {n}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
