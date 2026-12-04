from app import db
from scripts.preflight_check import check_audit, check_duplicates


def test_duplicates_are_reported_and_the_audit_dry_run_passes(database):
    with db.connect() as conn:
        ids = [conn.execute("INSERT INTO documents (filename, file_hash, text_hash) VALUES (%s, %s, 'same') "
                            "RETURNING id", (f"copy{i}.txt", f"bytes{i}")).fetchone()[0] for i in range(2)]
        try:
            problems = check_duplicates(conn)
            assert len(problems) == 1 and f"keep {ids[0]}" in problems[0]
            assert check_audit(conn)[0] == []  # the rules still flag the known-bad annex
        finally:
            conn.execute("DELETE FROM documents WHERE id = ANY(%s)", (ids,))
        assert check_duplicates(conn) == []
