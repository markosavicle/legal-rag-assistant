# Changelog

## Unreleased

- **Question → Ask** returns `unsupportedClaims` (claims the API removed because the passages do not support them) and `groundingVerified`: true when every claim was checked, false when the check failed and the answer may contain unsupported claims, null when no check was made. The check is on when the API runs with `GROUNDING_CHECK=true`.
- **Document → Audit Contract** returns `truncated`: true when the contract was too long to send whole, so a "missing field" finding may be in the unread part.
- Upload output and the `document.indexed` event include `pages_without_text`: PDF pages with no extractable text (usually scans), which are not searchable.

## 0.2.0

- **Legal RAG Trigger** (new node): starts a workflow on `document.indexed`, `document.deleted` or `answer.flagged`. Registers its webhook with the API on activation and removes it on deactivation; replaces a registration whose secret was lost; checks every delivery's HMAC-SHA256 `X-Legal-RAG-Signature` against the raw body and answers 401 to anything unsigned or tampered with.
- **Document → Audit Contract**: checks a contract or annex against the Labour Law; returns `has_violations`, `violations_count`, `violations` (code, severity, field, actual value, legal limit, article) and `extracted`.
- Upload output now includes `language_script` (`latin` or `cyrillic`).
- End-to-end test (`test/e2e.test.mjs`) of both nodes against the live API, run in CI.
- Two example workflows: document indexed → audit → Slack + audit log; unanswered question → Slack triage.
- Needs the Legal RAG Assistant API from the same release (`/webhooks`, `/documents/{id}/audit`).

## 0.1.0

First release.

- **Question → Ask**: answer with `answered` flag, cited passages only, and `citationsText` for messages; optional document scope, search mode and number of passages; *Simplify* off returns the raw response.
- **Passage → Search**: retrieval only, scoped to chosen documents.
- **Document → Upload / Get Many / Delete**: upload from binary data with duplicate-safe re-runs.
- **Legal RAG API** credential: base URL and API key (`X-API-Key`), with a connection test.
- Usable as an AI Agent tool.
- Three example workflows: Q&A webhook, email → Slack review → reply, contract intake → Google Sheet.
