# 5-day deployment playbook

How I'd put Legal RAG Assistant and its n8n nodes into production at a customer (a law firm, an HR department, an accounting office) in one time-boxed week. Every day ends with something the customer signs off on. If a day's exit criteria aren't met, the next day doesn't start: a broken index or an unmeasured baseline only gets more expensive once workflows depend on it.

Everything below uses commands and files from this repository.

**Ask for these before day 1:**
- 20–50 representative documents: the laws they work under, contract templates, real (anonymised) contracts and annexes.
- 25 real questions from their inbox or ticketing system, plus who answered each one and how.
- The systems of record that results must land in (a sheet, an ERP, a ticketing system) and the chat tool they live in.
- One named person who approves legal answers, and one admin who will own n8n after handover.

---

## Day 1: discovery, security and the data-hygiene gate

**Pick one workflow.** Map where questions arrive (email, Slack, a form), who answers them today, how long it takes, and what a wrong answer costs. Automate the highest-volume path first. Write the others down as later phases.

**Lock down the deployment before any customer document arrives:**
- `API_KEY` in `.env` (`openssl rand -hex 32`). Every call except `/` and `/health` then needs `X-API-Key`.
- `MAX_UPLOAD_MB` in `.env` (default 25) if the customer has larger files. Bigger uploads get HTTP 413.
- `docker compose -f docker-compose.yml -f docker-compose.server.yml up -d --build`. The database is not published to the host (with `docker-compose.yml` alone it listens on `127.0.0.1:5432` only, so other machines need an SSH tunnel), and the API and n8n share a private Docker network (`nginx-net`). n8n calls `http://legal-rag-api:8000`, and the API calls n8n's webhooks over the same network.
- n8n credentials are encrypted with `N8N_ENCRYPTION_KEY` (`deploy/n8n/.env`). Store both secrets in the customer's vault, not in chat.
- Agree on where document text may go. Documents are sent to the LLM provider for embeddings and answers. If that isn't acceptable, use Azure OpenAI in their region or Ollama on their own hardware. The provider is one `.env` change (README, *AI providers*).

**Data-hygiene gate.** Index the corpus into a staging database first, then run:

```bash
docker compose exec api python -m scripts.validate_data --out eval/data_validation.json
```

It exits with status 1 on any error: duplicate files or text, empty or tiny chunks, broken article numbering, impossible dates, contracts missing parties, PIB or dates, annexes pointing at a contract date that doesn't exist, and terms outside the Labour Law. Go through every finding with the customer and decide: fix the source document, exclude it, or accept it and write down why. Nothing reaches the production index until the script exits 0, or every remaining finding has a recorded decision. Promote the clean index with `pg_dump -Fc` / `pg_restore`. That moves documents, chunks and the embedding cache, so nothing is embedded twice.

`validate_data.py` reads contract fields with regular expressions written for the sample templates. For the customer's templates, either add their wording to `FIELDS` (about an hour) or rely on the LLM-based audit from day 4.

**Write down the human-in-the-loop boundaries** and have the approver sign them:

| The system does this alone | A person approves it | Never automated |
|---|---|---|
| Index, search, draft an answer with sources, audit a contract, flag what it can't answer | Any answer that leaves the company; any change to a contract; closing a compliance finding | Sending legal advice without review; deleting documents from a workflow |

**Exit criteria:** one workflow chosen and its owner named; API key and private network in place; `validate_data` exits 0 on the staging index, or every remaining finding has a recorded decision; HITL table signed.

---

## Day 2: corpus indexing and the evaluation baseline

**Index and spot-check.** `docker compose exec api python -m scripts.ingest_dir data`. Open five documents in the web UI and check that chunks follow their structure: one article (`Član N` / `Члан N`) per chunk, continuations labelled `(nastavak)`. If their documents use other headings ("Article 5", "Tačka 3"), extend the chunker. That's a core API change, not something to patch in a workflow.

**Build a customer test set:** 25 questions in `eval/<customer>.jsonl`, in the format documented at the top of `scripts/harness.py`. Take them from the real questions collected before day 1, and write the reference answers with their expert. A mix that has caught real failures here: 10 factual, 5 about one specific contract, 3 where a contract and the law (or an annex and its contract) disagree, 4 that the documents don't answer, 3 with a false premise.

```bash
python -m scripts.harness eval/<customer>.jsonl --check            # test set vs index, no LLM calls
python -m scripts.harness eval/<customer>.jsonl --retrieval-only   # Hit@5 and MRR for every search mode
python -m scripts.harness eval/<customer>.jsonl --judge-model <a different model> --out eval/runs/<customer>-baseline
```

Pick the search mode with the best retrieval, and keep the baseline report: it's the number every later change is judged against.

**Exit criteria (targets I'd agree with the customer up front):** Hit@5 ≥ 0.9; no ungrounded answers; every unanswerable question refused. If retrieval misses, fix chunking or the corpus now. Workflows built on bad retrieval only hide it.

---

## Day 3: the core event-driven workflow (Legal RAG Trigger + human review)

**Install and connect.** In n8n: *Settings → Community Nodes → Install* `n8n-nodes-legal-rag`. Create a *Legal RAG API* credential with base URL `http://legal-rag-api:8000` and the API key. *Test* checks both.

**Intake with review.** Import [`02-email-answer-slack-review.json`](../n8n-nodes-legal-rag/examples/02-email-answer-slack-review.json) (email → Ask → the approver gets the draft with sources in Slack → *Send reply / Don't send*), or [`01-legal-qa-webhook.json`](../n8n-nodes-legal-rag/examples/01-legal-qa-webhook.json) for a form or an internal tool. Swap Slack for Teams if that's where the approver lives.

**Escalation without polling.** Import [`05-unanswered-question-escalation.json`](../n8n-nodes-legal-rag/examples/05-unanswered-question-escalation.json). The Legal RAG Trigger subscribes to `answer.flagged`, which the API sends whenever `/ask` returns `answered: false`, whichever channel asked: the web app, the email workflow or an AI Agent. Every unanswered question reaches `#legal-triage` within seconds, with the passages the assistant looked at.

**Prove the connection end to end:**
1. Activate the workflow. `GET /webhooks` now lists its URL and events (the secret is masked).
2. `POST /webhooks/{id}/test` sends a signed `webhook.test` event and returns the receiver's HTTP status. 200 means n8n received it and the signature checked out.
3. Send five questions from the test set (three answerable, two not) through the real intake channel, with the real approver.

**Exit criteria:** the approver approved or rejected real drafts in their own tool; both unanswerable questions reached triage; `GET /webhooks/{id}/deliveries` shows every delivery `delivered`.

---

## Day 4: automated compliance auditing

**Audit every new document as it lands.** Import [`04-event-driven-contract-audit.json`](../n8n-nodes-legal-rag/examples/04-event-driven-contract-audit.json): `document.indexed` → *Audit Contract* → *IF has_violations* → `#legal-compliance` alert listing each finding with its article, and one row per audit in a log. Replace the Google Sheets node with their system of record (Jira, ServiceNow, or the HTTP Request node for an ERP). The audit output is flat (`has_violations`, `violations_count`, `violations`, `extracted`), so it maps without a Code node.

**How the audit decides.** The LLM only reads the fields (parties, PIB, salary, leave, probation, term, notice, dates) into a strict schema. A reply that doesn't fit the schema fails the audit instead of being guessed around. The rules are deterministic code in `app/compliance.py`: leave under 20 working days (čl. 69), probation over 6 months (čl. 36), fixed term over 24 months (čl. 37), employee notice outside 15–30 days (čl. 178), impossible or out-of-order dates, missing mandatory fields. `validate_data.py` uses the same rules, so the batch check and the live audit can't disagree.

**Calibrate with their lawyer.** Run the audit on ten contracts whose problems the lawyer already knows, including one with a planted defect like `samples/aneks_ugovora_ana_jovic.txt` (18 days of leave). Compare the extracted fields with the documents, field by field. A field the model misses surfaces as `missing_contract_field`, so a person looks at it rather than it passing silently.

**Backfill.** Documents indexed before the workflow existed never fired `document.indexed`. Run a one-off workflow over them: Manual Trigger → *Document: Get Many* → *Audit Contract* → the same log.

**Exit criteria:** every known defect in the calibration set is flagged; the lawyer signs off on the rule list and on what counts as an alert and what only goes to the log.

---

## Day 5: handover, observability and ownership

**Watch the webhooks.** Every delivery is a row in `webhook_deliveries` with its status, attempts, the receiver's HTTP code and error. Failed deliveries are retried 3 times (1, 2 and 4 seconds apart) on network errors, 5xx, 408 and 429, and deliveries still pending when the API stopped are resumed when it starts again. Leave a scheduled check that pages someone:

```sql
SELECT s.url, d.event, d.response_code, d.error, d.created_at
FROM webhook_deliveries d JOIN webhook_subscriptions s ON s.id = d.subscription_id
WHERE d.status = 'failed' AND d.created_at > now() - interval '1 day';
```

or per subscription, `GET /webhooks/{id}/deliveries`.

**Runbook:**

| Symptom | Check | Fix |
|---|---|---|
| The trigger never fires | `GET /webhooks`: is the workflow's URL listed? `GET /webhooks/{id}/deliveries`: what error? | Not listed: re-activate the workflow. `ConnectError`: the API can't reach n8n's `WEBHOOK_URL`; put both on the same Docker network |
| Trigger executions fail with 401 | The trigger's stored secret no longer matches the registration | Deactivate and re-activate the workflow; it re-registers with a new secret |
| An unanswerable question wasn't escalated | `/ask` returned `answered: true` for it | Add the answer's wording to the refusal test in `tests/`, fix `REFUSAL` in `app/rag.py`, add the question to the test set |
| "Not in the documents" for something that is | `harness --retrieval-only` on the question; is the document indexed? | Re-index, or fix chunking (a day-2 problem) |
| A DOCX indexed before an extraction fix is missing its tables, footnotes or form fields | Compare its passages with the original file | The same file is rejected as already indexed (409) until its entry is gone: `DELETE /documents/{id}`, then upload it again. It gets a new id, and unchanged passages reuse their cached embeddings |
| 502 "free daily quota is used up" | Provider quota | Switch `CHAT_MODEL` or move to a paid tier |
| Audit fails with "did not return valid contract fields" | The model's JSON didn't fit the schema | Re-run it once; if it persists, try a stronger `CHAT_MODEL` for that document |

**Who changes what after handover:**
- **The customer edits the workflow** for anything about their process: channels and messages, approvers and timeouts, which events start what, sheet columns, company policy stricter than the law (e.g. "flag anything under 25 days of leave" is an IF on `extracted.annual_leave_days`).
- **They request a node update** when every workflow would otherwise rebuild the same integration logic: a new API operation, a new auth method, a new event type.
- **They request an API change** when the logic is about the data: a new law or its limits, a new document type, retrieval or refusal behaviour. Each one comes with new test cases and a harness run against the baseline.

**Hand over:** the baseline and final evaluation reports, the data-validation decisions, the signed HITL table, this runbook, and the list of credentials with their owners.

**Exit criteria:** the customer's admin redeploys from scratch, re-runs `harness --check` and the evaluation, and gets the same numbers without me.

---

## Decision matrix: custom node, workflow logic, core API, or push back

Rules of thumb, in the order I apply them:
1. **Push back** when the request takes a person out of a legal decision, works around a missing API capability (polling, scraping the UI), or has no evaluation showing it's needed.
2. **Core API** when the logic is about the data (legal rules, what counts as "answered", retrieval), so the web UI, the node, the evaluation and every workflow share one implementation.
3. **Custom node** when several workflows need the same integration logic (auth, signatures, multipart upload, response shaping) and it shouldn't be rebuilt in each.
4. **Workflow logic** for everything specific to one customer's process, so they can change it without a release.

| Request | Decision | Why |
|---|---|---|
| "Start a workflow when a document is indexed" | Node: Legal RAG Trigger (v0.2.0) | Needed outbound webhooks in the API first; polling dressed up as a trigger was pushed back until then |
| "Verify that events really come from the API" | Node | HMAC verification is the same in every workflow; the trigger does it and rejects bad signatures with 401 |
| "Check contracts against the Labour Law" | Core API + node operation | The law applies to every Serbian employer; one rule set serves the API, the batch validation and the node |
| "Extract our five checklist terms into our sheet" | Workflow | One customer's checklist ([example 03](../n8n-nodes-legal-rag/examples/03-contract-intake-sheet.json)); they edit it without a release |
| "Flag contracts under our collective agreement's 25 days" | Workflow | Company policy on top of the law: an IF on `extracted.annual_leave_days` |
| "Post escalations to Teams, not Slack" | Workflow | Swap one node |
| "Support another law with its own limits" | Core API | New rules in `app/compliance.py`, with test cases and a baseline run |
| "Auto-reply to legal emails" | Push back | 98% accuracy still means about 1 wrong answer in 50; the model drafts, a person approves |
| "Check for new documents every minute" | Push back | Use `document.indexed`; polling adds load and delay for nothing |
| "Fine-tune a model on our contracts" | Push back, for now | The evaluation shows retrieval finds the right passage; fix prompts and data first, and revisit only if generation is measurably the bottleneck |
