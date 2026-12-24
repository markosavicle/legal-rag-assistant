# Legal RAG Assistant

[![Tests](https://github.com/markosavicle/legal-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/markosavicle/legal-rag-assistant/actions/workflows/tests.yml)
[![n8n node](https://github.com/markosavicle/legal-rag-assistant/actions/workflows/n8n-node.yml/badge.svg)](https://github.com/markosavicle/legal-rag-assistant/actions/workflows/n8n-node.yml)
[![npm](https://img.shields.io/npm/v/n8n-nodes-legal-rag)](https://www.npmjs.com/package/n8n-nodes-legal-rag)
[![npm downloads](https://img.shields.io/npm/dm/n8n-nodes-legal-rag)](https://www.npmjs.com/package/n8n-nodes-legal-rag)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A question-answering app over legal documents (laws, contracts, regulations) built on Retrieval-Augmented Generation. Upload PDF, DOCX or TXT files, ask questions in Serbian (Latin or Cyrillic) or English, and get answers grounded in the documents with numbered citations to the source passages.

**Stack:** Python, FastAPI, PostgreSQL + pgvector, any OpenAI-compatible LLM API (Google Gemini, OpenAI, Azure OpenAI, Ollama), Docker, n8n (custom TypeScript node)

## At a glance

**Problem.** Legal, HR and accounting teams spend hours looking up answers in laws and contracts. Generic chatbots invent article numbers, can't read official Serbian Cyrillic PDFs, and don't say when the answer isn't there.

**Solution.** A self-hosted assistant that indexes your laws and contracts, answers in Serbian (Latin or Cyrillic) or English, cites the exact passage for every sentence, and says so when the documents don't answer the question. It also audits contracts against the Labour Law. Published n8n nodes put it into email, Slack and form workflows, with a person approving every outgoing answer, and signed webhooks start workflows the moment a contract is indexed or a question goes unanswered.

**Results** on a 100-question test set over the Labour Law and fictional contracts ([full report](eval/runs/final/report.md)):

| Measure | Result |
|---|---|
| Correct answer that cites the right passage | 98/100 (91 before the fixes described below) |
| Right passage among the top 5 retrieved | 87/87 answerable questions |
| Hallucinated answers (judge) | 0 |
| Correct "not in the documents" for unanswerable questions | 13/13 |
| Retrieval on the Cyrillic PDF, before → after transliteration | Hit@5 0.00 → 1.00 |
| Average time per answer (free-tier Gemini lite model) | 10.9 s |

These are test-set numbers from one run, not production measurements. See [real answers from that run](examples/demo/) for what the output looks like.

> **Ukratko (SR):** Privatni AI asistent za zakone i ugovore koji radi na vašem serveru. Odgovara na srpskom (latinica ili ćirilica) ili engleskom, uz svaki odgovor navodi tačan član ili pasus, i kaže kad odgovor nije u dokumentima. Na testu od 100 pitanja: 98 tačnih odgovora sa ispravnim citatom i nijedan izmišljen odgovor. Povezuje se sa n8n-om (objavljen community node), pa pitanje iz mejla postaje nacrt odgovora koji čovek odobri u Slacku.

## How it works

```
upload ─► extract text ─► join pages ─► split by article (Član N) ─► chunk ─► normalise ─► embed (cached) ─► Postgres
                                                                                                              │
question ─► normalise ─┬─► semantic search (pgvector, cosine similarity) ──┐                                   │
                       └─► keyword search (article lookup + full-text) ────┴─► one mode, or fused (RRF) ─► top-k chunks
                                                                                                              │
                                                        LLM with grounded prompt ─► answer with [n] citations ◄┘
```

- **Legal-aware chunking.** The whole document is split on article headings (`Član N` / `Члан N`, including amended `Član 111.*`) before anything else, so a chunk never mixes two articles, and an article that crosses a page break stays together. Long articles are cut into ~800-character chunks with 150 characters of overlap at paragraph or sentence boundaries, and every continuation chunk is labelled `Član N (nastavak)`.
- **Cyrillic and Latin.** The official Zakon o radu PDF is Cyrillic. Text is transliterated to Latin and stripped of amendment footnote asterisks (`dve* prosečne zarade`) for embeddings and search only, so a question in either script finds a document in either script, while sources are still shown in the original.
- **Three search modes.** Semantic search finds passages with similar meaning. Keyword search first looks up any article the question names ("član 62", "članom 36"), then runs Postgres full-text search over **stemmed** text: a light Serbian stemmer (`app/stemmer.py`) reduces odmor/odmora/odmoru to one form and folds diacritics, so "godisnji" matches "godišnji". Hybrid merges both rankings with Reciprocal Rank Fusion.
- **Ask about specific documents.** Every search can be limited to chosen documents: tick documents in the UI (or click *Only*), or pass `"documents": [ids]` to `/ask`. With two job contracts uploaded, "Kolika je zarada?" answers for one contract, or compares both when both are selected.
- **Grounded answers.** The model may only use the retrieved passages, must cite them as `[n]`, must answer in the question's script, and must say so when the answer is not in the documents.
- **Cost control.** Embeddings are cached in Postgres by content hash, so re-indexing unchanged text costs nothing. Uploading the same file twice is rejected. Requests are paced to stay within free-tier per-minute quotas. Every answer reports token usage and how long search and generation took.
- **Evaluation.** A 100-question harness (`scripts/harness.py`) scores retrieval, answers and citations with rule-based checks and an LLM judge, and gives each failure a root cause. `scripts/validate_data.py` checks the ingested documents for duplicates, missing fields and inconsistent dates.

## Evaluation

The evaluation harness (`scripts/harness.py`) runs a 100-question test set through the whole pipeline. For each question it scores retrieval, the answer and the citations, using both rule-based checks and an LLM judge, and gives every failure one root cause. `scripts/validate_data.py` checks the ingested documents themselves.

### Test set

`eval/testset.jsonl` has 100 questions over four documents: the Serbian Labour Law (Cyrillic PDF), two fictional job contracts, and a fictional annex to one of them.

| Category | Cases | What it tests |
|---|---|---|
| factual | 40 | One fact from the law |
| cyrillic | 4 | Question in Cyrillic |
| article | 6 | Names an article ("Šta propisuje član 62?"), including numbers that appear twice in the PDF |
| contract | 12 | One contract |
| comparison | 5 | Both contracts at once |
| conflict | 7 | Documents disagree: annex vs contract (salary, remote work, leave), contract vs law, a wrong date in the annex |
| ambiguous | 11 | Vague ("Koliko traje odmor?"), no diacritics, slang, English, or which contract is meant is not said |
| out_of_scope | 10 | Not in the documents, including near misses (net salary when only gross is given, a home address when only the city is) |
| false_premise | 5 | The question assumes something false ("Pošto zakon dozvoljava probni rad od godinu dana…") |

Each case lists the documents it is asked about (as if ticked in the UI), the phrase(s) the right passage contains, a reference answer (with grading notes where the right answer is "it depends"), and terms the answer must or must not contain. `--check` verifies that every expected phrase really exists in its documents, so a retrieval miss is never a typo in the test set. That check caught one mistake while I was building the set.

### What is scored

- **Retrieval:** does the top-k contain the expected passage(s)? Hit@k, recall and MRR, for all three search modes.
- **Rule-based checks:** required and forbidden terms (matched across scripts and with or without diacritics), refusal phrasing for unanswerable questions, whether a cited passage holds the expected text, citations to passages that don't exist, and numbers in the answer that appear in no retrieved passage (a cheap hallucination signal).
- **LLM judge:** a different model (`gemini-3.1-flash-lite`) than the one answering (`gemini-3.5-flash-lite`) decides whether the answer is *correct* against the reference and whether it is *grounded* in the retrieved passages. When the rules and the judge disagree, the report lists the case for a person to look at.
- **Root cause of each failure:** `missed_retrieval` (right passage not retrieved), `hallucination` (answered an unanswerable question, or stated something not in the passages), `wrong_citation` (right answer, wrong or missing citation), `false_abstention` (said "not found" although the passage was retrieved), `incomplete_answer`.

A case passes when the judge says correct and the answer cites the expected passage.

### Results

| | Baseline | After fixes |
|---|---|---|
| **Overall pass** | **91/100** | **98/100** |
| Answer accuracy (answerable) | 80/87 (92%) | 85/87 (98%) |
| Correct refusal (unanswerable) | 12/13 (92%) | 13/13 (100%) |
| Cites the expected passage | 84/87 (97%) | 87/87 (100%) |
| Grounded (judge) | 100% | 100% |
| Rules agree with judge | 89/94 | 93/94 |
| Retrieval Hit@5 / MRR (semantic) | 1.00 / 0.90 | 1.00 / 0.91 |

| Failure category | Baseline | After fixes |
|---|---|---|
| missed_retrieval | 0 | 0 |
| hallucination | 1 | 0 |
| wrong_citation | 1 | 0 |
| false_abstention | 3 | 1 |
| incomplete_answer | 4 | 1 |

Retrieval in the other modes, after fixes: keyword Hit@5 0.79 (MRR 0.62), hybrid 0.89 (MRR 0.75). Semantic stays the default.

By category after fixes, every category passes 100% except article (5/6) and false_premise (4/5). In the baseline, conflict (5/7) and ambiguous (8/11) were the weakest. Full reports: `eval/runs/baseline/report.md` and `eval/runs/final/report.md`; per-question answers and judge reasons are in each folder's `results.json`.

**Retrieval was never the problem:** semantic search found the right passage for all 87 answerable questions in both runs. Every failure happened after retrieval.

### What the failures showed, and what changed

| Baseline failure | Root cause | Fix |
|---|---|---|
| "Koliko dana godišnjeg odmora ima Ana Jović?" gave contract (22) and annex (18) side by side without saying which applies | incomplete_answer | Prompt: an annex changes the contract it amends; give its value as the one that applies |
| Contract-vs-law question, "Kolika je zarada?" over all documents, and a false premise ("which article gives 30 days of leave?") answered "I could not find it in the documents." in English | false_abstention | Prompt: answer per document when the question doesn't say which; correct a wrong premise; refuse only when no passage is relevant, and in the question's language |
| "Koliko traje probni rad?" over all documents answered only with the law's 6 months | incomplete_answer | Same per-document rule; now names both contracts and the law |
| "Koja je adresa stanovanja Nikole Ilića?" → "u Beogradu" | hallucination | Prompt: when only part of the answer is there, say what is missing, and never pass off a related fact (a city) as the one asked for (an address) |
| "Šta je uređeno članom 36?" summarised only part of the article | incomplete_answer | Article lookup now runs in semantic mode too, so a named article is always retrieved whole. **Still fails:** the full article is retrieved, but the summary leaves parts out |

Data validation also found two problems in how the law was ingested (below), and both are fixed: article 147 had been merged into article 146, and asking for an article by number could return a different article with the same number.

**Fixes to the evaluation itself**, kept separate so they aren't counted as system gains:
- The `wrong_citation` case (law-38) cited article 79, which answers the question more directly than the passage I had marked as expected. Both passages are now accepted.
- One reference answer (amb-08) asked for more than the question did.
- Three rule terms were too strict ("ana" doesn't match "Anu"), and the refusal detector didn't know "Ne mogao sam da pronađem". The judge was right every time; `--regrade` re-scores a saved run after a rule change without new LLM calls.

Of the 7 points gained, 5 come from system changes (cf-03, cf-06, amb-05, amb-09, oos-10) and 2 from fixing the evaluation (law-38, amb-08). Without the evaluation fixes the after-fixes score would be 96/100.

**The last 2 failures, fixed in v0.2.0:**
- fp-03, a false premise ("which article gives everyone 30 days of leave?"): the model refused instead of correcting it with the 20-day minimum. Fix: the prompt separates a premise the passages contradict (correct it, leading with the passages' value) from a topic they don't mention (refuse, and don't offer related facts instead).
- art-03: the summary of article 36 left out its durations. Fix: asked what an article says, the model must summarise every rule in it, with durations, deadlines and limits. It now gives the 6-month maximum and the 5-working-day notice.

The first wording of the fp-03 fix ("answer that none gives it") broke something the scores didn't show. Two unanswerable questions (oos-04, fp-05) came back as "Nijedan dokument ne daje…" plus a related fact. The judge accepted both, but the rules didn't count them as refusals, so `/ask` would have returned `answered: true` and no `answer.flagged` event would have fired. The rules-vs-judge disagreement list caught it. The prompt was reworded, and "no article/document gives…" now counts as a refusal (re-scoring the 100 answers of the final run with the new rule changes none of them).

Re-run on the 21 cases most exposed to these prompt changes (article, false_premise, out_of_scope): **21/21**, rules agree with the judge 21/21 ([report](eval/runs/v0.2-targeted/report.md)). The full 100 were not re-run, to stay within the free tier's daily quota, so the headline numbers above are still the final run's. fp-03 now passes but still gets `answered: false`: its correction opens with "Zakon o radu ne propisuje…", which the refusal rule reads as "not in the documents", so it goes to a person. That's the safe direction.

Each run is a single pass of a free-tier lite model with temperature 0, so expect a point or two of noise between runs.

**Refusal language.** In the final run, 8 of the 14 refusals to Serbian questions came back in English ("Could not find the answer in the documents."), despite the prompt. Since then the API replaces an English refusal to a Serbian question with a fixed Serbian sentence in the question's script (`localize_refusal` in `app/rag.py`). A refusal carries no facts, so the scores above are unaffected.

### Data validation

```bash
docker compose exec api python -m scripts.validate_data --out eval/data_validation.json
```

- **SQL checks** (`scripts/data_checks.sql`, one query per check, 14 in all):
  - duplicates: files, documents with identical text, near-duplicate documents, repeated chunks;
  - missing fields: documents without chunks, empty filenames or hashes, empty chunks, tiny chunks, PDF chunks without a page number;
  - structural problems: gaps in chunk numbering, page numbers going backwards, all-zero embeddings, cached embeddings from another model, upload times in the future.
- **Python checks:**
  - search text and stems out of sync with the chunk text;
  - dates that do not exist (31.02.);
  - contracts and annexes missing key fields (signing date, start date, parties, PIB, position, salary);
  - dates in the wrong order (start before signing, annex signed before its contract);
  - an annex pointing at a contract date that doesn't exist;
  - one employer appearing with two PIBs;
  - contract terms outside the Labour Law's limits (leave under 20 days, probation over 6 months, fixed term over 24 months, employee notice outside 15–30 days);
  - gaps and repeats in a law's article numbering.

The script exits with status 1 on any error, so it can gate CI or a bulk ingest. `tests/test_validate_data.py` plants every kind of SQL problem in a rolled-back transaction to prove each check fires.

Findings on the current index:

| Finding | Severity | What it was | Action |
|---|---|---|---|
| `article_gaps`: article 147 never starts a chunk | warning | The PDF heading is `Члан 147. *` (space before the footnote asterisk), which the chunker didn't recognise, so article 147 was merged into 146 | Chunker fixed. The original PDF wasn't available, so `scripts/rechunk.py` rebuilt the document from its stored chunks: 1 chunk became 2, the other 383 came back identical, and only 2 new embeddings were computed. The warning is gone |
| `repeated_article`: articles 11–13 and 110–119 start two chunks each | warning | The consolidated text ends with transitional articles of the amending laws, which reuse those numbers. "član 110" returned both | Article lookup keeps the law's own article. Regression cases art-05 and art-06 were added. The warning stays, because the data really does contain both |
| `conflicts_with_law`: annex gives 18 days of annual leave | error | Planted in the fictional annex on purpose | Kept on purpose: test cases cf-03 and cf-04 rely on it |
| `annex_date_mismatch`: annex amends "the contract of 15.03.2025", the contract is dated 15.03.2026 | error | Planted on purpose | Kept on purpose: test case cf-07 relies on it |

All 14 SQL checks pass on the real data (no duplicates, missing fields or broken numbering).

### Running the evaluation

```bash
docker compose exec api python -m scripts.harness eval/testset.jsonl --check            # test set vs index, no LLM calls
docker compose exec api python -m scripts.harness eval/testset.jsonl --retrieval-only   # all search modes, no chat calls
docker compose exec api python -m scripts.harness eval/testset.jsonl --judge-model gemini-3.1-flash-lite --out eval/runs/latest
```

`--resume` continues after a free-tier quota stop. `--only cf-01 ambiguous` runs only some cases or categories. A full run makes about 200 chat calls, which takes roughly 20–40 minutes on the Gemini free tier. The run behind these numbers needs the annex indexed too: `curl -F "file=@samples/aneks_ugovora_ana_jovic.txt" http://localhost:8000/documents`.

The original smaller evaluation (`eval/questions.jsonl` with `scripts/evaluate.py` and `scripts/evaluate_answers.py`, 28 questions about the law only) still works. These findings from it still hold:
- Transliteration took retrieval on the Cyrillic PDF from 0.00 to 1.00.
- Handling footnote asterisks and keeping article numbers in keyword search improved results.
- A light Serbian stemmer took hybrid Hit@5 from 0.92 to 0.96.
- Remaining keyword misses are vocabulary mismatches, which is why semantic search is the default.

## n8n integration

The assistant also runs inside [n8n](https://n8n.io/) workflows through a custom community node, [`n8n-nodes-legal-rag`](n8n-nodes-legal-rag/) (TypeScript).

- **Legal RAG node:** Ask (answer + `answered` flag + only the cited passages), Search passages, Upload / list / delete documents, and **Audit Contract** (key terms checked against the Labour Law, with `has_violations` on top for an IF node). Document dropdowns load from the API. It also works as an AI Agent tool.
- **Legal RAG Trigger node** (v0.2.0): starts a workflow on `document.indexed`, `document.deleted` or `answer.flagged`. Activating the workflow registers its URL with the API, deactivating removes it, and every delivery's HMAC-SHA256 signature is checked (401 if it doesn't match).
- Both pass n8n's strict community-node lint, so the package qualifies for n8n Cloud verification. Details are in its [README](n8n-nodes-legal-rag/README.md).
- **API changes they needed:**
  - `/ask` returns `answered` and `citations`, so workflows can route unanswered questions to a person without parsing text. The evaluation harness uses the same refusal rule.
  - An optional `API_KEY` (sent as `X-API-Key`) protects the API once something on the network calls it.
  - **Signed outbound webhooks** (`app/webhooks.py`): subscriptions and every delivery attempt are stored in Postgres. Deliveries run in the background, so an upload or answer never waits on n8n. Each delivery is retried 3 times with backoff (1, 2, 4 s) and resumed after a restart, and it carries `X-Legal-RAG-Event`, `X-Legal-RAG-Delivery` (a UUID, the same on retries) and `X-Legal-RAG-Signature: sha256=…`.
  - **`POST /documents/{id}/audit`** (`app/compliance.py`): the LLM reads the contract's fields into a strict schema, and deterministic rules check them against the Labour Law. `scripts/validate_data.py` uses the same rules, so the live audit and the batch check can't disagree.
- **Example workflows** ([`n8n-nodes-legal-rag/examples/`](n8n-nodes-legal-rag/examples/)):
  - **Q&A webhook:** POST a question, get a cited answer as JSON; errors return 422.
  - **Email → draft → Slack review → reply:** an approved draft is emailed back; an unanswered question goes to an escalation channel.
  - **Contract intake form → checklist → Google Sheet:** an uploaded contract is indexed and its key terms are extracted into a row.
  - **Document indexed → audit → Slack + audit log:** every new contract is checked against the law the moment it lands, and violations go to `#legal-compliance` with their articles.
  - **Answer flagged → Slack triage:** any unanswered question, from any channel, reaches `#legal-triage` with the passages the assistant looked at.
- **Safety net on the live instance** (set up when the workflows were imported):
  - every Legal RAG workflow has **`Legal RAG: Workflow Error Catcher`** as its Error Workflow: an Error Trigger that writes the workflow, failed node, message and execution URL to an n8n data table (`Legal RAG errors`), so a failure is recorded even when nobody is watching;
  - the **Q&A webhook requires Header Auth** (`X-Webhook-Key`), and stays unpublished until that credential exists; an open webhook would let anyone spend the LLM quota;
  - Slack, SMTP, IMAP and Google Sheets nodes stay disabled or without credentials until the real accounts are connected, so a test run never posts or emails anyone.
  - Before publishing, `python -m scripts.preflight_check` (see Development) confirms the API, the index and the webhook subscriptions are healthy.
- **End-to-end test** (`n8n-nodes-legal-rag/test/e2e.test.mjs`, runs in CI): starts the real API on a throwaway database with a fake OpenAI-compatible server, then drives the compiled nodes against it. It covers trigger registration → upload → signed `document.indexed` → signature check (and rejection of a tampered body) → `answer.flagged` → Audit Contract catching the annex's 18 days of leave → deregistration.
- **Deployment playbook:** [`docs/FDE_DEPLOYMENT_PLAYBOOK.md`](docs/FDE_DEPLOYMENT_PLAYBOOK.md) is how I'd run a 5-day customer rollout of this: security and data-hygiene gate, eval baseline, event-driven workflows with human review, compliance auditing, and handover, plus a decision matrix for node vs workflow vs API vs push back.

### Self-hosted n8n

Both the API and n8n run on my Ubuntu 26.04 home server, next to the other services there:

| Service | Compose | Notes |
|---|---|---|
| n8n 2.43.7 (pinned) + Postgres 17 | [`deploy/n8n/`](deploy/n8n/) | Credentials encrypted with a generated `N8N_ENCRYPTION_KEY`; the community node persists in the `n8n-data` volume |
| Legal RAG API + Postgres/pgvector | `docker-compose.yml` + [`docker-compose.server.yml`](docker-compose.server.yml) | Database not published to the host; `API_KEY` required; restarts on boot |

Both join the `nginx-net` network that Nginx Proxy Manager uses, so n8n calls the API by container name (`http://legal-rag-api:8000`) and the API never has to be exposed beyond the LAN for n8n's sake. Webhooks go the other way: the API posts to the URL n8n registers, which is built from n8n's `WEBHOOK_URL`, so that address must be reachable from the API container. That holds for the server's LAN address, and for `http://n8n:5678/` on the shared network.

```bash
# n8n
cd deploy/n8n && cp .env.example .env   # fill in the two secrets: openssl rand -hex 32
docker compose -f docker-compose.yml -f docker-compose.nginx-net.yml up -d

# API (same .env as local, plus API_KEY)
docker compose -f docker-compose.yml -f docker-compose.server.yml up -d --build
```

The server's index was moved over with `pg_dump -Fc` / `pg_restore` (4 documents, 413 chunks, 1,063 cached embeddings), so nothing was re-embedded. Without the server override (one machine, n8n and API in separate compose projects), use `http://host.docker.internal:8000` as the credential's base URL.

### Node, workflow, or push back: what I'd do differently

**Why this is a node.** Every workflow that talks to this API needs the same things: the auth header, multipart upload from binary data, a re-upload that doesn't fail, citations matched to passages, and a reliable "was this answered?" signal. With the HTTP Request node, each workflow would rebuild that logic, slightly differently each time. A node does it once, gives a dropdown of documents instead of raw ids, and becomes an AI Agent tool for free. That's the test I'd apply at a customer: build a node when **several workflows need the same integration logic**, not just when there's an API.

**What stays in the workflow.** The contract checklist (which five terms, the questions, the sheet columns), Slack channel names, the approval step and the 2-day timeout are all specific to one customer's process. I kept them in the workflows (a Code node, the Slack node), not as node parameters, and deliberately did *not* add an "Extract contract terms" operation. A node with one customer's checklist baked in isn't reusable, and a workflow is something the customer can edit without a release.

**Why Audit Contract is an operation anyway.** It isn't a checklist: it checks the Labour Law, which binds every Serbian employer, so the same rules serve every customer. The rules live in the API, next to the batch data validation that already enforced them, and the node only calls them. Company policy stricter than the law ("we give 25 days") is still workflow logic: an IF on `extracted.annual_leave_days`.

**What moved to the server instead.** The "answered" check started as node logic and moved into the API, so the web UI, the node and the evaluation harness all use one rule. If the logic is about the data, it belongs behind the API, not in the integration.

**Where I'd push back:**
- *"Auto-reply to legal emails."* No. The model drafts and a person approves in Slack. Unanswered and partly answered questions go to a person. The evaluation shows 98% accuracy, which means about 1 in 50 answers would still be wrong.
- *"Make it a trigger node (new document indexed)."* Pushed back in v0.1.0: the API had no events, so a trigger would have been a polling loop dressed up as one. Shipped in v0.2.0 once webhooks were added to the API. The Legal RAG Trigger registers itself on activation, removes itself on deactivation, and rejects unsigned deliveries.
- *"Build our own RAG for this."* Only if it earns it. For English PDFs and simple questions, n8n's built-in vector store and AI Agent nodes are enough and easier for a customer to own. A separate service pays off here because of Serbian Cyrillic/Latin handling, article-aware chunking, scoping by document, and an evaluation set that proves the answers are right.

**What I'd do differently next time:**
- In a real engagement I'd start with an HTTP Request node prototype of the main workflow, confirm it's the right workflow with the users, and only then turn it into a node. Here the node was the goal from the start.
- Test the email and Slack paths against the customer's real systems on day one. I could only test them against a local mail server, with the Slack and SMTP nodes disabled.
- Put n8n behind HTTPS (Nginx Proxy Manager is already on the server), then turn secure cookies back on.

**Feedback I'd pass to n8n's product team**, from building this:
- The documented manual install of a community node in Docker fails unless you add `--legacy-peer-deps`.
- The strict community-node lint also applies to test files, so even `node:test` imports fail it. Tests have to be written as `.mjs` to get around it.

## Running it

```bash
cp .env.example .env          # pick a provider and add its key (see below)
docker compose up --build
```

- Web app: http://localhost:8000 (upload documents, ask questions, inspect cited sources, compare search modes)
- API docs: http://localhost:8000/docs

### AI providers

The app talks to any OpenAI-compatible API, so switching provider is a `.env` change:

| Provider | Cost | Notes |
|---|---|---|
| Google Gemini | Free tier | Key from [AI Studio](https://aistudio.google.com/apikey). Default in `.env.example`. Requests are paced to the free per-minute limits; daily limits differ per model (gemini-3.5-flash: 20 a day, the lite models far more), which is why the default chat model is a lite one. |
| Ollama | Free, local | No key, runs on your machine. Good for offline or private documents. |
| OpenAI | Paid | `text-embedding-3-small` + `gpt-4o-mini` |
| Azure OpenAI | Paid | Uses deployment names |

Set `API_KEY` in `.env` before anything else on the network (such as n8n) calls the API; clients then send it as `X-API-Key`, and the web page asks for it once.

Embeddings from different models aren't comparable, so switching the embedding model needs a fresh database (`docker compose down -v`). The app refuses to start with a clear message if the configured dimension doesn't match the stored one.

```bash
# Upload a document
curl -F "file=@data/zakon_o_radu.pdf" http://localhost:8000/documents

# Ask a question
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Koliko najmanje traje godišnji odmor?"}'

# Inspect retrieval only, per mode
curl "http://localhost:8000/search?q=probni%20rad&mode=hybrid"
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload and index a PDF, DOCX, TXT or MD file (409 if already indexed) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document and its chunks |
| `POST` | `/documents/{id}/audit` | Extract a contract's or annex's key terms (LLM, strict schema) and check them against the Labour Law: `extracted`, `violations` (code, severity, field, actual value, legal limit, article), `has_violations` |
| `GET` | `/search?q=&k=&mode=&documents=` | Retrieval only (`vector`, `keyword`, `hybrid`) |
| `POST` | `/ask` | Answer a question with cited sources, `answered` and `citations`, token usage and timings; optional `documents` limits it to those ids |
| `POST` | `/webhooks` | Subscribe a URL to `document.indexed`, `document.deleted`, `answer.flagged`; returns the HMAC secret (generated if not given), the only time it's shown in full |
| `GET` | `/webhooks` | List subscriptions (secrets masked) |
| `DELETE` | `/webhooks/{id}` | Remove a subscription |
| `POST` | `/webhooks/{id}/test` | Send a signed `webhook.test` event now and return the receiver's status |
| `GET` | `/webhooks/{id}/deliveries` | Recent deliveries: status, attempts, HTTP code, error |
| `GET` | `/info` | Active provider and models |
| `GET` | `/health` | Health check |

### Sample documents

`samples/` holds two fictional job contracts (different salary, probation, leave, remote work) and an annex that amends one of them, for per-document and conflicting-document questions. The annex contains two deliberate defects (leave below the legal minimum, a wrong contract date) that data validation must catch; the audit endpoint catches the first one too. All people, companies and PIB numbers in them are made up; the Labour Law is the official public text. [`examples/demo/`](examples/demo/) shows real answers over these documents and a script that reproduces them.

### Bulk ingest

```bash
docker compose exec api python -m scripts.ingest_dir data
```

## Development

```bash
python -m venv .venv && .venv/Scripts/activate   # source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
docker compose up -d db
pytest
uvicorn app.main:app --reload --env-file .env
```

Before pointing n8n (or users) at a deployment, run the preflight. CI runs it against a live API on every push.

```bash
docker compose exec api python -m scripts.preflight_check   # or: make check (tests + rebuild + preflight)
```

It checks `/health`, that no two documents hold the same text, that every webhook subscription is valid and its last delivery did not fail, and dry-runs the Labour Law audit rules (no LLM calls). It exits 1 on any failure. Duplicates are detected on the normalised text, so a Windows (CRLF) and a Linux (LF) copy of one file count as the same document.

## Project layout

```
app/
  main.py      FastAPI routes, optional API key, error handling
  ingest.py    Text extraction (PDF, DOCX, TXT), page joining, duplicate detection, indexing
  chunking.py  Article-aware chunking
  text.py      Cyrillic → Latin transliteration and search normalisation
  stemmer.py   Light Serbian stemmer for keyword search
  llm.py       OpenAI-compatible client, rate limiting, cached embeddings, chat
  search.py    Semantic, keyword (article lookup + full-text) and hybrid (RRF) retrieval
  rag.py       Prompt construction and answer generation
  compliance.py  Labour Law rules (shared with data validation) and the LLM contract audit
  webhooks.py  Signed outbound webhooks: subscriptions, background delivery with retries, delivery log
  db.py        Schema (pgvector, full-text GIN index, webhook tables) and schema checks
  static/      Web UI (single page, no build step)
scripts/       Bulk ingest, re-chunking, evaluation harness, data validation (+ data_checks.sql), preflight check
eval/          Test set (testset.jsonl), harness runs (runs/), data-validation findings, original eval
examples/demo/ Real answers from the final run (answers.json) and a script that reproduces them
samples/       Two fictional job contracts and an annex to one of them
tests/         Unit tests (chunking, transliteration, stemming, search, rate limiting, page mapping, grading, harness, data checks, API key, compliance rules) and API tests on a throwaway database (webhooks, audit)
docs/          5-day deployment playbook
n8n-nodes-legal-rag/  n8n community nodes (TypeScript), unit and end-to-end tests, example workflows
deploy/n8n/    Self-hosted n8n (Docker Compose, Postgres 17)
docker-compose.server.yml  Server override: private database, restart policy, shared proxy network
Makefile       make test / up / preflight / check
.github/       CI (Python tests, n8n node lint/build/test) and npm publishing for the node
```

## Roadmap

- Cross-encoder re-ranking of retrieved candidates
- Questions spanning several articles; repeated runs to measure judge and model variance
- Streaming responses
- Cross-document checks in the audit (an annex against the contract it amends), which only the batch validation does today
- Audit rules for other laws and for collective agreements, with their own test cases
