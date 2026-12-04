# Evaluation report

21 cases · mode `vector` · k=5 · answer model `gemini-3.5-flash-lite` · judge `gemini-3.1-flash-lite`

## Retrieval (cases with an expected passage)

| Mode | Hit@k | Recall@k | MRR |
|---|---|---|---|
| vector | 1.00 | 1.00 | 1.00 |
| keyword | 0.88 | 0.88 | 0.88 |
| hybrid | 0.88 | 0.88 | 0.88 |

## Answers

| Check | Result |
|---|---|
| **Overall pass** (judge correct + right citation) | **21/21 (100%)** |
| Answer accuracy (judge), answerable | 8/8 (100%) |
| Abstention (judge), unanswerable | 13/13 (100%) |
| Cites the expected passage | 8/8 (100%) |
| Rule-based checks pass | 21/21 (100%) |
| Rules agree with judge | 21/21 (100%) |
| Grounded (judge) | 21/21 (100%) |
| Answers with a number found in no passage | 0 |
| Avg latency per answer | 11.8 s |

## By category

| Category | Cases | Retrieval hit | Pass |
|---|---|---|---|
| article | 6 | 6/6 (100%) | 6/6 (100%) |
| out_of_scope | 10 | - | 10/10 (100%) |
| false_premise | 5 | 2/2 (100%) | 5/5 (100%) |

## Failures by root cause

| Category | Count |
|---|---|
| missed_retrieval | 0 |
| hallucination | 0 |
| wrong_citation | 0 |
| false_abstention | 0 |
| incomplete_answer | 0 |

## Failed cases

