# Hard evaluation set

`hard_dev.jsonl` (20 cases, for tuning) and `hard_heldout.jsonl` (11 cases, for final numbers only) ask about
the invented documents in `corpus/`: two versions of one law and two near-identical contracts.
`tests/test_hard_evalset.py` checks the set itself without a database.

## Running it

Use a separate database, so the corpus does not mix with other documents. PowerShell, with the usual model
settings (see `.env.example`) in the environment:

```powershell
docker compose exec db createdb -U rag rag_hard
$env:DATABASE_URL = "postgresql://rag:rag@127.0.0.1:5432/rag_hard"
python -m scripts.ingest_dir eval/corpus
python -m scripts.harness eval/hard_dev.jsonl --check            # test set vs index, no model calls
python -m scripts.harness eval/hard_dev.jsonl --retrieval-only   # while tuning
python -m scripts.harness eval/hard_dev.jsonl --judge-model <model> --out eval/runs/hard-dev
```

## Baseline

Retrieval on the dev set, k=5, default chunking, 17 cases with an expected passage (2026-12-24):

| Mode | Hit@k | Recall@k | MRR |
|---|---|---|---|
| keyword | 0.65 | 0.68 | 0.40 |
| vector, hybrid | not measured | | |

Missed: hd-01, hd-03, hd-05, hd-06, hd-07, hd-13. Keyword mode on `testset.jsonl` has Hit@5 0.79 and MRR 0.62.

Vector (the default mode), hybrid and the answers need an embedding and a chat model and have not been run,
so whether the set is hard for the default mode is still open. The held-out set has not been scored.

## Limits

- The corpus has 52 chunks, so k=5 returns about a tenth of it. Look at MRR and the ranks, not only Hit@k.
- One case is 5 points on dev and 9 on held-out: a change of one or two cases is not evidence.
- Articles 1-3 read the same in both laws, so the cases about them (hd-10, hd-11, hh-04, hh-05) search only the 2024 law.
