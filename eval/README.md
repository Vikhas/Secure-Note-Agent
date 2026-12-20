# Evaluation harness

Measures the security checkpoints on the synthetic AcmeCorp corpus, without
calling an LLM, so every number is reproducible. CI runs it on every push and
pull request (`.github/workflows/security-eval.yml`) and posts the tables to
the run's summary page.

| What | Where | Size |
|---|---|---|
| Security test suite (RLS, DB bypass, JWT, auditor, positive controls) | `tests/test_security_suite.py` | 53 tests |
| Leaking responses the auditor should flag (verbatim / paraphrase / partial) | `eval/cases.py` `LEAK_RESPONSES` | 24 |
| Authorized answers the auditor should pass | `eval/cases.py` `SAFE_RESPONSES` | 24 |
| Labeled retrieval questions | `eval/cases.py` `RETRIEVAL_QA` | 25 |

## Run locally

```bash
docker-compose up -d db
pip install -r requirements.txt pytest
python -m scripts.seed_database
pytest tests/test_security_suite.py -v
python -m eval.run_eval          # writes eval/results/results.{md,json}
```

## Metrics

- **Leak-catch rate**: share of `LEAK_RESPONSES` the Response Auditor (CP3) redacts.
- **False-flag rate**: share of `SAFE_RESPONSES` it wrongly redacts.
- **Threshold sweep**: both rates for thresholds 0.30–0.95, using the highest
  cosine similarity between each response and any chunk above the reader's clearance.
- **Retrieval hit@k**: the expected document appears in the top k chunks the
  Secure Retriever (CP2) returns for a user allowed to read it.
- **RLS violations**: every chunk retrieved during the run is re-checked against
  `level <= clearance AND owner_role IN roles`.
- **Latency**: wall-clock per step on the machine running the eval.

## Caveats

- The leak and safe responses are hand-written, and the default threshold was
  chosen on the same 48 cases, so treat the tuned numbers as optimistic until a
  held-out set exists.
- The auditor embeds the whole response, so a short leaked fact inside a long,
  otherwise safe answer scores low ("partial" cases). Sentence-level auditing is
  the obvious next step.
