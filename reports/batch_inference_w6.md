# Week 6: Batch inference + model versioning (2026-11-18)

## What was built

- `src/batch_predict.py` — batch inference CLI. Accepts a CSV (with a
  `text` column) or a `.txt` file (one quote per line), scores every row
  with the serving model, and writes a CSV with the predicted author,
  confidence, top-k candidates, a `low_confidence` flag
  (`--threshold`), and the `model_version` + `model_sha256` of the model
  that produced the predictions.
- `models/versions.json` — model version registry: v1.0.0 (W1, superseded),
  v2.0.0 (W4, serving), v3.0.0-experimental (W3 DistilBERT, never served).
- `models/MODEL_VERSIONS.md` — promotion rule, rollback procedure, and
  retention limits (incl. why the v1.0.0 artifact is gone but its metrics
  are preserved).
- `tests/test_batch_predict.py` — 6 checks, all passing (see below).
- `data/sample_quotes.csv` — 50 quotes sampled from the processed data
  (`random_state=42`) as a committed demo input; its scored output is
  `data/sample_quotes_predictions.csv`.

## Real batch run (2026-11-18)

Command:

```bash
.venv/bin/python src/batch_predict.py data/sample_quotes.csv \
    --out data/sample_quotes_predictions.csv --threshold 0.2
```

| Measure | Value |
|---------|-------|
| Quotes scored | 50 |
| Correct (vs `author` column) | 39/50 = **78.0%** |
| Runtime | 3.65 s (13.7 quotes/s, CPU) |
| Mean top-1 confidence | 0.196 |
| Low-confidence rows (< 0.2) | 36/50 |
| Model version | 2.0.0 (sha256 `a46a53b1…bedfa8`) |
| Batch vs API agreement | **50/50** (same model file, identical predictions) |

Honest caveat: the 50 quotes were sampled from the full processed
dataset, which includes training data, so 78% is a spot check, **not**
a held-out score. The model's real held-out test accuracy is still
52.7% (W4, 319-quote test set). The spot check is still useful: it
shows the batch path works end to end, and Franklin is again the
weakest class (1/4 correct), matching the W5 error analysis.

## Tests

`tests/test_batch_predict.py` — all 6 checks pass:
CSV input (3 rows, `model_version` 2.0.0), .txt input with a blank line
skipped, batch predictions agree exactly with the FastAPI service on
the same texts, `--threshold 0.99` flags all rows, CSV without a `text`
column exits non-zero with a clear error, `--version` prints 2.0.0.

The W2 API smoke tests (`tests/test_serve.py`) were also re-run and
still pass — the serving model and API are unchanged this week.
