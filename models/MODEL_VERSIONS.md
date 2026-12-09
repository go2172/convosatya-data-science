# Model versioning notes

How models in this repo are versioned, promoted, and rolled back — so any
prediction (API or batch) can be traced to exactly one trained artifact.

## Registry

`models/versions.json` is the source of truth. One entry per trained
version, with the SHA-256 of the model file, training data, hyperparameters,
evaluation numbers, and status.

| Version | Week | Test accuracy | F1-macro | Status |
|---------|------|--------------|----------|--------|
| 1.0.0 | W1 (2026-10-14) | 43.3% | 0.338 | Superseded by 2.0.0 |
| 2.0.0 | W4 (2026-11-04) | 52.7% | 0.427 | **Serving** |
| 3.0.0-experimental | W3 (2026-10-28) | 49.4% | 0.239 | Experimental — never served |

The serving model is `models/quote_author_classifier.joblib`
(SHA-256 `a46a53b1…bedfa8`, v2.0.0). Both `src/serve.py` and the W6 batch
CLI (`src/batch_predict.py`) load this file, and every batch output CSV
carries the `model_version` and `model_sha256` columns.

## Promotion rule

A new version becomes "serving" only when all three hold:

1. It is evaluated on the fixed held-out test split (80/20,
   `random_state=42`, stratified) — same recipe as every version before it.
2. The comparison is written up in the README (no silent swaps).
3. The W2 API smoke tests (`tests/test_serve.py`) pass against the new
   artifact.

This is why v3.0.0-experimental (DistilBERT) never shipped despite higher
accuracy: it scored F1-macro 0.239, collapsing onto 4 of 10 classes, while
v1.0.0 scored 0.341. Accuracy alone does not promote a model here.

## Rollback

1. Re-point `src/serve.py`'s `MODEL_PATH` (and the batch CLI's `--model`
   flag) at the previous artifact, or restore the previous `.joblib`
   from git history (`git log -- models/quote_author_classifier.joblib`).
2. Re-run `tests/test_serve.py` and the batch CLI smoke check.
3. Update `serving_version` in `models/versions.json` and note the change
   in the README.

## Retention limits

- The `.joblib` serving artifact is ~3.9 MB, so it fits GitHub's 25 MB
  web-upload cap and is committed. v1.0.0's artifact was overwritten in
  place by the W4 retraining, so its file is gone — but its metrics are
  preserved in `models/metrics_w1.json` and in the registry, and
  `src/train.py` plus the data reproduce it.
- Fine-tuned transformer weights (~265 MB) are never committed; the
  training script (`src/finetune_bert.py`) reproduces them exactly and
  all metrics are committed instead.

## Next version (planned)

W9 (2026-12-09) ran the targeted-data step for Franklin: 580 net-new
Poor Richard's Almanack records added to the training side only, W4
test set held fixed. The challenger improved Franklin F1 (0.118 →
0.154, recall 0.133 → 0.267) but scored accuracy 51.1% and F1-macro
0.452 vs v2.0.0's 52.7% / 0.460 on the same fixed test set, so it was
**not promoted** and is not in the registry above — its artifact is
`models/targeted_classifier_w9.joblib`, its numbers are in
`models/targeted_w9.json` and `reports/targeted_data_w9.md`. No
targeted source was found for Abu Bakr or Umar (their Wikiquote pages
hold 2 and 12 bullets total). Still planned: a smaller, genre-matched
Franklin addition (letters / *Autobiography*), then the DistilBERT
challenger re-run with class weighting. Promotion still requires
beating v2.0.0 on the same test split *and* on F1-macro, not just
accuracy.
