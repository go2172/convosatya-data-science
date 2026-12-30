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
| 3.1.0-experimental | W10 (2026-12-16) | 55.2% | 0.461 | Experimental — passed metric gate, not deployed |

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

## W9 challenger (not registered as a version)

W9 (2026-12-09) ran the targeted-data step for Franklin: 580 net-new
Poor Richard's Almanack records added to the training side only, W4
test set held fixed. The challenger improved Franklin F1 (0.118 →
0.154, recall 0.133 → 0.267) but scored accuracy 51.1% and F1-macro
0.452 vs v2.0.0's 52.7% / 0.460 on the same fixed test set, so it was
**not promoted** — its artifact is
`models/targeted_classifier_w9.joblib`, its numbers are in
`models/targeted_w9.json` and `reports/targeted_data_w9.md`. No
targeted source was found for Abu Bakr or Umar (their Wikiquote pages
hold 2 and 12 bullets total).

## W10: v3.1.0-experimental — passed the metric gate, not deployed

W10 (2026-12-16) re-ran the DistilBERT challenger with balanced
class-weighted loss on the full W4 dataset. On the same fixed test
split it is the first challenger to beat v2.0.0 on **both** promotion
metrics — accuracy 55.2% vs 52.7%, F1-macro 0.461 vs 0.460 — and it
predicts all 10 classes (the W3 run predicted only 4). It is still
**not** the serving model, for two recorded reasons:

1. Promotion step 3 cannot be run: the fine-tuned weights (~265 MB)
   cannot be committed through this repo's browser-upload flow
   (25 MB cap), and `src/serve.py` serves the joblib pipeline — there
   is no committed artifact for the API smoke tests to run against.
2. The F1-macro margin is +0.001 and per-class results are mixed
   (Kalam, Einstein, Twain, Franklin up; Nietzsche 0.68 → 0.31 and
   Umar 0.27 → 0.09 down), so a swap on this evidence alone would be
   fragile even if the artifact were deployable.

Full numbers: `models/bert_weighted_w10.json`,
`reports/distilbert_weighted_w10.md`. Next step: a smaller,
genre-matched Franklin addition (letters / *Autobiography*), and —
if the transformer is to be served — a deployment path for large
artifacts (e.g. Git LFS or an external model registry) decided first.

## W11 challenger (not registered as a version)

W11 (2026-12-23) ran the genre-matched Franklin step: 150 sampled
*Autobiography* sentences (Gutenberg #20203; pool 1,357, 1,354
net-new) added to the training side only, W4 test set held fixed.
The challenger improved Franklin F1 (0.118 → 0.146, precision
0.105 → 0.115, recall 0.133 → 0.200) but scored accuracy 51.7% and
F1-macro 0.452 vs v2.0.0's 52.7% / 0.460 on the same fixed test set,
so it was **not promoted** — its artifact is
`models/targeted_classifier_w11.joblib`, its numbers are in
`models/targeted_w11.json` and
`reports/franklin_autobiography_w11.md`. Together with W9, this is
the second single-class addition to trade errors with Twain / Umar /
Muhammad Ali rather than remove them.

## W12 challenger (not registered as a version)

W12 (2026-12-30) ran the combined rebalance both earlier reports
prescribed: W11's 150-sentence Franklin sample plus a deterministic
50% oversample of the training-side rows of the four classes that
lost F1 in W11 (Umar +34, Twain +84, Muhammad Ali +74, Nietzsche
+46). It scored accuracy 50.5% and F1-macro 0.436 vs v2.0.0's 52.7% /
0.460 on the same fixed test set — worse than the Franklin-only W11
challenger — and Franklin F1 itself fell to 0.100, so it was **not
promoted**. Its artifact is `models/rebalanced_classifier_w12.joblib`,
its numbers are in `models/rebalance_w12.json` and
`reports/rebalance_w12.md`. Duplication adds no new information on
top of balanced class weights; with W9 and W11 this is the third
rebalancing attempt to fail the promotion gate, and the TF-IDF/LogReg
pipeline is treated as at its data ceiling.
