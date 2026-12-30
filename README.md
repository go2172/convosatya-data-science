# ConvoSatya Data Science — Text Classification Pipeline

An end-to-end NLP pipeline built for ConvoSatya LLC: **data scraping →
data processing → model training & tuning → integration-ready artifacts**.

The pipeline collects quote data from public sources, cleans and labels it,
and trains a tuned text classifier (authorship attribution: predicting which
of 10 authors wrote a given quote). The trained model is packaged so it can
be dropped into ConvoSatya's conversational AI services for text
classification tasks such as intent/topic routing.

## Pipeline stages

| Stage | Script | What it does |
|-------|--------|--------------|
| 1a. Scrape (web) | `src/scrape.py` | Scrapes quotes, authors, and tags from quotes.toscrape.com (a practice scraping site) → `data/raw/quotes_raw.json` |
| 1b. Scrape (API) | `src/scrape_api.py` | Pulls 1,454 quotes from the free DummyJSON API → `data/raw/quotes_api_raw.json` |
| 1c. Scrape (Wikiquote) | `src/scrape_wikiquote.py` | W4: pulls 725 quotes from Wikiquote author pages (public API, no key) → `data/raw/quotes_wikiquote_raw.json` |
| 2. Process | `src/process.py` | Cleans text, normalizes labels, de-duplicates, keeps the 10 most frequent authors → `data/processed/quotes_processed.csv` (1,595 records after W4) |
| 3. Train & tune | `src/train.py` | TF-IDF + Logistic Regression with GridSearchCV tuning; evaluates on a held-out 20% split; saves model + metrics to `models/` |
| 4. Serve | `src/serve.py` | FastAPI inference API (W2): `/health`, `/predict` (batch, top-k candidates + confidence), empty-text validation; tested with `tests/test_serve.py` against the real trained model |
| 5. Transformer experiment | `src/finetune_bert.py` | Fine-tunes DistilBERT on the same task/split as the baseline (W3); comparison in `models/bert_metrics.json` — see "Week 3" below |
| 6. Learning curves | `src/learning_curve.py` | W4: fixed test split, W4 tuned hyperparameters held constant, train fraction 0.1 → 1.0 → `models/learning_curve.json` / `.csv` |
| 7. Error analysis | `src/error_analysis.py` | W5: per-class precision/recall/F1, confusion matrix + top confused pairs, confidence behaviour and threshold trade-off, real misclassified examples → `models/error_analysis.json`, `reports/error_analysis_w5.md` (evaluation only, no retraining) |
| 8. Batch inference | `src/batch_predict.py` | W6: scores a CSV or .txt file of quotes offline, writes predictions + top-k + low-confidence flags, stamps every row with the model version/SHA-256 from `models/versions.json` |
| 9. Model versioning | `models/versions.json` + `models/MODEL_VERSIONS.md` | W6: registry of every trained version (v1.0.0 superseded, v2.0.0 serving, v3.0.0-experimental never served), promotion rule, rollback procedure |
| 10. Drift monitoring | `src/drift.py` | W7: compares a new batch against the training distribution — word-count PSI, vocabulary OOV rate, confidence PSI, predicted-label PSI → JSON report in `models/`; validated on in-distribution (stable) and out-of-distribution (significant) batches |
| 11. Calibration | `src/calibrate.py` | W8: Platt/sigmoid calibration (CalibratedClassifierCV, cv=5, train split only) vs the serving model on the fixed test split — ECE, log-loss, Brier, threshold trade-off → `models/calibration_w8.json`, `reports/calibration_w8.md`; calibrated artifact kept as a challenger (see "Week 8") |
| 12. Targeted data | `src/scrape_poor_richard.py` + `src/targeted_retrain.py` | W9: Poor Richard's Almanack (Franklin, 587 records / 580 net-new) added to the training side only, W4 test set held fixed, W4 hyperparameters held constant → paired comparison in `models/targeted_w9.json`, `reports/targeted_data_w9.md`; challenger not promoted (see "Week 9") |
| 13. Weighted transformer | `src/finetune_bert_weighted.py` | W10: DistilBERT re-run with balanced class-weighted loss on the full W4 dataset, judged against serving v2.0.0 on the same fixed test split (re-scored in-script) → `models/bert_weighted_w10.json`, `reports/distilbert_weighted_w10.md`; first challenger to pass the metric gate, registered v3.1.0-experimental, not deployed (see "Week 10") |
| 14. Genre-matched targeted data | `src/scrape_franklin_autobiography.py` + `src/targeted_retrain_w11.py` | W11: Franklin *Autobiography* sentences (Gutenberg #20203, 1,357-sentence pool), capped 150-sample added to the training side only, W4 test set held fixed, W4 hyperparameters held constant → `models/targeted_w11.json`, `reports/franklin_autobiography_w11.md`; challenger not promoted (see "Week 11") |
| 15. Combined rebalance | `src/rebalance_retrain_w12.py` | W12: W11's Franklin sample plus a 50% oversample of the four classes that lost F1 in W11 (Umar, Twain, Muhammad Ali, Nietzsche), training side only, W4 test set held fixed → `models/rebalance_w12.json`, `reports/rebalance_w12.md`; challenger not promoted (see "Week 12") |

## Results

- **Test accuracy: 52.7%** (10-class problem; random baseline = 10%) — after W4 retraining
- **CV F1-macro: 0.427**
- Best hyperparameters (W4): char n-grams (3,5), 50,000 max features, C=0.5
- Train/test: 1,276 / 319 samples, stratified

W1 baseline (for comparison, preserved in `models/metrics_w1.json`):
43.3% test accuracy, CV F1-macro 0.338, on 716 / 180 samples. Note the
test sets are not identical — W4's held-out set is larger because the
dataset grew — so treat the +9.3 pt accuracy gain as a real improvement
on a harder, larger test set, not a paired A/B comparison. Part of the
gain may also come from Wikiquote's longer, book-passage style quotes
being more distinctive than the short DummyJSON quotes.

Authorship attribution on short quotes is a hard task — many authors write on
overlapping themes — so the model beating random by 5.3x is a solid result.
Targeted data for the still-weak classes was tried in W9 (Franklin via
Poor Richard's Almanack — recall up, precision flat, challenger not
promoted; no honest source found for Abu Bakr/Umar), and the
class-weighted DistilBERT re-run in W10 passed the metric gate
(55.2% / F1-macro 0.461 vs 52.7% / 0.460) but was not deployed — its
weights cannot be committed through this repo's upload flow. The
smaller genre-matched Franklin addition was tried in W11
(*Autobiography* sentences, capped at 150): Franklin F1 rose again
(0.118 → 0.146) but overall accuracy and F1-macro fell, so the
challenger was not promoted — two single-class additions in a row
now show the same error-trading pattern. The combined rebalance was
tried in W12 (Franklin sample + a 50% oversample of the four classes
that lost F1 in W11): it scored worse still (50.5% / F1-macro 0.436),
because duplicating rows adds no new information on top of balanced
class weights. Three rebalancing attempts in a row have now failed
the promotion gate, so this pipeline is treated as at its data
ceiling; the remaining direction is the large-artifact deployment
decision before any transformer promotion (the W10 challenger is
the only one ever to pass the metric gate).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/scrape.py                 # web scrape -> data/raw/quotes_raw.json
python src/scrape_api.py             # API ingest -> data/raw/quotes_api_raw.json
python src/process.py --inp data/raw/quotes_api_raw.json --top-labels 10
python src/train.py                  # tune + evaluate -> models/

# W4 data expansion + retraining + learning curves
python src/scrape_wikiquote.py   # Wikiquote -> data/raw/quotes_wikiquote_raw.json
python src/process.py --inp data/raw/quotes_raw.json data/raw/quotes_api_raw.json data/raw/quotes_wikiquote_raw.json --top-labels 10
python src/train.py              # retuned on 1,595 records -> models/
python src/learning_curve.py     # -> models/learning_curve.json/.csv

# Run the inference API (W2)
uvicorn src.serve:app --host 0.0.0.0 --port 8000

# Run the API smoke tests (real model, real HTTP test client)
python tests/test_serve.py

# W3 transformer experiment (CPU torch first: see requirements.txt)
python src/finetune_bert.py   # DistilBERT vs baseline -> models/bert_metrics.json

# W5 error analysis (evaluation only — reproduces the W4 test split exactly)
python src/error_analysis.py  # -> models/error_analysis.json, reports/error_analysis_w5.md

# W6 batch inference (offline scoring, no API needed)
.venv/bin/python src/batch_predict.py data/sample_quotes.csv --threshold 0.2
# -> data/sample_quotes_predictions.csv (predictions + top-k + model version)

# W6 batch CLI tests (real CLI, real model, agreement check vs the API)
.venv/bin/python tests/test_batch_predict.py

# W7 drift check (new batch vs the training distribution)
.venv/bin/python src/drift.py data/sample_quotes.csv --out models/drift_report_indistribution.json
.venv/bin/python src/drift.py data/shifted_quotes.csv --out models/drift_report_shifted.json
.venv/bin/python tests/test_drift.py

# W8 calibration experiment (challenger vs serving, fixed test split)
.venv/bin/python src/calibrate.py   # -> models/calibration_w8.json, models/calibrated_classifier.joblib
.venv/bin/python tests/test_calibrate.py

# W9 targeted Franklin data (training side only, fixed W4 test set)
.venv/bin/python src/scrape_poor_richard.py  # -> data/raw/quotes_poor_richard_raw.json
.venv/bin/python src/targeted_retrain.py     # -> models/targeted_w9.json, models/targeted_classifier_w9.joblib
.venv/bin/python tests/test_targeted.py

# W10 class-weighted DistilBERT challenger (CPU, ~33 min)
.venv/bin/python src/finetune_bert_weighted.py  # -> models/bert_weighted_w10.json
.venv/bin/python tests/test_bert_weighted.py

# W11 genre-matched Franklin data (training side only, fixed W4 test set)
.venv/bin/python src/scrape_franklin_autobiography.py  # -> data/raw/quotes_franklin_autobiography_raw.json
.venv/bin/python src/targeted_retrain_w11.py     # -> models/targeted_w11.json, models/targeted_classifier_w11.joblib
.venv/bin/python tests/test_franklin_w11.py

# W12 combined rebalance (Franklin sample + oversample of W11's loser classes)
.venv/bin/python src/rebalance_retrain_w12.py    # -> models/rebalance_w12.json, models/rebalanced_classifier_w12.joblib
.venv/bin/python tests/test_rebalance_w12.py
```

## Serving (W2)

The trained model is exposed as a FastAPI service — `GET /health` for
liveness (model loaded, 10 labels) and `POST /predict` for batch inference
with top-k candidates and confidence scores for threshold routing.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"texts":["It is never too late to be what you might have been."],"top_k":3}'
```

Verified output (2026-10-21):

```json
[{
  "text": "It is never too late to be what you might have been.",
  "predicted_author": "Mark Twain",
  "confidence": 0.1645,
  "top_candidates": [
    {"author": "Mark Twain", "confidence": 0.1645},
    {"author": "Muhammad Ali", "confidence": 0.137},
    {"author": "Rumi", "confidence": 0.1335}
  ]
}]
```

Confidence values are low in absolute terms (the classifier is 52.7%
accurate on a hard 10-class task after W4 retraining), so the top-k candidate list matters:
downstream callers should route on relative ranking plus a confidence
threshold rather than the raw probability alone. Empty strings are
rejected with 422.

## Week 3: DistilBERT fine-tuning vs the TF-IDF baseline (2026-10-28)

Following up on the baseline-evaluation question: the transformer was run
against the baseline on the **same** held-out test split (180 quotes,
random_state=42, stratified), so the numbers below are directly comparable.

Setup: `distilbert-base-uncased`, 3 epochs, lr 2e-5, batch 8, max length 64
tokens (only 5/896 quotes longer — truncated), CPU training, ~12 min.
Reproduce with `python src/finetune_bert.py` (full per-class report and
confusion matrix in `models/bert_metrics.json`).

| Model | Test accuracy | Test F1-macro | Verdict |
|-------|--------------|---------------|---------|
| TF-IDF + LogReg baseline (W1) | 43.3% | 0.341 | Still the serving model |
| DistilBERT fine-tuned (W3) | **49.4%** | 0.239 | Higher accuracy, worse balance |

The headline is mixed, and the detail explains why. DistilBERT wins on
accuracy (+6.1 pts) but **loses on F1-macro (−0.102)**: it collapses onto
the four largest classes and never predicts the other six at all
(0 predictions for Abu Bakr, Einstein, Franklin, Nietzsche, Twain, Umar).
66 of its 180 test predictions are a single class — Ali ibn Abi Talib —
absorbing the thematically overlapping religious/philosophical quotes
(Umar → Ali: 14, Abu Bakr → Ali: 10, Nietzsche → Ali: 6, Einstein → Ali: 4).
Its best classes are the well-represented ones (Rumi F1 0.74, Kalam 0.62,
Muhammad Ali 0.60).

Why: only 716 training quotes, no class weighting in the default Trainer
loss (the baseline used `class_weight="balanced"`), and 3 epochs. The
transformer is not "better" here — it is better at the majority classes
and silent on the rest.

**Decision: the TF-IDF baseline stays in production** (`src/serve.py`
unchanged). The transformer becomes the challenger again after W4 (more
data per minority author) and a class-weighted loss. Fine-tuned weights
(~265 MB) are not committed — GitHub web upload caps files at 25 MB —
but the script reproduces them exactly, and all metrics are committed.

## Week 4: Data expansion, retraining, learning curves (2026-11-04)

New public source: **Wikiquote** (`src/scrape_wikiquote.py`, public
MediaWiki API, no key). Only top-level bullets from each author's
"Quotes" section were taken; Disputed, Misattributed, Attributed and
"Quotes about" sections were excluded, and quotes were capped at 400
characters to stay quote-like. Three earlier candidates did **not**
expand the existing classes and were dropped, not silently swapped in:
Quotable (`api.quotable.io`) was unreachable from this environment,
Type.fit now returns only 5 quotes, and ZenQuotes returns the same
fixed 50 quotes on every call, none by the existing 10 authors.

Raw Wikiquote yield: 725 quotes. Two pages barely yielded anything, for
documented reasons: Abu Bakr's "Quotes" section has only 2 bullets (one
over the 400-char cap, one rescued after external-link cleanup = 1
kept), and Umar's quotes live mostly in image captions rather than
bullets (1 kept). Ali's page is a redirect to "Ali", resolved with the
API's `redirects` flag (88 kept). After de-duplication against the
existing data, Wikiquote contributed **699 net new records**.

| Author | Before (W1) | After (W4) | Net new |
|--------|------------|-----------|---------|
| Albert Einstein | 44 | 288 | +244 |
| Rumi | 200 | 246 | +46 |
| Mark Twain | 51 | 209 | +158 |
| Ali ibn Abi Talib (R.A) | 130 | 206 | +76 |
| Muhammad Ali | 158 | 184 | +26 |
| Abdul Kalam | 100 | 135 | +35 |
| Friedrich Nietzsche | 40 | 113 | +73 |
| Umar ibn Al-Khattāb (R.A) | 83 | 84 | +1 |
| Benjamin Franklin | 35 | 74 | +39 |
| Abu Bakr (R.A) | 55 | 56 | +1 |
| **Total** | **896** | **1,595** | **+699** |

Retraining (`src/train.py`, same grid as W1) on the expanded data, same
80/20 stratified split recipe (now 1,276 train / 319 test):

| Model | Test accuracy | CV F1-macro | Best params |
|-------|--------------|-------------|-------------|
| W1 baseline (896 records) | 43.3% | 0.338 | char (2,5), 20k features, C=1.0 |
| **W4 retrained (1,595 records)** | **52.7%** | **0.427** | **char (3,5), 50k features, C=0.5** |

Per-class F1 on the W4 test set (319 quotes): Nietzsche 0.68, Muhammad
Ali 0.68, Rumi 0.69, Einstein 0.65 — but Franklin 0.12, Abu Bakr 0.26,
Umar 0.27, Twain 0.36. More data helped the classes it reached; the
three still-weak classes are exactly the ones Wikiquote barely added
to (Franklin +39 helped least, Abu Bakr/Umar +1 each). That is W5's
target, not a reason to claim the expansion fixed everything.

Learning curves (`src/learning_curve.py`, fixed 319-quote test set,
W4 tuned hyperparameters held constant, `models/learning_curve.json`):

| Train fraction | n_train | Train acc | Test acc | Test F1-macro |
|----------------|---------|-----------|----------|---------------|
| 0.10 | 127 | 1.000 | 0.329 | 0.265 |
| 0.25 | 319 | 0.994 | 0.414 | 0.360 |
| 0.50 | 638 | 0.972 | 0.480 | 0.415 |
| 0.75 | 957 | 0.936 | 0.489 | 0.423 |
| 1.00 | 1,276 | 0.906 | 0.527 | 0.460 |

Reading: test accuracy rises monotonically and is **still rising at
full data** (+3.8 pts from 75% → 100%), while train accuracy falls
from 1.000 to 0.906 — the model is no longer just memorizing, and more
data should still help. The 1.00 point reproduces the retrained
model's test score exactly, as designed.

**Decision: the W4 retrained model is now the serving model**
(`src/serve.py` loads `models/quote_author_classifier.joblib`; W2 smoke
tests re-run and pass against it, 2026-11-04). The W1 metrics are
preserved in `models/metrics_w1.json` for comparison.

## Week 5: Error analysis + evaluation report (2026-11-11)

`src/error_analysis.py` evaluates the W4 serving model on the exact
same 319-quote held-out test set (80/20, random_state=42, stratified) —
no retraining, evaluation only. Full numbers in
`models/error_analysis.json`; readable report in
`reports/error_analysis_w5.md`.

Per-class F1 on the test set:

| Author | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Rumi | 0.643 | 0.735 | 0.686 | 49 |
| Friedrich Nietzsche | 0.607 | 0.773 | 0.680 | 22 |
| Muhammad Ali | 0.628 | 0.730 | 0.675 | 37 |
| Albert Einstein | 0.673 | 0.638 | 0.655 | 58 |
| Ali ibn Abi Talib (R.A) | 0.548 | 0.415 | 0.472 | 41 |
| Abdul Kalam | 0.400 | 0.444 | 0.421 | 27 |
| Mark Twain | 0.500 | 0.286 | 0.364 | 42 |
| Umar ibn Al-Khattāb (R.A) | 0.308 | 0.235 | 0.267 | 17 |
| Abu Bakr (R.A) | 0.200 | 0.364 | 0.258 | 11 |
| Benjamin Franklin | 0.105 | 0.133 | 0.118 | 15 |

Weakest classes are Franklin (F1 0.12), Abu Bakr (0.26) and Umar
(0.27) — the same three Wikiquote barely added to in W4 (Franklin +39,
Abu Bakr +1, Umar +1). Twain is the surprise laggard (F1 0.36) despite
209 records: his quotes span humour, satire and aphorism, so the class
is internally diffuse.

Confusions cluster in two thematic groups: science-flavoured quotes
collapse into Einstein (Kalam → Einstein 7/27, Twain → Einstein 7/42;
Einstein → Nietzsche 6), and the religious cluster confuses among
itself (Umar → Ali 6/17, Ali → Abu Bakr 6, Ali → Umar/Franklin/Rumi 4
each) — the same collapse the W3 DistilBERT run showed, only less
extreme. Franklin's errors scatter across several authors: the model
has no stable picture of him.

Confidence carries signal but a threshold gate is not worth it: mean
top-1 confidence is 0.176 on correct predictions vs 0.146 on errors.
At a 0.2 threshold the model keeps only 14% of quotes (89% accurate on
those); at 0.3 it keeps 2% (100%). No threshold gives high accuracy
with useful coverage, so the API keeps returning top-k candidates for
relative-ranking routing, as in W2.

**Decision: no model or API change this week.** The binding constraint
is data for Franklin, Abu Bakr and Umar — W6 targets +50–100 quotes
each for those three classes, then re-runs the DistilBERT challenger
with class weighting.

## Week 6: Batch inference CLI + model versioning (2026-11-18)

`src/batch_predict.py` scores a whole file of quotes offline — CSV with a
`text` column, or a `.txt` file with one quote per line — and writes a CSV
with the predicted author, confidence, top-k candidates, a
`low_confidence` flag (`--threshold`), and the `model_version` /
`model_sha256` of the model that produced each row, resolved from
`models/versions.json` by matching the model file's hash. A `--version`
flag prints the resolved version without scoring anything.

Real run on the committed 50-quote sample (`data/sample_quotes.csv`,
`random_state=42`): 39/50 correct (78.0%), 3.65 s (13.7 quotes/s), mean
confidence 0.196, 36/50 rows below the 0.2 threshold — and batch
predictions agree with the FastAPI service on **50/50** quotes, as they
should (same model file). Honest caveat: the sample is drawn from the
full processed dataset, so 78% is a spot check, not a held-out score —
held-out test accuracy is still 52.7% (W4). Franklin is again the
weakest class (1/4), matching the W5 error analysis. Full numbers in
`reports/batch_inference_w6.md`.

Model versioning (`models/versions.json`, `models/MODEL_VERSIONS.md`):
v1.0.0 (W1, 43.3%, superseded), **v2.0.0 (W4, 52.7%, serving)**,
v3.0.0-experimental (W3 DistilBERT, 49.4% but F1-macro 0.239 — never
served). A version becomes serving only after evaluation on the fixed
held-out split, a README write-up, and passing API smoke tests; the
registry records each version's SHA-256 so any prediction is traceable
to exactly one artifact. Rollback is re-pointing `serve.py` at the
previous artifact (or restoring it from git history) and re-running the
smoke tests.

**Decision: no model or API change this week.** The W5 plan still
stands as the next model step: targeted data for Franklin, Abu Bakr and
Umar (+50–100 quotes each), then retrain and re-run the DistilBERT
challenger with class weighting — promotion still requires beating
v2.0.0 on the same test split *and* on F1-macro.

## Week 7: Drift / monitoring check (2026-11-25)

`src/drift.py` compares a new batch of quotes against the training
distribution (1,595 processed quotes) and the serving model, reporting
four signals — word-count PSI (reference-decile bins), vocabulary OOV
rate, top-1 confidence PSI, and predicted-label PSI — with the overall
verdict set by the worst signal (PSI bands: <0.10 stable, 0.10–0.25
moderate, >0.25 significant). It is a monitoring check only; it never
retrains or modifies the model.

Validated on two real batches with known expected answers (full report
in `reports/drift_monitoring_w7.md`, JSON in `models/drift_report_*.json`):

| Signal | In-distribution (50 sample quotes) | Shifted (100 OOD quotes) |
|---|---|---|
| Word-count PSI | 0.0815 — stable | **1.7179 — significant** |
| OOV rate | 0.0000 — stable | 0.0768 — stable |
| Confidence PSI | 0.0653 — stable | **0.8048 — significant** |
| Predicted-label PSI | 0.0873 — stable | 0.1063 — moderate |
| Mean confidence | 0.196 (ref 0.192) | 0.154 (ref 0.192) |
| **Verdict** | **stable** | **significant** |

The shifted batch (`data/shifted_quotes.csv`, `random_state=42`) is
real DummyJSON quotes by authors **outside** the 10 training classes
(Churchill, Shakespeare, Lincoln, Hugo, Mother Teresa, …). The
detector catches it mainly through quote length (14.1 vs 22.0 mean
words) and confidence drop — not through OOV rate (0.077, still
"stable"): general-English vocabulary overlaps heavily across authors
and the model uses character n-grams, so OOV is the weak signal for
this model, documented as such rather than tuned away. Tests:
`tests/test_drift.py`, 7 checks, all pass.

**Decision: no model or API change.** Operating rule from here: run
`src/drift.py` on any new data source before folding it into training,
and investigate any moderate-or-worse batch before serving its
predictions downstream. The W5/W6 model step still stands as future
work: targeted data for Franklin, Abu Bakr and Umar, then retrain and
re-run the DistilBERT challenger with class weighting.

## Week 8: Confidence calibration + ONNX attempt (2026-12-02)

W5 showed the serving model's confidence is badly scaled: mean top-1
probability is only 0.176 on correct predictions and 0.146 on errors,
so a 0.5 threshold keeps just 1 of 319 test quotes. `src/calibrate.py`
tests Platt (sigmoid) calibration — the W4 tuned pipeline retrained on
the training split and wrapped in `CalibratedClassifierCV` (cv=5,
fitted on the training split only; the test split is never seen) —
against the serving model on the same fixed 319-quote test split.
Full numbers in `models/calibration_w8.json` and
`reports/calibration_w8.md`.

| Model | Accuracy | F1-macro | Log-loss | Brier | ECE |
|-------|----------|----------|----------|-------|-----|
| Serving v2.0.0 (uncalibrated) | **52.7%** | **0.460** | 1.993 | 0.821 | 0.365 |
| Calibrated challenger | 51.7% | 0.411 | **1.545** | **0.657** | **0.124** |

Calibration does exactly what it promises and costs exactly what it
costs. Probability quality improves sharply — ECE falls by two-thirds
(0.365 → 0.124), log-loss −0.45, Brier −0.16, and the correct-vs-wrong
confidence gap widens from 0.030 to 0.117 (0.453 vs 0.336) — so
thresholds become usable: at ≥0.5 the calibrated model keeps 25.4% of
quotes at 80.3% accuracy, and at ≥0.4 it keeps 44.8% at 69.9%, where
the uncalibrated model kept 0.3% and 0.6%. But top-1 quality drops:
accuracy −0.9 pts and F1-macro −0.049, because the 5-fold calibration
refits see less data per fold and Platt scaling reshuffles borderline
rankings.

**Decision: v2.0.0 stays the serving model** — under the W6 promotion
rule a challenger must beat it on accuracy *and* F1-macro, and this
one beats it on neither. The calibrated artifact
(`models/calibrated_classifier.joblib`, 17 MB) is committed as a
challenger for any future consumer that routes on probability quality
rather than top-1 ranking; `src/serve.py` is unchanged. Tests:
`tests/test_calibrate.py`, 11 checks, all pass.

Also attempted this week: **ONNX export — blocked, honestly.**
skl2onnx 1.20.0 refuses the serving pipeline with
`NotImplementedError: CountVectorizer cannot be converted, only
tokenizer='word' is fully supported` — the serving vectorizer uses
`analyzer='char_wb'`. Exporting only the logistic-regression head would
not be a deployable model, so no partial export was committed; the
exact blocker is recorded in `models/calibration_w8.json`. The W5/W6
model step still stands as future work: targeted data for Franklin,
Abu Bakr and Umar, then retrain and re-run the DistilBERT challenger
with class weighting.

## Week 9: Targeted data for the weak classes (2026-12-09)

The W5 plan was targeted data for Franklin, Abu Bakr and Umar. W9
probed Wikiquote for all three: Abu Bakr's page holds 2 bullets total
and Umar's 12 (no alternate-spelling pages exist), so no honest
targeted source was found for them — documented in
`reports/targeted_data_w9.md`, not worked around. For Franklin there
is one large clean corpus: **Poor Richard's Almanack** (1733–1758,
Franklin's own almanac under his Richard Saunders pseudonym) —
`src/scrape_poor_richard.py` extracted 587 sayings (nested
cross-references to other authors skipped, wikitext continuation
lines joined), **580 net-new** against the W4 dataset.

`src/targeted_retrain.py` ran the comparison the leak-free way: the
W4 319-quote test set held fixed, the 580 new records added to the
training side only (Franklin train 59 → 639), W4 hyperparameters held
constant. Full numbers in `models/targeted_w9.json`.

| Model (fixed test set) | Accuracy | F1-macro | Franklin F1 |
|---|---|---|---|
| Serving v2.0.0 | **52.7%** | **0.460** | 0.118 |
| W9 challenger | 51.1% | 0.452 | 0.154 |

Franklin recall doubled (0.133 → 0.267) but precision never moved
(0.105 → 0.108): Almanack sayings are short proverbs (median 59
chars) while test-set Franklin quotes come from letters and longer
writings, so the challenger learned "short aphorism → Franklin" and
paid for it in false positives, mostly at Nietzsche's and Twain's
expense (F1 −0.084 and −0.031).

**Decision: v2.0.0 stays the serving model** — under the W6 promotion
rule the challenger beats it on neither accuracy nor F1-macro. The
challenger artifact is committed (`models/targeted_classifier_w9.joblib`);
`src/serve.py` is unchanged and the W2 smoke tests re-pass. Lesson:
Franklin's problem is genre mismatch, not just volume — the next
attempt should be a smaller, genre-matched addition (letters /
*Autobiography* sentences), ahead of the class-weighted DistilBERT
re-run. Tests: `tests/test_targeted.py`, 5 checks, all pass.

## Week 10: DistilBERT re-run with class weighting (2026-12-16)

W3's DistilBERT challenger beat the W1 baseline on accuracy but
collapsed onto 4 of 10 classes (F1-macro 0.239) — no class weighting,
little data. W4 fixed the data (896 → 1,595); `src/finetune_bert_weighted.py`
fixes the loss: a Trainer subclass with balanced class-weighted
cross-entropy (weights 0.55–2.84 from the training split), everything
else identical to W3, judged against serving v2.0.0 on the **same**
fixed 319-quote test split (the serving model re-scored in-script, so
the comparison is paired). Full numbers in
`models/bert_weighted_w10.json` and `reports/distilbert_weighted_w10.md`.

| Model (fixed test set) | Accuracy | F1-macro | Classes predicted |
|---|---|---|---|
| Serving v2.0.0 | 52.7% | 0.460 | 10/10 |
| **W10 DistilBERT, class-weighted** | **55.2%** | **0.461** | **10/10** |

The collapse is fixed — every class is predicted — and this is the
first challenger to beat v2.0.0 on **both** promotion metrics. The
per-class picture is mixed, though: Kalam F1 0.42 → 0.64, Einstein
0.66 → 0.73, Franklin 0.12 → 0.23, but Nietzsche 0.68 → 0.31 and
Umar 0.27 → 0.09 (recall 0.06 despite a 1.90 class weight), and the
F1-macro margin is +0.001.

**Decision: registered as v3.1.0-experimental; v2.0.0 stays the
serving model.** The challenger passes the metric gate but is not
deployed: promotion also requires the API smoke tests to pass
against the new artifact, and the ~265 MB fine-tuned weights cannot
be committed through this repo's browser-upload flow (25 MB cap)
while `src/serve.py` serves the joblib pipeline. Deploying it would
need a large-artifact path (Git LFS or an external registry) decided
first — not justified on a +0.001 F1-macro margin with two classes
regressing. `src/serve.py` is unchanged; W2 smoke tests re-pass.
Tests: `tests/test_bert_weighted.py`, 5 checks, all pass.

## Week 11: Genre-matched Franklin data — the Autobiography (2026-12-23)

W9's Almanack addition (580 proverbs, median 59 chars) raised Franklin
recall but not precision; the recorded lesson was genre mismatch, and
the prescribed next attempt was a smaller, genre-matched addition.
`src/scrape_franklin_autobiography.py` builds that source from
Project Gutenberg #20203 (Franklin's *Autobiography*, public domain):
only Franklin's own prose (editor's introduction and footnotes
excluded), split into sentences filtered to 60–300 chars — a pool of
**1,357 sentences** (median 144 chars), 1,354 net-new.
`src/targeted_retrain_w11.py` adds a capped sample of **150**
(`random_state=42`) to the training side only, W4 test set and
hyperparameters held fixed. Full numbers in `models/targeted_w11.json`
and `reports/franklin_autobiography_w11.md`.

| Model (fixed test set) | Accuracy | F1-macro | Franklin F1 |
|---|---|---|---|
| Serving v2.0.0 | **52.7%** | **0.460** | 0.118 |
| W9 challenger (580 Almanack) | 51.1% | 0.452 | 0.154 |
| W11 challenger (150 Autobiography) | 51.7% | 0.452 | 0.146 |

Per record, the genre-matched addition is more efficient — a quarter
of W9's volume gets most of its Franklin gain, and precision edges up
(0.105 → 0.115) instead of staying flat — but the overall shape is
the same: Franklin's gain is paid for by Twain, Umar and Muhammad
Ali, so accuracy (−0.9 pts) and F1-macro (−0.007) fall. Two
single-class additions in a row now show targeted data alone moves
errors around rather than removing them.

**Decision: v2.0.0 stays the serving model** — under the W6 promotion
rule the challenger beats it on neither metric. The challenger
artifact is committed (`models/targeted_classifier_w11.joblib`);
`src/serve.py` is unchanged and the W2 smoke tests re-pass. Next
step: a combined rebalance across the error-trading classes, or the
large-artifact deployment path for the W10 transformer. Tests:
`tests/test_franklin_w11.py`, 5 checks, all pass.

## Week 12: Combined rebalance across the error-trading classes (2026-12-30)

W9 and W11 each added Franklin-only data; both raised Franklin F1
and both paid for it in the same classes (W11: Umar −0.060, Twain
−0.030, Muhammad Ali −0.026, Nietzsche −0.013 F1).
`src/rebalance_retrain_w12.py` runs the combined intervention the
last two reports prescribed, declared before the run and reported
as-is: the challenger trains on the W4 training side plus (1) the
**same** capped Franklin sample as W11 (150 *Autobiography*
sentences, same seed and leak guard — held identical so the only new
variable is the counterbalance) and (2) a deterministic 50%
oversample of each loser class's training-side rows (Umar 67 → +34,
Twain 167 → +84, Muhammad Ali 147 → +74, Nietzsche 91 → +46; 238
duplicates, no test rows touched). W4 test set and hyperparameters
held fixed. Full numbers in `models/rebalance_w12.json` and
`reports/rebalance_w12.md`.

| Model (fixed test set) | Accuracy | F1-macro | Franklin F1 |
|---|---|---|---|
| Serving v2.0.0 | **52.7%** | **0.460** | 0.118 |
| W11 challenger (Franklin only) | 51.7% | 0.452 | 0.146 |
| W12 challenger (Franklin + counterbalance) | 50.5% | 0.436 | 0.100 |

The counterbalance hurt the classes it targeted: Umar F1 collapsed
(0.267 → 0.148, recall 0.235 → 0.118), Nietzsche fell 0.680 → 0.622
and Muhammad Ali 0.675 → 0.632, and Franklin itself went backwards
vs W11 (0.146 → 0.100). Duplicating rows adds no new information —
it re-weights classes that `class_weight="balanced"` already
re-weights, sharpening the fit to already-seen quotes rather than to
each class's broader style.

**Decision: v2.0.0 stays the serving model** — under the W6 promotion
rule the challenger beats it on neither metric (accuracy −2.2 pts,
F1-macro −0.024). The challenger artifact is committed
(`models/rebalanced_classifier_w12.joblib`); `src/serve.py` is
unchanged and the W2 smoke tests re-pass. Three rebalancing attempts
in a row (W9, W11, W12) have now failed the same gate, so this
pipeline is treated as at its data ceiling; the remaining documented
direction is the large-artifact deployment path for the W10
transformer. Tests: `tests/test_rebalance_w12.py`, 5 checks, all pass.

## Integration

The trained pipeline (vectorizer + classifier in one object) is saved as
`models/quote_author_classifier.joblib` and loads with two lines:

```python
import joblib
clf = joblib.load("models/quote_author_classifier.joblib")
clf.predict(["The heart has its reasons which reason knows nothing of."])
# -> array(['Ali ibn Abi Talib (R.A)'], dtype=object)
```

`predict_proba` is available for confidence-threshold routing, and
`models/metrics.json` records the evaluation numbers for monitoring.

## Project structure

```
├── src/
│   ├── scrape.py      # web scraper (requests + BeautifulSoup)
│   ├── scrape_api.py  # API ingestion (DummyJSON)
│   ├── scrape_wikiquote.py # W4: Wikiquote ingestion (public API)
│   ├── process.py     # cleaning, normalization, label engineering
│   ├── train.py       # training, GridSearchCV tuning, evaluation
│   ├── serve.py       # FastAPI inference service (W2)
│   ├── finetune_bert.py # DistilBERT fine-tuning experiment (W3)
│   ├── learning_curve.py # W4: learning curves (fixed test split)
│   ├── error_analysis.py # W5: error analysis + evaluation report
│   ├── batch_predict.py # W6: batch inference CLI (CSV/.txt -> predictions CSV)
│   ├── drift.py       # W7: drift/monitoring check (batch vs training distribution)
│   ├── calibrate.py   # W8: confidence calibration experiment (Platt/sigmoid vs serving)
│   ├── scrape_poor_richard.py # W9: Poor Richard's Almanack ingestion (Franklin, targeted)
│   ├── targeted_retrain.py # W9: targeted-data challenger (train side only, fixed test set)
│   ├── finetune_bert_weighted.py # W10: DistilBERT re-run with class-weighted loss vs serving
│   ├── scrape_franklin_autobiography.py # W11: Autobiography sentences (Gutenberg #20203, Franklin)
│   ├── targeted_retrain_w11.py # W11: genre-matched Franklin challenger (capped sample, fixed test set)
│   └── rebalance_retrain_w12.py # W12: combined rebalance challenger (Franklin sample + oversample of W11 loser classes)
├── reports/
│   ├── error_analysis_w5.md # W5: human-readable error analysis report
│   ├── batch_inference_w6.md # W6: batch run results + versioning notes
│   ├── drift_monitoring_w7.md # W7: drift check design + validation results
│   ├── calibration_w8.md # W8: calibration results + ONNX blocker
│   ├── targeted_data_w9.md # W9: targeted-data probe + challenger results
│   ├── distilbert_weighted_w10.md # W10: class-weighted DistilBERT vs serving, per-class trade-offs
│   ├── franklin_autobiography_w11.md # W11: genre-matched Autobiography challenger results
│   └── rebalance_w12.md # W12: combined rebalance challenger results (negative result)
├── tests/
│   ├── test_serve.py  # API smoke tests against the real model
│   ├── test_batch_predict.py # W6: batch CLI tests (incl. batch vs API agreement)
│   ├── test_drift.py  # W7: drift CLI tests (in-distribution vs shifted batch)
│   ├── test_calibrate.py # W8: calibration artifact + metrics checks
│   ├── test_targeted.py # W9: targeted-data + serving-model-unchanged checks
│   ├── test_bert_weighted.py # W10: weighted-BERT metrics + registry + serving-unchanged checks
│   ├── test_franklin_w11.py # W11: Autobiography pool + challenger + serving-unchanged checks
│   └── test_rebalance_w12.py # W12: rebalance design + challenger + serving-unchanged checks
├── data/
│   ├── raw/           # scraped JSON (reproducible inputs)
│   ├── processed/     # model-ready CSV
│   ├── raw/quotes_poor_richard_raw.json # W9: 587 Poor Richard's Almanack sayings (Franklin)
│   ├── raw/quotes_franklin_autobiography_raw.json # W11: 1,357 Autobiography sentences (Franklin)
│   ├── sample_quotes.csv # W6: 50-quote demo input for the batch CLI
│   ├── sample_quotes_predictions.csv # W6: scored output (v2.0.0)
│   └── shifted_quotes.csv # W7: 100 OOD quotes (authors outside the 10 classes)
├── models/
│   ├── quote_author_classifier.joblib
│   ├── versions.json  # W6: model version registry (SHA-256 per version)
│   ├── MODEL_VERSIONS.md # W6: promotion rule, rollback, retention limits
│   ├── metrics.json
│   ├── metrics_w1.json   # W4: preserved W1 baseline metrics
│   ├── learning_curve.json/.csv # W4: learning-curve points
│   ├── bert_metrics.json   # W3: DistilBERT vs baseline comparison
│   ├── error_analysis.json # W5: per-class + confusion + confidence analysis
│   ├── drift_report_indistribution.json # W7: drift report, in-distribution batch (stable)
│   ├── drift_report_shifted.json # W7: drift report, OOD batch (significant)
│   ├── calibration_w8.json # W8: calibration metrics (ECE/log-loss/Brier/thresholds) + ONNX blocker
│   ├── calibrated_classifier.joblib # W8: calibrated challenger artifact (not serving)
│   ├── targeted_w9.json # W9: paired fixed-test comparison (serving vs targeted challenger)
│   ├── targeted_classifier_w9.joblib # W9: targeted-data challenger artifact (not serving)
│   ├── bert_weighted_w10.json # W10: paired fixed-test comparison (serving vs class-weighted DistilBERT)
│   ├── targeted_w11.json # W11: paired fixed-test comparison (serving vs Autobiography challenger)
│   ├── targeted_classifier_w11.joblib # W11: genre-matched challenger artifact (not serving)
│   ├── rebalance_w12.json # W12: paired fixed-test comparison (serving vs combined-rebalance challenger)
│   ├── rebalanced_classifier_w12.joblib # W12: combined-rebalance challenger artifact (not serving)
│   └── bert_label_map.json # W3: label ordering for the BERT run
└── requirements.txt
```
