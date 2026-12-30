# W12 — Combined rebalance across the error-trading classes (2026-12-30)

## Question

W9 (580 Almanack proverbs) and W11 (150 *Autobiography* sentences)
each added Franklin-only data. Both raised Franklin F1 and both paid
for it in the same classes — in W11: Umar −0.060, Twain −0.030,
Muhammad Ali −0.026, Nietzsche −0.013 F1 on the fixed test set. The
recorded next step in both reports was a combined rebalance across
the classes that trade errors, instead of a third single-class
addition. W12 tests exactly that.

## Method

`src/rebalance_retrain_w12.py`, one combined intervention declared
before the run, evaluated once and reported as-is:

- The W4 319-quote test set is held fixed (80/20, `random_state=42`,
  stratified) and never trained on.
- The challenger trains on the W4 training side (1,276 quotes) plus:
  1. The **same** capped Franklin sample as W11 — 150 *Autobiography*
     sentences, same seed, same leak guard — held identical so the
     only new variable vs W11 is the counterbalance.
  2. A counterbalance oversample: for each of the four classes that
     lost F1 in W11, a deterministic 50% sample (`random_state=42`)
     of that class's **training-side** rows is duplicated once:
     Umar 67 → +34, Twain 167 → +84, Muhammad Ali 147 → +74,
     Nietzsche 91 → +46 (238 duplicates total). No test rows are
     duplicated; no new external data is introduced for these classes.
- Challenger training size: 1,664 rows (Franklin train 59 → 209).
- W4 hyperparameters held constant (char_wb (3,5), 50k features,
  C=0.5, `class_weight="balanced"`). No re-tuning.

## Results (fixed 319-quote test set)

| Model | Accuracy | F1-macro | Franklin F1 |
|---|---|---|---|
| Serving v2.0.0 | **52.7%** | **0.460** | 0.118 |
| W11 challenger (Franklin only) | 51.7% | 0.452 | 0.146 |
| W12 challenger (Franklin + counterbalance) | 50.5% | 0.436 | 0.100 |

Per-class F1, serving → W12 challenger:

| Class | F1 | Δ |
|---|---|---|
| Umar ibn Al-Khattāb (R.A) | 0.267 → 0.148 | −0.119 |
| Friedrich Nietzsche | 0.680 → 0.622 | −0.058 |
| Muhammad Ali | 0.675 → 0.632 | −0.043 |
| Rumi | 0.686 → 0.654 | −0.032 |
| Benjamin Franklin | 0.118 → 0.100 | −0.018 |
| Mark Twain | 0.364 → 0.366 | +0.003 |
| Abdul Kalam | 0.421 → 0.436 | +0.015 |
| Abu Bakr (R.A) | 0.258 → 0.267 | +0.009 |
| Albert Einstein | 0.655 → 0.661 | +0.006 |
| Ali ibn Abi Talib (R.A) | 0.472 → 0.472 | 0.000 |

Full numbers: `models/rebalance_w12.json`.

## Reading

The counterbalance did not protect the classes it targeted — it hurt
two of them further. Umar, the class with the largest oversample
relative to its distinct data (34 duplicates on 67 unique rows),
collapsed: precision 0.308 → 0.200, recall 0.235 → 0.118. Nietzsche
recall fell 0.773 → 0.636 and Muhammad Ali recall 0.730 → 0.649.
Franklin itself went backwards vs W11 (F1 0.146 → 0.100, precision
0.115 → 0.080): with the other classes' duplicated rows competing,
the Franklin addition stopped paying off at all.

The mechanism is not mysterious: duplicating existing rows adds no
new information. It re-weights classes that `class_weight="balanced"`
already re-weights, sharpening the model's fit to the exact training
quotes it has already seen (and their idiosyncrasies) rather than to
each class's broader style. W9/W11 showed new data for one class
trades errors; W12 shows duplicated data for the trading classes
trades them worse.

Three rebalancing attempts in a row (W9, W11, W12) now fail the same
promotion gate. The honest conclusion is that this TF-IDF/LogReg
pipeline on this dataset is at its data ceiling: the remaining errors
are in the shared aphorism/prose feature space (W5), and neither more
Franklin data nor re-weighting the existing rows moves them.

## Decision

**v2.0.0 stays the serving model** — under the W6 promotion rule the
W12 challenger beats it on neither accuracy (−2.2 pts) nor F1-macro
(−0.024). The challenger artifact is committed
(`models/rebalanced_classifier_w12.joblib`); `src/serve.py` is
unchanged and the W2 smoke tests re-pass. Tests:
`tests/test_rebalance_w12.py`, 5 checks, all pass.

Next step: stop rebalancing this pipeline. The remaining documented
direction is the serving/deployment side — the large-artifact path
(Git LFS or an external model registry) that the W10 class-weighted
DistilBERT challenger (55.2% / F1-macro 0.461, the only challenger to
pass the metric gate) needs before it can be served.
