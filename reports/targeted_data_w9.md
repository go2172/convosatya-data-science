# Week 9 — Targeted data for the weak classes (2026-12-09)

W5's standing plan: add targeted data for Franklin (F1 0.12), Abu Bakr
(0.26) and Umar (0.27), then retrain. This week probed real sources for
all three, found one large clean corpus (Franklin only), and ran a
paired, leak-free challenger experiment. Full numbers:
`models/targeted_w9.json`; code: `src/scrape_poor_richard.py`,
`src/targeted_retrain.py`; tests: `tests/test_targeted.py` (5 checks).

## Source probe

| Author | Source probed | Yield |
|---|---|---|
| Benjamin Franklin | Wikiquote, *Poor Richard's Almanack* page (Franklin's almanac, 1733–1758, pseudonym Richard Saunders) | **587 records** after cleaning (599 top-level bullets; nested cross-references to other authors skipped, `:` continuation lines joined), **580 net-new** vs the W4 dataset |
| Abu Bakr (R.A) | Wikiquote author page; alternate page "Abu Bakr al-Siddiq" | Page holds **2 bullets total** (W4 kept 1); alternate page does not exist (`missingtitle`) |
| Umar ibn Al-Khattāb (R.A) | Wikiquote author page; alternates "Umar ibn al-Khattab", "Omar ibn al-Khattab", "Caliph Umar" | Page holds **12 bullets total** (W4 kept 1); all three alternate pages do not exist |

No comparable targeted source exists on Wikiquote for Abu Bakr or
Umar, and no other source was substituted: folding in Disputed /
Attributed sections or unattributed quote sites would trade label
quality for volume. Their data problem stays open and documented.

## Experiment design

- W4 test set held **fixed** (319 quotes, 80/20 seed-42 stratified
  split of the 1,595-quote W4 dataset) — neither model trains on it.
- Challenger = W4 training side (1,276) + all 580 net-new Almanack
  records (Franklin train count 59 → 639). Net-new means zero overlap
  with the whole W4 dataset, so the new source cannot leak test items.
- W4 hyperparameters held constant (char_wb (3,5), 50k features,
  C=0.5, `class_weight="balanced"`); no re-tuning. The only changed
  variable is the targeted data.

## Results (same fixed 319-quote test set)

| Model | Accuracy | F1-macro | Franklin P / R / F1 |
|---|---|---|---|
| Serving v2.0.0 | **52.7%** | **0.460** | 0.105 / 0.133 / 0.118 |
| W9 challenger | 51.1% | 0.452 | 0.108 / 0.267 / 0.154 |

Franklin recall doubled (2/15 → 4/15 test quotes found) and Umar F1
rose 0.267 → 0.320, but Franklin precision did not move (0.105 →
0.108): with Almanack sayings at ~35% of the training rows, the model
predicts Franklin far more often and is usually wrong — the Almanack
style (short proverbs, median 59 chars) does not match the test-set
Franklin quotes, which come from letters and longer writings. The
cost landed on the aphoristic neighbours: Nietzsche F1 0.680 →
0.596, Twain 0.364 → 0.333, Ali 0.472 → 0.448, Muhammad Ali 0.675 →
0.649.

## Decision

**v2.0.0 stays the serving model.** Under the W6 promotion rule a
challenger must beat it on accuracy *and* F1-macro on the fixed test
set; this one beats it on neither (−1.6 pts accuracy, −0.008
F1-macro), despite the Franklin-recall gain. The challenger artifact
is committed (`models/targeted_classifier_w9.joblib`) with its full
paired comparison, and `src/serve.py` is unchanged (W2 smoke tests
re-run and pass).

Lesson for the next attempt: the Franklin problem is style mismatch,
not just volume — 580 in-style-but-off-genre quotes bought recall at
the price of precision. A smaller, genre-matched addition (Franklin
letters / *Autobiography* sentences, capped near the other classes'
sizes) is the better next experiment, ahead of the class-weighted
DistilBERT re-run.
