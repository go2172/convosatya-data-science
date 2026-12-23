# W11 — Genre-matched Franklin data: the Autobiography (2026-12-23)

## Question

W9 added 580 Poor Richard's Almanack proverbs for Franklin: recall
doubled but precision stayed flat, and the challenger was not promoted.
The recorded lesson was genre mismatch — Almanack sayings are short
proverbs (median 59 chars) — and W10 repeated the prescription: a
smaller, genre-matched addition (letters / *Autobiography*). W11 tests
exactly that.

## Source

Project Gutenberg eBook #20203, *The Autobiography of Benjamin
Franklin* (public domain). `src/scrape_franklin_autobiography.py`
takes only Franklin's own prose: the text is sliced from his opening
letter ("Dear son: I have ever had pleasure...") to the Gutenberg END
marker, excluding the editor's 1916 introduction and front matter;
indented footnote/illustration blocks and bracketed transcriber lines
are dropped. Sentences are filtered to 60–300 chars / 10–55 words.

- Raw pool: **1,357 sentences** (median 144 chars — prose, not proverbs)
- Net-new vs the W4 dataset: **1,354** (3 exact overlaps excluded)
- Sampled for training: **150** (cap 150, `random_state=42`,
  sampled median 143.5 chars) — vs W9's 580 added uncapped

## Method

Same paired, leak-free recipe as W9 (`src/targeted_retrain_w11.py`):
the W4 319-quote test set is held fixed, the 150 sampled sentences go
to the training side only (Franklin train 59 → 209), and the W4
hyperparameters are held constant (char_wb (3,5), 50k features,
C=0.5, balanced class weights). No re-tuning.

## Results (fixed 319-quote test set)

| Model | Accuracy | F1-macro | Franklin P | Franklin R | Franklin F1 |
|---|---|---|---|---|---|
| Serving v2.0.0 | **52.7%** | **0.460** | 0.105 | 0.133 | 0.118 |
| W9 challenger (580 Almanack) | 51.1% | 0.452 | 0.108 | 0.267 | 0.154 |
| W11 challenger (150 Autobiography) | 51.7% | 0.452 | 0.115 | 0.200 | 0.146 |

Full per-class numbers: `models/targeted_w11.json`.

## Reading

The genre-matched addition behaves a little better than the Almanack
addition per record — with about a quarter of the added volume it gets
most of W9's Franklin gain (F1 +0.029 vs +0.036) and, unlike W9,
Franklin precision moves up slightly (0.105 → 0.115) instead of
staying flat. But the overall trade-off is the same shape: Franklin's
gain is paid for by Twain (F1 0.364 → 0.333), Umar (0.267 → 0.207) and
Muhammad Ali (0.675 → 0.649), so accuracy (−0.9 pts) and F1-macro
(−0.007) both fall.

Two targeted single-class additions in a row (W9, W11) now show the
same pattern: pushing one weak class up with extra data alone moves
errors around rather than removing them. The bottleneck looks less
like Franklin's volume or genre and more like the shared
aphorism/prose feature space across Franklin, Twain and the religious
cluster identified in W5.

## Decision

**v2.0.0 stays the serving model** — under the W6 promotion rule the
W11 challenger beats it on neither accuracy nor F1-macro. The
challenger artifact is committed
(`models/targeted_classifier_w11.joblib`); `src/serve.py` is unchanged
and the W2 smoke tests re-pass. Tests: `tests/test_franklin_w11.py`,
5 checks, all pass.

Next step: stop adding single-class data. A more promising direction
is a combined rebalance (targeted data for Franklin *and* the classes
it trades errors with), or accepting v2.0.0's profile and working on
the serving/deployment side (e.g. the large-artifact path the W10
transformer needs).
