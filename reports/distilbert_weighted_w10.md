# Week 10 — DistilBERT re-run with class weighting (2026-12-16)

## Why this experiment

W3's DistilBERT run beat the then-baseline on accuracy (49.4% vs
43.3%) but collapsed: it predicted only 4 of the 10 authors, never
the other 6, and its F1-macro was 0.239 vs the baseline's 0.341. Two
suspected causes were recorded at the time: (a) no class weighting in
the default Trainer loss (the TF-IDF baseline used
`class_weight="balanced"`), and (b) too little training data. W4
fixed (b) — 896 → 1,595 records. W10 fixes (a) and re-runs the
challenger against the current serving model.

## Setup

- Script: `src/finetune_bert_weighted.py` — a `Trainer` subclass whose
  cross-entropy loss is weighted by the balanced class weights of the
  training split (`w_c = n / (10 · n_c)`; range 0.55 for Einstein to
  2.84 for Abu Bakr).
- Everything else matches W3: `distilbert-base-uncased`, 3 epochs,
  lr 2e-5, batch 8, max length 64 tokens (102/1,595 quotes truncated),
  CPU training, ~33 min.
- Split: the exact W4 split (80/20, `random_state=42`, stratified) —
  1,276 train / 319 test. The serving model v2.0.0 was re-scored on
  the same 319 quotes inside the same script, so the comparison is
  paired. Full numbers: `models/bert_weighted_w10.json`.

## Results (fixed 319-quote test set)

| Model | Accuracy | F1-macro | Classes predicted |
|-------|----------|----------|-------------------|
| Serving v2.0.0 (TF-IDF + LogReg) | 52.7% | 0.460 | 10/10 |
| **W10 DistilBERT, class-weighted** | **55.2%** | **0.461** | **10/10** |
| W3 DistilBERT, unweighted (different, smaller split — context only) | 49.4% | 0.239 | 4/10 |

Class weighting did the job it was supposed to do: the collapse is
gone. Every author is predicted at least once, and the challenger
beats the serving model on both promotion metrics — the first
challenger to do so.

Per-class F1 (W10 challenger vs serving v2.0.0, same test quotes):

| Author | Serving | W10 | Δ |
|--------|---------|-----|---|
| Abdul Kalam | 0.421 | 0.644 | +0.223 |
| Albert Einstein | 0.655 | 0.729 | +0.074 |
| Mark Twain | 0.364 | 0.435 | +0.071 |
| Benjamin Franklin | 0.118 | 0.229 | +0.111 |
| Rumi | 0.686 | 0.747 | +0.061 |
| Muhammad Ali | 0.675 | 0.692 | +0.017 |
| Ali ibn Abi Talib (R.A) | 0.472 | 0.481 | +0.009 |
| Abu Bakr (R.A) | 0.258 | 0.256 | −0.002 |
| Umar ibn Al-Khattāb (R.A) | 0.267 | 0.087 | −0.180 |
| Friedrich Nietzsche | 0.680 | 0.308 | −0.372 |

The aggregate win hides a real trade: the transformer is much better
on Kalam, Einstein, Twain and Franklin, but much worse on Nietzsche
(recall 0.77 → 0.27) and Umar (recall 0.24 → 0.06 — it finds only 1
of 17 Umar quotes despite the 1.90 class weight). The F1-macro
margin over the serving model is +0.001 — a tie for practical
purposes — while the accuracy margin is a clearer +2.5 pts.

## Decision: registered as v3.1.0-experimental; v2.0.0 stays serving

Under the W6 promotion rule the challenger passes the metric gate
(beat serving on accuracy *and* F1-macro, same fixed split, README
write-up — this report). It is **not deployed**, because promotion
also requires the API smoke tests to pass against the new artifact,
and there is no artifact to test: the fine-tuned weights (~265 MB)
cannot be committed through this repo's browser-upload flow
(GitHub's 25 MB cap) and `src/serve.py` serves the joblib pipeline.
Deploying the transformer would need a large-artifact path (Git LFS
or an external model registry) decided first — and on a +0.001
F1-macro margin with two classes regressing, that investment is not
justified yet. The challenger is registered in
`models/versions.json` as v3.1.0-experimental; `src/serve.py` is
unchanged and the W2 smoke tests re-pass against v2.0.0.

## Reproduce

```bash
.venv/bin/python src/finetune_bert_weighted.py   # ~33 min on CPU
.venv/bin/python tests/test_bert_weighted.py     # bookkeeping checks
```

Next: a smaller, genre-matched Franklin addition (letters /
*Autobiography* sentences, per the W9 lesson), and a decision on a
large-artifact deployment path before any transformer promotion.
