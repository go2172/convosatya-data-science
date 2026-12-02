# Week 7 — Drift / monitoring check (`src/drift.py`)

A monitoring CLI that compares a new batch of quotes against the
training distribution (`data/processed/quotes_processed.csv`, 1,595
quotes) and the serving model (v2.0.0). It never retrains or modifies
the model — it exists so a silent change in incoming data is caught
before it quietly degrades predictions.

## Signals

| Signal | Method | Bands |
|---|---|---|
| Word-count PSI | Batch vs reference, reference-decile bins | <0.10 stable, 0.10–0.25 moderate, >0.25 significant |
| OOV rate | Fraction of batch word tokens absent from the reference vocabulary (5,554 tokens) | Same bands (project convention, documented in the script) |
| Confidence PSI | Top-1 confidence, fixed bins, batch vs reference | Standard PSI bands |
| Predicted-label PSI | Predicted-author distribution, batch vs reference | Standard PSI bands |

Overall verdict = worst single signal.

## Validation runs (2026-11-25)

Two real batches, chosen so the expected answer is known in advance:

1. **In-distribution** — `data/sample_quotes.csv` (50 quotes drawn from
   the processed dataset in W6). Expected: stable.
2. **Shifted** — `data/shifted_quotes.csv` (100 real DummyJSON quotes,
   `random_state=42`, by authors **outside** the 10 training classes —
   Churchill, Shakespeare, Lincoln, Hugo, Mother Teresa, …). Expected:
   flagged. Full JSON: `models/drift_report_indistribution.json`,
   `models/drift_report_shifted.json`.

| Signal | In-distribution (n=50) | Shifted (n=100) |
|---|---|---|
| Word-count PSI | 0.0815 — stable | **1.7179 — significant** |
| OOV rate | 0.0000 — stable | 0.0768 — stable |
| Confidence PSI | 0.0653 — stable | **0.8048 — significant** |
| Predicted-label PSI | 0.0873 — stable | 0.1063 — moderate |
| Mean top-1 confidence | 0.196 (reference 0.192) | 0.154 (reference 0.192) |
| Mean word count | 19.3 (reference 22.0) | 14.1 (reference 22.0) |
| **Verdict** | **stable** | **significant** |

## Reading the result

The check behaves as designed: the in-distribution batch is stable on
every signal, and the out-of-distribution batch is caught — mainly by
**quote length** (OOD DummyJSON quotes are much shorter: 14.1 vs 22.0
mean words) and by **model confidence** (mean top-1 confidence drops
from 0.192 to 0.154, PSI 0.80).

Two honest caveats:

- **OOV rate is the weak signal here** (0.077, "stable" even on OOD
  data): general-English quote vocabulary overlaps heavily across
  authors, and the classifier itself uses character n-grams, so token
  OOV was never going to be the tripwire for this model. Length and
  confidence carry the detection.
- The shifted batch is an extreme case (entirely unseen authors), used
  to prove the detector fires. Real production drift would usually be
  subtler — e.g. a new source with longer quotes — which is exactly
  what the word-count and confidence signals are sensitive to.

## Tests

`tests/test_drift.py` — 7 checks, all pass: both runs exit 0, the
report carries all four signals and all 10 label distributions, the
shifted batch's OOV rate and verdict are worse than the
in-distribution batch's, and a CSV without a `text` column fails
non-zero.

## Decision

No model or API change. Suggested operating rule: run `src/drift.py`
on any new data source before folding it into training (the W4
Wikiquote expansion would have been a good candidate), and investigate
any batch whose verdict is moderate or worse before serving its
predictions downstream.
