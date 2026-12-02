"""Stage 10 — Drift / monitoring check (Week 7).

Compares a new batch of quotes against the training distribution
(`data/processed/quotes_processed.csv`) and the serving model, so a
silent change in incoming data is caught before it quietly degrades
predictions. This is a monitoring check, not a retraining step: it
never modifies the model.

Usage (from the repo root, with the project venv active):

    .venv/bin/python src/drift.py data/sample_quotes.csv
    .venv/bin/python src/drift.py data/shifted_quotes.csv --out models/drift_shifted.json

Signals (each reported with its raw numbers, not just a verdict):
  * Word-count distribution — PSI of the batch vs the reference, using
    reference decile bins.
  * Vocabulary — out-of-vocabulary (OOV) token rate: fraction of batch
    word tokens that never appear in the reference texts.
  * Model confidence — mean top-1 confidence on the batch vs the
    reference, plus PSI over fixed confidence bins.
  * Predicted-label distribution — PSI of the batch's predicted
    authors vs the reference's predicted authors.

PSI bands (standard rule of thumb): < 0.10 stable, 0.10-0.25 moderate
shift, > 0.25 significant shift. The overall verdict is the worst
single signal, with the OOV rate mapped onto the same bands
(< 0.10 stable, 0.10-0.25 moderate, > 0.25 significant) — that mapping
is a project convention, documented here, not a standard.

Output: a JSON report (default `models/drift_report.json`) and a
one-screen console summary. Exit code 0 = check completed (any
verdict); non-zero = input/model problem, nothing is written.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = BASE_DIR / "models" / "quote_author_classifier.joblib"
DEFAULT_REFERENCE = BASE_DIR / "data" / "processed" / "quotes_processed.csv"
TOKEN_RE = re.compile(r"[a-z']+")
CONF_BINS = np.array([0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 1.000001])
EPS = 1e-4


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two proportion vectors."""
    e = np.clip(expected.astype(float), EPS, None)
    a = np.clip(actual.astype(float), EPS, None)
    e /= e.sum()
    a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def band(value: float) -> str:
    if value < 0.10:
        return "stable"
    if value <= 0.25:
        return "moderate"
    return "significant"


def read_batch_texts(inp: Path) -> list[str]:
    if inp.suffix.lower() == ".csv":
        df = pd.read_csv(inp)
        if "text" not in df.columns:
            raise ValueError(f"{inp}: CSV input needs a 'text' column (found: {list(df.columns)})")
        texts = [str(t).strip() for t in df["text"].dropna() if str(t).strip()]
    else:
        texts = [ln.strip() for ln in inp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not texts:
        raise ValueError(f"{inp}: no non-empty quotes found")
    return texts


def distribution_psi(ref_values: np.ndarray, batch_values: np.ndarray, bins: np.ndarray) -> float:
    ref_hist, _ = np.histogram(ref_values, bins=bins)
    batch_hist, _ = np.histogram(batch_values, bins=bins)
    return psi(ref_hist / max(ref_hist.sum(), 1), batch_hist / max(batch_hist.sum(), 1))


def main() -> int:
    parser = argparse.ArgumentParser(description="Drift check: compare a batch of quotes to the training distribution")
    parser.add_argument("input", help="CSV (with a 'text' column) or .txt (one quote per line)")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE), help="Reference CSV with a 'text' column")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Model .joblib path")
    parser.add_argument("--out", default=None, help="JSON report path (default: models/drift_report.json)")
    args = parser.parse_args()

    inp, ref_path, model_path = Path(args.input), Path(args.reference), Path(args.model)
    for p, what in ((inp, "input"), (ref_path, "reference"), (model_path, "model")):
        if not p.exists():
            print(f"error: {what} file not found: {p}", file=sys.stderr)
            return 2
    try:
        batch_texts = read_batch_texts(inp)
        ref_df = pd.read_csv(ref_path)
        if "text" not in ref_df.columns:
            raise ValueError(f"{ref_path}: reference CSV needs a 'text' column")
        ref_texts = [str(t) for t in ref_df["text"].dropna()]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    model = joblib.load(model_path)
    labels = list(model.classes_)

    # --- Text signals -------------------------------------------------
    ref_words = np.array([len(tokenize(t)) for t in ref_texts], dtype=float)
    batch_words = np.array([len(tokenize(t)) for t in batch_texts], dtype=float)
    decile_bins = np.unique(np.quantile(ref_words, np.linspace(0, 1, 11)))
    decile_bins[0] -= 1
    decile_bins[-1] += 1
    length_psi = distribution_psi(ref_words, batch_words, decile_bins)

    ref_vocab = set()
    for t in ref_texts:
        ref_vocab.update(tokenize(t))
    batch_tokens = [tok for t in batch_texts for tok in tokenize(t)]
    oov = sum(1 for tok in batch_tokens if tok not in ref_vocab)
    oov_rate = oov / max(len(batch_tokens), 1)

    # --- Model signals ------------------------------------------------
    ref_proba = model.predict_proba(ref_texts)
    batch_proba = model.predict_proba(batch_texts)
    ref_conf = ref_proba.max(axis=1)
    batch_conf = batch_proba.max(axis=1)
    conf_psi = distribution_psi(ref_conf, batch_conf, CONF_BINS)

    ref_pred = ref_proba.argmax(axis=1)
    batch_pred = batch_proba.argmax(axis=1)
    ref_label_dist = np.bincount(ref_pred, minlength=len(labels)) / len(ref_pred)
    batch_label_dist = np.bincount(batch_pred, minlength=len(labels)) / len(batch_pred)
    label_psi = psi(ref_label_dist, batch_label_dist)

    signals = {
        "word_count_psi": {"value": round(length_psi, 4), "band": band(length_psi)},
        "oov_rate": {"value": round(float(oov_rate), 4), "band": band(oov_rate)},
        "confidence_psi": {"value": round(conf_psi, 4), "band": band(conf_psi)},
        "predicted_label_psi": {"value": round(label_psi, 4), "band": band(label_psi)},
    }
    severity = {"stable": 0, "moderate": 1, "significant": 2}
    verdict = max((s["band"] for s in signals.values()), key=lambda b: severity[b])

    report = {
        "input": str(inp),
        "reference": str(ref_path),
        "n_reference": len(ref_texts),
        "n_batch": len(batch_texts),
        "reference_vocab_size": len(ref_vocab),
        "batch_tokens": len(batch_tokens),
        "word_count": {
            "reference_mean": round(float(ref_words.mean()), 2),
            "batch_mean": round(float(batch_words.mean()), 2),
        },
        "confidence": {
            "reference_mean": round(float(ref_conf.mean()), 4),
            "batch_mean": round(float(batch_conf.mean()), 4),
        },
        "predicted_label_distribution": {
            labels[i]: {"reference": round(float(ref_label_dist[i]), 4),
                        "batch": round(float(batch_label_dist[i]), 4)}
            for i in range(len(labels))
        },
        "signals": signals,
        "verdict": verdict,
    }

    out_path = Path(args.out) if args.out else BASE_DIR / "models" / "drift_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"drift check: {inp.name} (n={len(batch_texts)}) vs reference (n={len(ref_texts)})")
    for name, s in signals.items():
        print(f"  {name:22s} {s['value']:.4f}  {s['band']}")
    print(f"  mean confidence: reference {report['confidence']['reference_mean']} -> batch {report['confidence']['batch_mean']}")
    print(f"  verdict: {verdict}  -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
