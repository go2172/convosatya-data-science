"""Stage 8 — Batch inference CLI (Week 6).

Runs the serving classifier over a file of quotes and writes predictions
to CSV, so a whole batch can be scored offline without the API running.

Usage (from the repo root, with the project venv active):

    .venv/bin/python src/batch_predict.py data/sample_quotes.csv
    .venv/bin/python src/batch_predict.py quotes.txt --out predictions.csv --top-k 5
    .venv/bin/python src/batch_predict.py data/sample_quotes.csv --threshold 0.2

Input formats:
  * CSV: must have a `text` column (an `author` column, if present, is
    kept in the output so a spot-check accuracy can be computed).
  * .txt: one quote per line; blank lines are skipped with a warning.

Output CSV columns: text, predicted_author, confidence,
top_1_author, top_1_confidence, ... (up to --top-k), low_confidence
(1 when confidence < --threshold), model_version, model_sha256.

The model version is resolved from models/versions.json by matching the
SHA-256 of the loaded model file, so every batch output is traceable to
exactly one registered model version. Exit code 0 = batch completed;
non-zero = input or model problem (nothing is written on failure).
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = BASE_DIR / "models" / "quote_author_classifier.joblib"
VERSIONS_PATH = BASE_DIR / "models" / "versions.json"
DEFAULT_THRESHOLD = 0.0  # 0 = flag nothing; use --threshold to gate


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_version(model_path: Path) -> tuple[str, str]:
    """Return (version, sha256) for a model file via the versions registry."""
    digest = sha256_of(model_path)
    if VERSIONS_PATH.exists():
        registry = json.loads(VERSIONS_PATH.read_text())
        for entry in registry.get("versions", []):
            if entry.get("sha256") == digest:
                return entry["version"], digest
    return "unregistered", digest


def read_texts(inp: Path) -> tuple[list[str], list[dict]]:
    """Return (texts, extra_columns) — extra columns pass through to output."""
    if inp.suffix.lower() == ".csv":
        with open(inp, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "text" not in reader.fieldnames:
                raise ValueError(
                    f"{inp}: CSV input needs a 'text' column "
                    f"(found: {reader.fieldnames})"
                )
            extra_keys = [k for k in reader.fieldnames if k != "text"]
            rows = list(reader)
            kept = [r for r in rows if (r.get("text") or "").strip()]
            skipped = len(rows) - len(kept)
            if skipped:
                print(f"warning: skipped {skipped} blank row(s) in {inp}", file=sys.stderr)
            texts = [r["text"].strip() for r in kept]
            extras = [{k: r.get(k, "") for k in extra_keys} for r in kept]
            if not texts:
                raise ValueError(f"{inp}: no non-empty quotes found")
            return texts, extras
    # Plain text: one quote per line.
    lines = inp.read_text(encoding="utf-8").splitlines()
    texts, skipped = [], 0
    for line in lines:
        line = line.strip()
        if line:
            texts.append(line)
        else:
            skipped += 1
    if skipped:
        print(f"warning: skipped {skipped} blank line(s) in {inp}", file=sys.stderr)
    if not texts:
        raise ValueError(f"{inp}: no non-empty quotes found")
    return texts, [{} for _ in texts]


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-predict quote authors")
    parser.add_argument("input", nargs="?", help="CSV (with a 'text' column) or .txt (one quote per line)")
    parser.add_argument("--out", default=None, help="Output CSV path (default: <input stem>_predictions.csv next to the input)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Model .joblib path")
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 11), help="Top candidates to include (1-10)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Flag rows with confidence below this value as low_confidence")
    parser.add_argument("--version", action="store_true", help="Print the resolved model version and exit")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"error: model file not found: {model_path}", file=sys.stderr)
        return 2
    version, digest = resolve_version(model_path)
    if args.version:
        print(f"model: {model_path}")
        print(f"version: {version}")
        print(f"sha256: {digest}")
        return 0
    if not args.input:
        print("error: input file is required (unless using --version)", file=sys.stderr)
        return 2

    inp = Path(args.input)
    if not inp.exists():
        print(f"error: input file not found: {inp}", file=sys.stderr)
        return 2
    try:
        texts, extras = read_texts(inp)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    t0 = time.time()
    model = joblib.load(model_path)
    proba = model.predict_proba(texts)
    labels = list(model.classes_)
    preds = model.predict(texts)
    elapsed = time.time() - t0

    out_path = Path(args.out) if args.out else inp.with_name(f"{inp.stem}_predictions.csv")
    top_k = min(args.top_k, len(labels))
    fieldnames = ["text", "predicted_author", "confidence"]
    for i in range(1, top_k + 1):
        fieldnames += [f"top_{i}_author", f"top_{i}_confidence"]
    fieldnames += ["low_confidence", "model_version", "model_sha256"]
    extra_keys = sorted({k for e in extras for k in e})
    fieldnames += [k for k in extra_keys if k not in fieldnames]

    n_low = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for text, pred, row_proba, extra in zip(texts, preds, proba, extras):
            order = row_proba.argsort()[::-1][:top_k]
            conf = float(row_proba[order[0]])
            low = 1 if conf < args.threshold else 0
            n_low += low
            row = {
                "text": text,
                "predicted_author": pred,
                "confidence": round(conf, 4),
                "low_confidence": low,
                "model_version": version,
                "model_sha256": digest,
            }
            for i, idx in enumerate(order, start=1):
                row[f"top_{i}_author"] = labels[idx]
                row[f"top_{i}_confidence"] = round(float(row_proba[idx]), 4)
            row.update(extra)
            writer.writerow(row)

    print(f"model version: {version} (sha256 {digest[:12]}...)")
    print(f"scored {len(texts)} quote(s) in {elapsed:.2f}s "
          f"({len(texts) / max(elapsed, 1e-6):.1f} quotes/s) -> {out_path}")
    if args.threshold > 0:
        print(f"low-confidence rows (< {args.threshold}): {n_low} / {len(texts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
