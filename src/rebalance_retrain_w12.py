"""
Stage 15 (W12) — Combined rebalance challenger.

W9 and W11 each added Franklin-only data. Both raised Franklin F1 and
both paid for it in the same classes — on the fixed test set W11 moved:
Umar -0.060, Twain -0.030, Muhammad Ali -0.026, Nietzsche -0.013 F1.
The README's recorded next step was a combined rebalance across the
classes that trade errors, instead of a third single-class addition.

Design (one combined intervention, declared before the run):

- The W4 held-out test set is held fixed (80/20, random_state=42,
  stratified; 319 quotes) and is never trained on by either model.
- The challenger trains on the W4 training side (1,276 quotes) plus:
  1. The SAME capped Franklin sample as W11 (150 Autobiography
     sentences, Gutenberg #20203, random_state=42, leak-guarded
     against the W4 dataset) — held identical so the only new
     variable vs W11 is the counterbalance.
  2. A counterbalance oversample: for each of the four classes that
     lost F1 in W11 (Umar ibn Al-Khattab, Mark Twain, Muhammad Ali,
     Friedrich Nietzsche), a deterministic 50% sample
     (random_state=42, ceil(n/2) rows) of that class's TRAINING-side
     rows is duplicated once. No test rows are ever duplicated, and
     no new external data is introduced for these classes.
- Hyperparameters are the W4 winner, held constant (char_wb (3,5),
  50k features, C=0.5, class_weight="balanced") — no re-tuning, and
  this script is run once: the result is reported as-is.
- Promotion follows the W6 rule: beat serving v2.0.0 on BOTH test
  accuracy and test F1-macro on the fixed test set. This script only
  evaluates; it never swaps the serving artifact.

Outputs: models/rebalance_w12.json and
models/rebalanced_classifier_w12.joblib (challenger, promoted or not).

Usage:
    python src/rebalance_retrain_w12.py
"""

import json
import math
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.2
CAP = 150
OVERSAMPLE_FRACTION = 0.5
# Classes that lost F1 in W11 when Franklin-only data was added
# (models/targeted_w11.json, serving -> challenger per-class F1).
LOSER_CLASSES = [
    "Umar ibn Al-Khattāb (R.A)",
    "Mark Twain",
    "Muhammad Ali",
    "Friedrich Nietzsche",
]
SERVING_MODEL = Path("models/quote_author_classifier.joblib")
W4_DATA = Path("data/processed/quotes_processed.csv")
NEW_RAW = Path("data/raw/quotes_franklin_autobiography_raw.json")


def clean_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().strip("“”\"'")).lower()


def build_challenger() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", analyzer="char_wb",
                                  ngram_range=(3, 5), max_features=50000)),
        ("clf", LogisticRegression(C=0.5, max_iter=2000,
                                   random_state=RANDOM_STATE, class_weight="balanced")),
    ])


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    return {
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
        "per_class": {
            label: {
                "precision": round(float(m["precision"]), 4),
                "recall": round(float(m["recall"]), 4),
                "f1": round(float(m["f1-score"]), 4),
                "support": int(m["support"]),
            }
            for label, m in report.items() if label in set(y_test)
        },
    }


def main() -> None:
    df = pd.read_csv(W4_DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=df["label"])
    print(f"W4 split: train {len(X_train)} | fixed test {len(X_test)}")
    train_df = pd.DataFrame({"text": X_train.values, "label": y_train.values})

    # 1. Same Franklin sample as W11 (identical seed and leak guard).
    existing_keys = {clean_key(t) for t in df["text"]}
    raw_new = json.loads(NEW_RAW.read_text(encoding="utf-8"))
    pool = [r["text"] for r in raw_new if clean_key(r["text"]) not in existing_keys]
    sampled = pd.Series(pool).sample(n=min(CAP, len(pool)), random_state=RANDOM_STATE).tolist()
    print(f"Franklin Autobiography: pool net-new {len(pool)} | sampled {len(sampled)} (same as W11)")

    # 2. Counterbalance: duplicate a deterministic 50% of each loser
    #    class's training-side rows (never test rows).
    dup_frames = []
    oversample_counts = {}
    for label in LOSER_CLASSES:
        rows = train_df[train_df["label"] == label]
        n_dup = math.ceil(len(rows) * OVERSAMPLE_FRACTION)
        dup = rows.sample(n=n_dup, random_state=RANDOM_STATE)
        dup_frames.append(dup)
        oversample_counts[label] = {"n_train_before": int(len(rows)), "n_duplicated": int(n_dup)}
        print(f"oversample {label}: {len(rows)} train rows -> +{n_dup} duplicates")

    franklin_df = pd.DataFrame({"text": sampled, "label": ["Benjamin Franklin"] * len(sampled)})
    challenger_df = pd.concat([train_df, franklin_df, *dup_frames], ignore_index=True)
    X_tr, y_tr = challenger_df["text"], challenger_df["label"]
    print(f"challenger train: {len(X_tr)} (Franklin: {(y_tr == 'Benjamin Franklin').sum()})")

    serving = joblib.load(SERVING_MODEL)
    serving_eval = evaluate(serving, X_test, y_test)
    challenger = build_challenger()
    challenger.fit(X_tr, y_tr)
    challenger_eval = evaluate(challenger, X_test, y_test)
    print(f"serving:    acc {serving_eval['test_accuracy']:.4f} f1 {serving_eval['test_f1_macro']:.4f} Franklin F1 {serving_eval['per_class']['Benjamin Franklin']['f1']:.4f}")
    print(f"challenger: acc {challenger_eval['test_accuracy']:.4f} f1 {challenger_eval['test_f1_macro']:.4f} Franklin F1 {challenger_eval['per_class']['Benjamin Franklin']['f1']:.4f}")
    for label in LOSER_CLASSES:
        print(f"  {label}: F1 {serving_eval['per_class'][label]['f1']:.4f} -> {challenger_eval['per_class'][label]['f1']:.4f}")

    promotable = (challenger_eval["test_accuracy"] > serving_eval["test_accuracy"]
                  and challenger_eval["test_f1_macro"] > serving_eval["test_f1_macro"])
    results = {
        "week": "W12",
        "experiment": "Combined rebalance: same capped Franklin Autobiography sample as W11 (150, train side only) PLUS a deterministic 50% oversample (duplication) of the training-side rows of the four classes that lost F1 in W11 (Umar, Twain, Muhammad Ali, Nietzsche). W4 test set held fixed; W4 hyperparameters held constant; run once, reported as-is.",
        "n_w4_train": int(len(X_train)), "n_fixed_test": int(len(X_test)),
        "n_franklin_sampled": int(len(sampled)), "franklin_cap": CAP,
        "oversample_fraction": OVERSAMPLE_FRACTION,
        "oversample_counts": oversample_counts,
        "n_challenger_train": int(len(X_tr)),
        "hyperparameters": {"analyzer": "char_wb", "ngram_range": [3, 5], "max_features": 50000, "C": 0.5, "class_weight": "balanced"},
        "serving_v2_0_0": serving_eval, "challenger": challenger_eval,
        "delta_accuracy": round(challenger_eval["test_accuracy"] - serving_eval["test_accuracy"], 4),
        "delta_f1_macro": round(challenger_eval["test_f1_macro"] - serving_eval["test_f1_macro"], 4),
        "delta_franklin_f1": round(challenger_eval["per_class"]["Benjamin Franklin"]["f1"] - serving_eval["per_class"]["Benjamin Franklin"]["f1"], 4),
        "promotion_rule": "W6: promote only if challenger beats serving on BOTH test accuracy and test F1-macro (fixed test set).",
        "promotable": bool(promotable),
    }
    Path("models/rebalance_w12.json").write_text(json.dumps(results, indent=2))
    joblib.dump(challenger, "models/rebalanced_classifier_w12.joblib")
    print(f"promotable under W6 rule: {promotable}")
    print("saved -> models/rebalance_w12.json, models/rebalanced_classifier_w12.joblib")


if __name__ == "__main__":
    main()
