"""
Stage 12 (W9) — Targeted-data challenger for the weakest class (Franklin).

Design (chosen so the comparison against the serving model is paired
and leak-free):

- The W4 held-out test set is held fixed: the W4 processed dataset
  (1,595 quotes) is split with the exact recipe every version uses
  (80/20, random_state=42, stratified) and the 319-quote test side is
  never trained on by either model in this comparison.
- The challenger trains on the W4 *training* side (1,276 quotes) plus
  the net-new Poor Richard's Almanack records from
  src/scrape_poor_richard.py (W9). Any Almanack record whose cleaned
  text already appears anywhere in the W4 processed dataset is
  excluded, so nothing from the fixed test set can leak in through
  the new source.
- Hyperparameters are the W4 winner, held constant (char_wb (3,5),
  50k features, C=0.5, class_weight="balanced") — no re-tuning, so
  the only changed variable is the targeted Franklin data.
- Both the serving model (v2.0.0, loaded from
  models/quote_author_classifier.joblib) and the challenger are
  evaluated on the same fixed 319-quote test set. The promotion
  decision follows the W6 rule: the challenger is promotable only if
  it beats v2.0.0 on BOTH test accuracy and test F1-macro.

Outputs: models/targeted_w9.json (full paired comparison) and
models/targeted_classifier_w9.joblib (the challenger artifact,
whether or not it is promoted).

Usage:
    python src/targeted_retrain.py
"""

import json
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
SERVING_MODEL = Path("models/quote_author_classifier.joblib")
W4_DATA = Path("data/processed/quotes_processed.csv")
NEW_RAW = Path("data/raw/quotes_poor_richard_raw.json")


def clean_key(text: str) -> str:
    """Same normalisation key src/process.py effectively dedups on."""
    return re.sub(r"\s+", " ", text.strip().strip("“”\"'")).lower()


def build_challenger() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=50000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=0.5, max_iter=2000,
                    random_state=RANDOM_STATE, class_weight="balanced",
                ),
            ),
        ]
    )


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
            for label, m in report.items()
            if label in set(y_test)
        },
    }


def main() -> None:
    df = pd.read_csv(W4_DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=df["label"],
    )
    print(f"W4 split: train {len(X_train)} | fixed test {len(X_test)}")

    existing_keys = {clean_key(t) for t in df["text"]}
    raw_new = json.loads(NEW_RAW.read_text(encoding="utf-8"))
    new_texts = [
        r["text"] for r in raw_new if clean_key(r["text"]) not in existing_keys
    ]
    print(f"Poor Richard raw: {len(raw_new)} | net-new (no overlap with W4 data): {len(new_texts)}")

    X_tr = pd.concat([X_train, pd.Series(new_texts)], ignore_index=True)
    y_tr = pd.concat(
        [y_train, pd.Series(["Benjamin Franklin"] * len(new_texts))],
        ignore_index=True,
    )
    print(f"challenger train: {len(X_tr)} (Franklin: {(y_tr == 'Benjamin Franklin').sum()})")

    serving = joblib.load(SERVING_MODEL)
    serving_eval = evaluate(serving, X_test, y_test)
    print(f"serving v2.0.0 on fixed test: acc {serving_eval['test_accuracy']:.4f} "
          f"f1-macro {serving_eval['test_f1_macro']:.4f} "
          f"Franklin F1 {serving_eval['per_class']['Benjamin Franklin']['f1']:.4f}")

    challenger = build_challenger()
    challenger.fit(X_tr, y_tr)
    challenger_eval = evaluate(challenger, X_test, y_test)
    print(f"challenger on fixed test:   acc {challenger_eval['test_accuracy']:.4f} "
          f"f1-macro {challenger_eval['test_f1_macro']:.4f} "
          f"Franklin F1 {challenger_eval['per_class']['Benjamin Franklin']['f1']:.4f}")

    promotable = (
        challenger_eval["test_accuracy"] > serving_eval["test_accuracy"]
        and challenger_eval["test_f1_macro"] > serving_eval["test_f1_macro"]
    )
    results = {
        "week": "W9",
        "experiment": "Targeted Franklin data (Poor Richard's Almanack, Wikiquote) "
                      "added to the training side only; W4 test set held fixed; "
                      "W4 hyperparameters held constant.",
        "n_w4_train": int(len(X_train)),
        "n_fixed_test": int(len(X_test)),
        "n_new_raw": int(len(raw_new)),
        "n_new_net": int(len(new_texts)),
        "n_challenger_train": int(len(X_tr)),
        "hyperparameters": {
            "analyzer": "char_wb", "ngram_range": [3, 5],
            "max_features": 50000, "C": 0.5, "class_weight": "balanced",
        },
        "serving_v2_0_0": serving_eval,
        "challenger": challenger_eval,
        "delta_accuracy": round(
            challenger_eval["test_accuracy"] - serving_eval["test_accuracy"], 4),
        "delta_f1_macro": round(
            challenger_eval["test_f1_macro"] - serving_eval["test_f1_macro"], 4),
        "delta_franklin_f1": round(
            challenger_eval["per_class"]["Benjamin Franklin"]["f1"]
            - serving_eval["per_class"]["Benjamin Franklin"]["f1"], 4),
        "promotion_rule": "W6: promote only if challenger beats serving on "
                          "BOTH test accuracy and test F1-macro (fixed test set).",
        "promotable": bool(promotable),
    }
    Path("models/targeted_w9.json").write_text(json.dumps(results, indent=2))
    joblib.dump(challenger, "models/targeted_classifier_w9.joblib")
    print(f"promotable under W6 rule: {promotable}")
    print("saved -> models/targeted_w9.json, models/targeted_classifier_w9.joblib")


if __name__ == "__main__":
    main()
