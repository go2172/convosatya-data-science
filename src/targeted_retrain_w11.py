"""
Stage 14 (W11) — Genre-matched Franklin challenger (Autobiography).

Design (same paired, leak-free recipe as W9, one changed variable):

- The W4 held-out test set is held fixed (80/20, random_state=42,
  stratified; 319 quotes) and is never trained on by either model.
- The challenger trains on the W4 training side (1,276 quotes) plus a
  SMALL, capped sample of genre-matched Franklin prose: sentences
  from the *Autobiography* (src/scrape_franklin_autobiography.py,
  Gutenberg #20203). Any sampled record whose cleaned text already
  appears anywhere in the W4 processed dataset is excluded first
  (leak guard), then the sample is drawn deterministically
  (random_state=42) and capped at CAP records — vs W9's 580 Almanack
  proverbs added uncapped.
- Hyperparameters are the W4 winner, held constant (char_wb (3,5),
  50k features, C=0.5, class_weight="balanced") — no re-tuning.
- Promotion follows the W6 rule: beat serving v2.0.0 on BOTH test
  accuracy and test F1-macro on the fixed test set. This script only
  evaluates; it never swaps the serving artifact.

Outputs: models/targeted_w11.json and
models/targeted_classifier_w11.joblib (challenger, promoted or not).

Usage:
    python src/targeted_retrain_w11.py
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
CAP = 150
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

    existing_keys = {clean_key(t) for t in df["text"]}
    raw_new = json.loads(NEW_RAW.read_text(encoding="utf-8"))
    pool = [r["text"] for r in raw_new if clean_key(r["text"]) not in existing_keys]
    print(f"Autobiography pool: raw {len(raw_new)} | net-new {len(pool)}")

    sampled = pd.Series(pool).sample(n=min(CAP, len(pool)), random_state=RANDOM_STATE).tolist()
    print(f"sampled (cap {CAP}, random_state={RANDOM_STATE}): {len(sampled)}")
    import statistics
    med = statistics.median([len(s) for s in sampled]) if sampled else 0

    X_tr = pd.concat([X_train, pd.Series(sampled)], ignore_index=True)
    y_tr = pd.concat([y_train, pd.Series(["Benjamin Franklin"] * len(sampled))], ignore_index=True)
    print(f"challenger train: {len(X_tr)} (Franklin: {(y_tr == 'Benjamin Franklin').sum()})")

    serving = joblib.load(SERVING_MODEL)
    serving_eval = evaluate(serving, X_test, y_test)
    challenger = build_challenger()
    challenger.fit(X_tr, y_tr)
    challenger_eval = evaluate(challenger, X_test, y_test)
    print(f"serving:    acc {serving_eval['test_accuracy']:.4f} f1 {serving_eval['test_f1_macro']:.4f} Franklin F1 {serving_eval['per_class']['Benjamin Franklin']['f1']:.4f}")
    print(f"challenger: acc {challenger_eval['test_accuracy']:.4f} f1 {challenger_eval['test_f1_macro']:.4f} Franklin F1 {challenger_eval['per_class']['Benjamin Franklin']['f1']:.4f}")

    promotable = (challenger_eval["test_accuracy"] > serving_eval["test_accuracy"]
                  and challenger_eval["test_f1_macro"] > serving_eval["test_f1_macro"])
    results = {
        "week": "W11",
        "experiment": "Genre-matched Franklin data (Autobiography sentences, Gutenberg #20203), capped small sample added to training side only; W4 test set held fixed; W4 hyperparameters held constant.",
        "n_w4_train": int(len(X_train)), "n_fixed_test": int(len(X_test)),
        "n_new_raw_pool": int(len(raw_new)), "n_new_net_pool": int(len(pool)),
        "cap": CAP, "n_sampled": int(len(sampled)),
        "sampled_median_chars": med,
        "n_challenger_train": int(len(X_tr)),
        "hyperparameters": {"analyzer": "char_wb", "ngram_range": [3, 5], "max_features": 50000, "C": 0.5, "class_weight": "balanced"},
        "serving_v2_0_0": serving_eval, "challenger": challenger_eval,
        "delta_accuracy": round(challenger_eval["test_accuracy"] - serving_eval["test_accuracy"], 4),
        "delta_f1_macro": round(challenger_eval["test_f1_macro"] - serving_eval["test_f1_macro"], 4),
        "delta_franklin_f1": round(challenger_eval["per_class"]["Benjamin Franklin"]["f1"] - serving_eval["per_class"]["Benjamin Franklin"]["f1"], 4),
        "promotion_rule": "W6: promote only if challenger beats serving on BOTH test accuracy and test F1-macro (fixed test set).",
        "promotable": bool(promotable),
    }
    Path("models/targeted_w11.json").write_text(json.dumps(results, indent=2))
    joblib.dump(challenger, "models/targeted_classifier_w11.joblib")
    print(f"promotable under W6 rule: {promotable}")
    print("saved -> models/targeted_w11.json, models/targeted_classifier_w11.joblib")


if __name__ == "__main__":
    main()
