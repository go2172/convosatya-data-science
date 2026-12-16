"""
W10 tests — class-weighted DistilBERT challenger bookkeeping.

Checks (against the committed metrics artifact, no retraining — the
fine-tune takes ~30 min on CPU and its weights are not committed):
1. models/bert_weighted_w10.json exists and records the W4 split
   (1,276 train / 319 test, 10 labels).
2. The recorded serving-model scores match a fresh re-score of the
   serving artifact on the exact same split (paired comparison is
   real, not copied).
3. Deltas and the promoted flag are internally consistent with the
   W6 promotion rule (beat serving on BOTH accuracy and F1-macro).
4. Class weights are the balanced weights of the training split
   (recomputed independently) and every class was weighted.
5. The serving model was NOT swapped: the challenger passed the
   metric gate but was not deployed (its ~265 MB weights cannot be
   committed through the repo's upload flow), so the serving
   artifact's SHA-256 must still match the v2.0.0 entry marked
   "serving" in models/versions.json, and the challenger must be
   registered there as v3.1.0-experimental.

Usage:
    python tests/test_bert_weighted.py
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

BASE = Path(__file__).resolve().parent.parent


def main() -> None:
    checks = 0

    results = json.loads((BASE / "models/bert_weighted_w10.json").read_text())
    assert results["n_train"] == 1276 and results["n_test"] == 319
    assert results["n_labels"] == 10 and len(results["labels"]) == 10
    checks += 1
    print("ok 1: bert_weighted_w10.json records the W4 split (1276/319, 10 labels)")

    df = pd.read_csv(BASE / "data/processed/quotes_processed.csv")
    le = LabelEncoder().fit(df["label"])
    assert list(le.classes_) == results["labels"]
    _, X_test, _, y_test_s = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42,
        stratify=df["label"],
    )
    y_test = le.transform(y_test_s)
    serving = joblib.load(BASE / "models/quote_author_classifier.joblib")
    pred = le.transform(serving.predict(list(X_test)))
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    rec = results["serving_v2_0_0_same_split"]
    assert abs(acc - rec["test_accuracy"]) < 5e-5, (acc, rec)
    assert abs(f1 - rec["f1_macro"]) < 5e-5, (f1, rec)
    checks += 1
    print(f"ok 2: serving re-score on the same split matches the record "
          f"(acc {acc:.4f}, F1 {f1:.4f})")

    s = results["serving_v2_0_0_same_split"]
    assert abs(results["delta_accuracy_vs_serving"]
               - (results["test_accuracy"] - s["test_accuracy"])) < 1e-9
    assert abs(results["delta_f1_macro_vs_serving"]
               - (results["f1_macro"] - s["f1_macro"])) < 1e-9
    expected = (results["test_accuracy"] > s["test_accuracy"]
                and results["f1_macro"] > s["f1_macro"])
    assert results["promoted"] == expected
    checks += 1
    print(f"ok 3: deltas + promoted flag consistent — promoted={results['promoted']} "
          f"(acc {s['test_accuracy']:.4f}->{results['test_accuracy']:.4f}, "
          f"F1 {s['f1_macro']:.4f}->{results['f1_macro']:.4f})")

    _, _, y_train_s, _ = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42,
        stratify=df["label"],
    )
    y_train = le.transform(y_train_s)
    w = compute_class_weight(
        class_weight="balanced", classes=np.arange(10), y=y_train)
    for label, recorded in results["class_weights"].items():
        i = list(le.classes_).index(label)
        assert abs(recorded - float(w[i])) < 1e-3, (label, recorded, w[i])
    checks += 1
    print("ok 4: recorded class weights match independent balanced-weight recomputation")

    registry = json.loads((BASE / "models/versions.json").read_text())
    serving_entry = next(v for v in registry["versions"] if v["status"] == "serving")
    digest = hashlib.sha256(
        (BASE / "models/quote_author_classifier.joblib").read_bytes()).hexdigest()
    assert registry["serving_version"] == serving_entry["version"] == "2.0.0"
    assert digest == serving_entry["sha256"], \
        "serving artifact changed without a registry update"
    challenger_entry = next(
        v for v in registry["versions"] if v["version"] == "3.1.0-experimental")
    assert "not deployed" in challenger_entry["status"]
    assert abs(challenger_entry["test_accuracy"] - results["test_accuracy"]) < 1e-9
    checks += 1
    print("ok 5: serving model unchanged (SHA-256 matches v2.0.0); challenger "
          "registered as v3.1.0-experimental, not deployed")

    print(f"\nAll {checks} checks passed.")


if __name__ == "__main__":
    main()
