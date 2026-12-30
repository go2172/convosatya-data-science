"""
W12 tests — combined rebalance challenger.

Checks (against the real committed artifacts, no retraining):
1. rebalance_w12.json records the declared design: same Franklin cap
   as W11, 50% oversample, counts sum to the challenger train size.
2. Oversample counts match the real W4 training-side class counts.
3. Metrics are internally consistent; promotable flag matches the
   W6 rule.
4. Challenger artifact loads and predicts a valid label.
5. Serving model NOT swapped: SHA-256 matches v2.0.0 in versions.json.

Usage:
    python tests/test_rebalance_w12.py
"""

import hashlib
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent.parent


def main() -> None:
    checks = 0
    results = json.loads((BASE / "models/rebalance_w12.json").read_text())
    assert results["n_fixed_test"] == 319 and results["n_w4_train"] == 1276
    assert results["n_franklin_sampled"] == results["franklin_cap"] == 150
    assert results["oversample_fraction"] == 0.5
    n_dup = sum(v["n_duplicated"] for v in results["oversample_counts"].values())
    assert results["n_challenger_train"] == 1276 + 150 + n_dup
    checks += 1
    print(f"ok 1: design recorded — 150 Franklin + {n_dup} duplicates = train {results['n_challenger_train']}")

    df = pd.read_csv(BASE / "data/processed/quotes_processed.csv")
    _, _, y_train, _ = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
    counts = y_train.value_counts().to_dict()
    for label, rec in results["oversample_counts"].items():
        assert rec["n_train_before"] == counts[label], (label, rec, counts[label])
        assert rec["n_duplicated"] == math.ceil(counts[label] * 0.5)
    checks += 1
    print(f"ok 2: oversample counts match real training-side counts for {len(counts)}-class split "
          f"({', '.join(results['oversample_counts'])})")

    s, c = results["serving_v2_0_0"], results["challenger"]
    assert abs(results["delta_accuracy"] - (c["test_accuracy"] - s["test_accuracy"])) < 1e-9
    assert abs(results["delta_f1_macro"] - (c["test_f1_macro"] - s["test_f1_macro"])) < 1e-9
    expected = c["test_accuracy"] > s["test_accuracy"] and c["test_f1_macro"] > s["test_f1_macro"]
    assert results["promotable"] == expected
    checks += 1
    print(f"ok 3: rebalance_w12.json consistent — promotable={results['promotable']} "
          f"(acc {s['test_accuracy']:.4f}->{c['test_accuracy']:.4f}, F1 {s['test_f1_macro']:.4f}->{c['test_f1_macro']:.4f}, "
          f"Franklin F1 {s['per_class']['Benjamin Franklin']['f1']:.4f}->{c['per_class']['Benjamin Franklin']['f1']:.4f})")

    challenger = joblib.load(BASE / "models/rebalanced_classifier_w12.joblib")
    pred = challenger.predict(["I have ever had pleasure in obtaining any little anecdotes of my ancestors."])
    assert pred[0] in set(df["label"])
    checks += 1
    print(f"ok 4: challenger artifact loads and predicts ({pred[0]!r})")

    registry = json.loads((BASE / "models/versions.json").read_text())
    serving = next(v for v in registry["versions"] if v["status"] == "serving")
    digest = hashlib.sha256((BASE / "models/quote_author_classifier.joblib").read_bytes()).hexdigest()
    assert registry["serving_version"] == serving["version"] == "2.0.0"
    assert digest == serving["sha256"]
    checks += 1
    print("ok 5: serving model unchanged — SHA-256 still matches v2.0.0")

    print(f"\nAll {checks} checks passed.")


if __name__ == "__main__":
    main()
