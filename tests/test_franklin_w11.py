"""
W11 tests — genre-matched Franklin (Autobiography) data + challenger.

Checks (against the real committed artifacts, no retraining):
1. Raw pool exists, all labelled Benjamin Franklin, recorded yield.
2. Net-new pool count matches models/targeted_w11.json (leak guard).
3. targeted_w11.json is internally consistent; promotable flag
   matches the W6 rule; sampled count respects the cap.
4. Challenger artifact loads and predicts a valid label.
5. Serving model NOT swapped: SHA-256 matches v2.0.0 in versions.json.

Usage:
    python tests/test_franklin_w11.py
"""

import hashlib
import json
import re
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent.parent


def clean_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().strip("“”\"'")).lower()


def main() -> None:
    checks = 0
    raw = json.loads((BASE / "data/raw/quotes_franklin_autobiography_raw.json").read_text())
    assert raw and all(r["label"] == "Benjamin Franklin" for r in raw)
    results = json.loads((BASE / "models/targeted_w11.json").read_text())
    assert len(raw) == results["n_new_raw_pool"]
    checks += 1
    print(f"ok 1: Autobiography raw pool — {len(raw)} records, all Franklin")

    df = pd.read_csv(BASE / "data/processed/quotes_processed.csv")
    existing = {clean_key(t) for t in df["text"]}
    net_new = [r for r in raw if clean_key(r["text"]) not in existing]
    assert len(net_new) == results["n_new_net_pool"], (len(net_new), results["n_new_net_pool"])
    checks += 1
    print(f"ok 2: net-new pool = {len(net_new)} (no overlap with W4 dataset)")

    assert results["n_fixed_test"] == 319 and results["n_w4_train"] == 1276
    assert results["n_sampled"] <= results["cap"]
    s, c = results["serving_v2_0_0"], results["challenger"]
    assert abs(results["delta_accuracy"] - (c["test_accuracy"] - s["test_accuracy"])) < 1e-9
    assert abs(results["delta_f1_macro"] - (c["test_f1_macro"] - s["test_f1_macro"])) < 1e-9
    expected = c["test_accuracy"] > s["test_accuracy"] and c["test_f1_macro"] > s["test_f1_macro"]
    assert results["promotable"] == expected
    checks += 1
    print(f"ok 3: targeted_w11.json consistent — promotable={results['promotable']} "
          f"(acc {s['test_accuracy']:.4f}->{c['test_accuracy']:.4f}, F1 {s['test_f1_macro']:.4f}->{c['test_f1_macro']:.4f}, "
          f"Franklin F1 {s['per_class']['Benjamin Franklin']['f1']:.4f}->{c['per_class']['Benjamin Franklin']['f1']:.4f})")

    challenger = joblib.load(BASE / "models/targeted_classifier_w11.joblib")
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
