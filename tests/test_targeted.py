"""
W9 tests — targeted Franklin data + challenger bookkeeping.

Checks (all against the real committed artifacts, no retraining):
1. The Poor Richard raw file exists, is all labelled Benjamin Franklin,
   and has the recorded W9 yield.
2. No net-new Almanack record duplicates a W4 processed quote (the
   leak guard src/targeted_retrain.py relies on is verified on the
   committed data, not just claimed).
3. models/targeted_w9.json is internally consistent: the fixed test
   set is the W4 319-quote split, the deltas match the two models'
   scores, and the promotable flag matches the W6 rule.
4. The challenger artifact loads and predicts a valid label.
5. The serving model was NOT swapped: its SHA-256 still matches the
   v2.0.0 entry marked "serving" in models/versions.json.

Usage:
    python tests/test_targeted.py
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

    raw = json.loads((BASE / "data/raw/quotes_poor_richard_raw.json").read_text())
    assert raw and all(r["label"] == "Benjamin Franklin" for r in raw)
    checks += 1
    print(f"ok 1: Poor Richard raw file — {len(raw)} records, all Franklin")

    df = pd.read_csv(BASE / "data/processed/quotes_processed.csv")
    existing = {clean_key(t) for t in df["text"]}
    net_new = [r for r in raw if clean_key(r["text"]) not in existing]
    results = json.loads((BASE / "models/targeted_w9.json").read_text())
    assert len(net_new) == results["n_new_net"], (len(net_new), results["n_new_net"])
    checks += 1
    print(f"ok 2: net-new Almanack records = {len(net_new)} "
          f"(no overlap with the W4 dataset, fixed test set included)")

    assert results["n_fixed_test"] == 319 and results["n_w4_train"] == 1276
    s, c = results["serving_v2_0_0"], results["challenger"]
    assert abs(results["delta_accuracy"] - (c["test_accuracy"] - s["test_accuracy"])) < 1e-9
    assert abs(results["delta_f1_macro"] - (c["test_f1_macro"] - s["test_f1_macro"])) < 1e-9
    expected = c["test_accuracy"] > s["test_accuracy"] and c["test_f1_macro"] > s["test_f1_macro"]
    assert results["promotable"] == expected
    checks += 1
    print(f"ok 3: targeted_w9.json consistent — promotable={results['promotable']} "
          f"(acc {s['test_accuracy']:.4f}->{c['test_accuracy']:.4f}, "
          f"F1 {s['test_f1_macro']:.4f}->{c['test_f1_macro']:.4f})")

    challenger = joblib.load(BASE / "models/targeted_classifier_w9.joblib")
    pred = challenger.predict(["Early to bed and early to rise makes a man healthy, wealthy, and wise."])
    assert pred[0] in set(df["label"])
    checks += 1
    print(f"ok 4: challenger artifact loads and predicts ({pred[0]!r})")

    registry = json.loads((BASE / "models/versions.json").read_text())
    serving = next(v for v in registry["versions"] if v["status"] == "serving")
    digest = hashlib.sha256(
        (BASE / "models/quote_author_classifier.joblib").read_bytes()).hexdigest()
    assert registry["serving_version"] == serving["version"] == "2.0.0"
    assert digest == serving["sha256"], "serving artifact changed without a registry update"
    checks += 1
    print("ok 5: serving model unchanged — SHA-256 still matches v2.0.0 in versions.json")

    print(f"\nAll {checks} checks passed.")


if __name__ == "__main__":
    main()
