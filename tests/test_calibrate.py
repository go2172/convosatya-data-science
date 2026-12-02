"""W8 tests — calibration artifact + recorded metrics.

Light checks only (the full calibration fit takes ~15 s and lives in
src/calibrate.py): the committed calibrated artifact must load, expose
the same 10 labels as the serving model, and produce valid probability
rows; the committed metrics JSON must be internally consistent and show
the calibrated model beating the serving model on ECE / log-loss (the
point of the experiment) while the serving model's accuracy stays the
headline number in models/metrics.json.

Run: .venv/bin/python tests/test_calibrate.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}: {name} {detail}")
    if not cond:
        FAILURES.append(name)


def main() -> int:
    metrics_path = BASE_DIR / "models" / "calibration_w8.json"
    check("calibration metrics exist", metrics_path.exists())
    data = json.loads(metrics_path.read_text())
    uncal, cal = data["uncalibrated"], data["calibrated"]

    check("split sizes match W4", data["n_train"] == 1276 and data["n_test"] == 319,
          f"({data['n_train']}/{data['n_test']})")
    check("calibration improves ECE", cal["ece_10bin"] < uncal["ece_10bin"],
          f"({cal['ece_10bin']} < {uncal['ece_10bin']})")
    check("calibration improves log-loss", cal["log_loss"] < uncal["log_loss"],
          f"({cal['log_loss']} < {uncal['log_loss']})")
    check("calibration improves Brier", cal["brier_multiclass"] < uncal["brier_multiclass"])
    check("deltas are consistent",
          abs(data["delta"]["ece_10bin"] - round(cal["ece_10bin"] - uncal["ece_10bin"], 4)) < 1e-9)
    check("ONNX blocker documented", data["onnx_export_attempt"]["result"] == "blocked")

    serving = joblib.load(BASE_DIR / "models" / "quote_author_classifier.joblib")
    calibrated = joblib.load(BASE_DIR / "models" / "calibrated_classifier.joblib")
    check("calibrated labels match serving", list(calibrated.classes_) == list(serving.classes_))

    texts = [
        "It is never too late to be what you might have been.",
        "The only true wisdom is in knowing you know nothing.",
        "Imagination is more important than knowledge.",
    ]
    proba = calibrated.predict_proba(texts)
    check("proba shape", proba.shape == (3, 10), f"({proba.shape})")
    check("proba rows sum to 1", bool(np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)))
    preds = calibrated.predict(texts)
    check("predictions are valid labels", all(p in serving.classes_ for p in preds),
          f"({list(preds)})")

    total = 11
    print(f"\n{total - len(FAILURES)}/{total} checks passed" if not FAILURES else f"\nFAILURES: {FAILURES}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
