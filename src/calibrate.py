"""Stage 11 (W8) — Confidence calibration experiment.

Week 5 found the serving model's confidence carries signal (mean top-1
probability 0.176 on correct predictions vs 0.146 on errors) but is too
weakly scaled for threshold routing. This week tests whether probability
calibration fixes that, honestly, on the exact W4 held-out split
(80/20, random_state=42, stratified):

  * Uncalibrated: the serving v2.0.0 pipeline as-is.
  * Calibrated: the same tuned pipeline retrained on the training split
    and wrapped in CalibratedClassifierCV (sigmoid / Platt scaling,
    cv=5, fitted on the training split only — the test split is never
    seen during calibration).

Metrics on the held-out test split for both: accuracy, F1-macro,
log-loss, multiclass Brier score, and Expected Calibration Error (ECE,
10 equal-width confidence bins). Also reports accuracy/coverage at
confidence thresholds for the calibrated model, so the W5 threshold
table can be compared like-for-like.

Outputs:
  * models/calibration_w8.json — all numbers above
  * models/calibrated_classifier.joblib — the calibrated model artifact
    (a challenger; it is NOT wired into src/serve.py unless the README
    decision says so)
  * reports/calibration_w8.md — human-readable report

Usage:
    .venv/bin/python src/calibrate.py
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
N_BINS = 10

BASE_DIR = Path(__file__).resolve().parent.parent


def build_tuned_pipeline() -> Pipeline:
    """The W4 tuned hyperparameters (models/metrics.json), unfitted."""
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
                    C=0.5,
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def expected_calibration_error(y_true, proba, labels) -> float:
    """ECE over equal-width bins of top-1 confidence."""
    conf = proba.max(axis=1)
    pred_idx = proba.argmax(axis=1)
    true_idx = np.array([labels.index(y) for y in y_true])
    correct = (pred_idx == true_idx).astype(float)
    ece = 0.0
    n = len(y_true)
    for lo in np.linspace(0.0, 1.0, N_BINS + 1)[:-1]:
        hi = lo + 1.0 / N_BINS
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def brier_multiclass(y_true, proba, labels) -> float:
    true_idx = np.array([labels.index(y) for y in y_true])
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(len(y_true)), true_idx] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def evaluate(name, proba, y_test, labels) -> dict:
    preds_idx = proba.argmax(axis=1)
    preds = [labels[i] for i in preds_idx]
    out = {
        "model": name,
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
        "log_loss": round(float(log_loss(y_test, proba, labels=labels)), 4),
        "brier_multiclass": round(brier_multiclass(list(y_test), proba, labels), 4),
        "ece_10bin": round(expected_calibration_error(list(y_test), proba, labels), 4),
        "mean_confidence_correct": round(
            float(proba.max(axis=1)[np.array(preds) == np.array(y_test)].mean()), 4
        ),
        "mean_confidence_wrong": round(
            float(proba.max(axis=1)[np.array(preds) != np.array(y_test)].mean()), 4
        ),
    }
    thresholds = []
    conf = proba.max(axis=1)
    correct = (np.array(preds) == np.array(y_test)).astype(float)
    for t in THRESHOLDS:
        mask = conf >= t
        thresholds.append(
            {
                "threshold": t,
                "coverage": round(float(mask.mean()), 4),
                "accuracy_on_kept": round(float(correct[mask].mean()), 4) if mask.sum() else None,
                "n_kept": int(mask.sum()),
            }
        )
    out["thresholds"] = thresholds
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="W8 confidence calibration experiment")
    parser.add_argument("--inp", default=str(BASE_DIR / "data/processed/quotes_processed.csv"))
    parser.add_argument("--model", default=str(BASE_DIR / "models/quote_author_classifier.joblib"))
    parser.add_argument("--out", default=str(BASE_DIR / "models/calibration_w8.json"))
    parser.add_argument("--artifact", default=str(BASE_DIR / "models/calibrated_classifier.joblib"))
    parser.add_argument("--report", default=str(BASE_DIR / "reports/calibration_w8.md"))
    args = parser.parse_args()

    df = pd.read_csv(args.inp)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"],
    )

    serving = joblib.load(args.model)
    labels = list(serving.classes_)
    t0 = time.time()
    proba_uncal = serving.predict_proba(X_test)
    uncal = evaluate("v2.0.0 serving (uncalibrated)", proba_uncal, y_test, labels)

    t1 = time.time()
    calibrated = CalibratedClassifierCV(build_tuned_pipeline(), method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)
    fit_seconds = time.time() - t1
    proba_cal = calibrated.predict_proba(X_test)
    cal = evaluate("calibrated challenger (sigmoid, cv=5)", proba_cal, y_test, labels)

    joblib.dump(calibrated, args.artifact)

    result = {
        "week": "W8",
        "experiment": "confidence calibration (Platt/sigmoid) vs serving model",
        "split": "80/20 stratified, random_state=42 (same as W4/W5)",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "calibration_fit_seconds": round(fit_seconds, 2),
        "total_seconds": round(time.time() - t0, 2),
        "uncalibrated": uncal,
        "calibrated": cal,
        "delta": {
            "accuracy": round(cal["test_accuracy"] - uncal["test_accuracy"], 4),
            "f1_macro": round(cal["test_f1_macro"] - uncal["test_f1_macro"], 4),
            "log_loss": round(cal["log_loss"] - uncal["log_loss"], 4),
            "brier_multiclass": round(cal["brier_multiclass"] - uncal["brier_multiclass"], 4),
            "ece_10bin": round(cal["ece_10bin"] - uncal["ece_10bin"], 4),
        },
        "onnx_export_attempt": {
            "tool": "skl2onnx 1.20.0 / onnxruntime 1.32.0",
            "result": "blocked",
            "reason": "skl2onnx does not support the serving vectorizer: "
                      "NotImplementedError — CountVectorizer/TfidfVectorizer "
                      "conversion only supports tokenizer='word'; the serving "
                      "model uses analyzer='char_wb'. Full-pipeline ONNX export "
                      "is therefore not possible with skl2onnx without changing "
                      "the model itself. No partial/fake export was committed.",
        },
    }
    Path(args.out).write_text(json.dumps(result, indent=2))

    lines = [
        "# Week 8 — Confidence calibration report",
        "",
        f"Split: {result['n_train']} train / {result['n_test']} test "
        "(80/20, random_state=42, stratified — same as W4/W5). Calibration "
        "fitted on the training split only (CalibratedClassifierCV, sigmoid, "
        f"cv=5, {fit_seconds:.1f}s). Test split never seen during calibration.",
        "",
        "| Model | Accuracy | F1-macro | Log-loss | Brier | ECE |",
        "|---|---|---|---|---|---|",
        f"| Serving v2.0.0 (uncalibrated) | {uncal['test_accuracy']:.4f} | {uncal['test_f1_macro']:.4f} | {uncal['log_loss']:.4f} | {uncal['brier_multiclass']:.4f} | {uncal['ece_10bin']:.4f} |",
        f"| Calibrated challenger | {cal['test_accuracy']:.4f} | {cal['test_f1_macro']:.4f} | {cal['log_loss']:.4f} | {cal['brier_multiclass']:.4f} | {cal['ece_10bin']:.4f} |",
        "",
        "Threshold trade-off (calibrated): coverage / accuracy-on-kept —",
        "",
    ]
    for row in cal["thresholds"]:
        lines.append(f"- ≥{row['threshold']:.1f}: coverage {row['coverage']:.2%}, "
                     f"accuracy {row['accuracy_on_kept']}, n={row['n_kept']}")
    lines += [
        "",
        "Full numbers: `models/calibration_w8.json`.",
        "",
        "ONNX export was also attempted this week and is blocked: skl2onnx "
        "cannot convert a char_wb TF-IDF vectorizer (only word tokenizers are "
        "supported). No partial export was committed; see the JSON for the "
        "exact error.",
        "",
    ]
    Path(args.report).write_text("\n".join(lines))

    print(json.dumps(result["delta"], indent=2))
    print(f"uncalibrated: acc={uncal['test_accuracy']} ece={uncal['ece_10bin']} logloss={uncal['log_loss']}")
    print(f"calibrated:   acc={cal['test_accuracy']} ece={cal['ece_10bin']} logloss={cal['log_loss']}")
    print(f"wrote {args.out}, {args.artifact}, {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
