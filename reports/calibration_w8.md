# Week 8 — Confidence calibration report

Split: 1276 train / 319 test (80/20, random_state=42, stratified — same as W4/W5). Calibration fitted on the training split only (CalibratedClassifierCV, sigmoid, cv=5, 12.0s). Test split never seen during calibration.

| Model | Accuracy | F1-macro | Log-loss | Brier | ECE |
|---|---|---|---|---|---|
| Serving v2.0.0 (uncalibrated) | 0.5266 | 0.4595 | 1.9925 | 0.8211 | 0.3647 |
| Calibrated challenger | 0.5172 | 0.4105 | 1.5454 | 0.6570 | 0.1236 |

Threshold trade-off (calibrated): coverage / accuracy-on-kept —

- ≥0.0: coverage 100.00%, accuracy 0.5172, n=319
- ≥0.1: coverage 100.00%, accuracy 0.5172, n=319
- ≥0.2: coverage 95.61%, accuracy 0.5344, n=305
- ≥0.3: coverage 69.59%, accuracy 0.5991, n=222
- ≥0.4: coverage 44.83%, accuracy 0.6993, n=143
- ≥0.5: coverage 25.39%, accuracy 0.8025, n=81

Full numbers: `models/calibration_w8.json`.

ONNX export was also attempted this week and is blocked: skl2onnx cannot convert a char_wb TF-IDF vectorizer (only word tokenizers are supported). No partial export was committed; see the JSON for the exact error.
