"""Tests for the W6 batch inference CLI (src/batch_predict.py).

Runs the REAL CLI against the REAL serving model and checks:
  1. CSV input -> output CSV with the expected columns and model_version 2.0.0
  2. .txt input (one quote per line) works the same
  3. Batch predictions agree exactly with the FastAPI service (same model)
  4. --threshold flags low-confidence rows
  5. Bad input (CSV without a 'text' column) fails with a non-zero exit

Execute from the repo root with the project venv active:

    .venv/bin/python tests/test_batch_predict.py

Exit code 0 = all checks passed.
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from src.serve import app  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "src" / "batch_predict.py"
PY = sys.executable

SAMPLE_QUOTES = [
    "The heart has its reasons which reason knows nothing of.",
    "I have not failed. I've just found 10,000 ways that won't work.",
    "Be the change that you wish to see in the world.",
]


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY, str(CLI), *args], capture_output=True, text=True, cwd=ROOT
    )


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1. CSV input
        csv_in = tmp / "quotes.csv"
        with open(csv_in, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["text", "author"])
            w.writerow([SAMPLE_QUOTES[0], "Rumi"])
            w.writerow([SAMPLE_QUOTES[1], "Thomas Edison"])
            w.writerow([SAMPLE_QUOTES[2], "Mahatma Gandhi"])
        csv_out = tmp / "out.csv"
        r = run_cli(str(csv_in), "--out", str(csv_out), "--top-k", "3")
        assert r.returncode == 0, f"CLI failed: {r.stderr}"
        rows = read_csv(csv_out)
        assert len(rows) == 3, f"expected 3 rows, got {len(rows)}"
        for row in rows:
            assert row["model_version"] == "2.0.0", row["model_version"]
            assert row["model_sha256"].startswith("a46a53b1"), row["model_sha256"]
            assert row["predicted_author"], "empty prediction"
            assert 0.0 <= float(row["confidence"]) <= 1.0
            assert row["top_1_author"] == row["predicted_author"]
            assert row["author"], "author column should pass through"
        print(f"CSV batch ok: {len(rows)} rows, model_version={rows[0]['model_version']}")

        # 2. .txt input (blank lines skipped)
        txt_in = tmp / "quotes.txt"
        txt_in.write_text(
            SAMPLE_QUOTES[0] + "\n\n" + SAMPLE_QUOTES[1] + "\n", encoding="utf-8"
        )
        txt_out = tmp / "txt_out.csv"
        r = run_cli(str(txt_in), "--out", str(txt_out))
        assert r.returncode == 0, f"CLI failed on .txt: {r.stderr}"
        txt_rows = read_csv(txt_out)
        assert len(txt_rows) == 2, f"expected 2 rows, got {len(txt_rows)}"
        assert "blank" in r.stderr, "expected a blank-line warning on stderr"
        print(f".txt batch ok: {len(txt_rows)} rows (1 blank line skipped)")

        # 3. Agreement with the FastAPI service (same model, same texts)
        with TestClient(app) as client:
            resp = client.post("/predict", json={"texts": SAMPLE_QUOTES, "top_k": 3})
            assert resp.status_code == 200, resp.text
            api = resp.json()
        for row, api_pred in zip(rows[:3], api[:3]):
            assert row["predicted_author"] == api_pred["predicted_author"], (
                row,
                api_pred,
            )
            assert abs(float(row["confidence"]) - api_pred["confidence"]) < 1e-3
        # First two rows of the CSV run cover quotes 0 and 1; check quote 2 too.
        assert rows[2]["predicted_author"] == api[2]["predicted_author"]
        print("batch predictions agree exactly with the API on all 3 quotes")

        # 4. --threshold flags low-confidence rows
        thr_out = tmp / "thr.csv"
        r = run_cli(str(csv_in), "--out", str(thr_out), "--threshold", "0.99")
        assert r.returncode == 0, r.stderr
        thr_rows = read_csv(thr_out)
        assert all(row["low_confidence"] == "1" for row in thr_rows), thr_rows
        print("threshold flag ok: all 3 rows flagged below 0.99")

        # 5. Bad input: CSV without a 'text' column
        bad_in = tmp / "bad.csv"
        bad_in.write_text("quote,author\nhello,Someone\n", encoding="utf-8")
        r = run_cli(str(bad_in), "--out", str(tmp / "bad_out.csv"))
        assert r.returncode != 0, "CLI should fail without a 'text' column"
        assert "text" in r.stderr
        print("bad input ok: non-zero exit with a clear error")

        # 6. --version reports the registered version
        r = run_cli("--version")
        assert r.returncode == 0, r.stderr
        assert "2.0.0" in r.stdout, r.stdout
        print("--version ok: 2.0.0")

    print("ALL BATCH CLI TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
