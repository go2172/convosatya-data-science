"""Tests for the W7 drift / monitoring CLI (src/drift.py).

Runs the REAL CLI against the REAL serving model and checks:
  1. The in-distribution sample (data/sample_quotes.csv, drawn from the
     processed dataset) reports a lower OOV rate than the shifted batch.
  2. The shifted batch (data/shifted_quotes.csv — real DummyJSON quotes
     by authors OUTSIDE the 10 training classes) is flagged with a
     worse-or-equal overall verdict than the in-distribution sample.
  3. The JSON report carries all four signals and both distributions.
  4. Bad input (CSV without a 'text' column) fails with non-zero exit.

Execute from the repo root with the project venv active:

    .venv/bin/python tests/test_drift.py

Exit code 0 = all checks passed.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "src" / "drift.py"
PY = sys.executable


def run_cli(inp: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY, str(CLI), str(inp), "--out", str(out)],
        capture_output=True, text=True, cwd=ROOT,
    )


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str = ""):
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        in_out, shift_out = tmp / "in.json", tmp / "shift.json"

        r1 = run_cli(ROOT / "data" / "sample_quotes.csv", in_out)
        check("in-distribution run exits 0", r1.returncode == 0, r1.stderr.strip()[:200])
        r2 = run_cli(ROOT / "data" / "shifted_quotes.csv", shift_out)
        check("shifted run exits 0", r2.returncode == 0, r2.stderr.strip()[:200])
        if failures:
            print(f"\n{len(failures)} check(s) failed")
            return 1

        rep_in = json.loads(in_out.read_text())
        rep_shift = json.loads(shift_out.read_text())

        check("report has all four signals",
              set(rep_in["signals"]) == {"word_count_psi", "oov_rate", "confidence_psi", "predicted_label_psi"})
        check("report has 10 predicted labels",
              len(rep_in["predicted_label_distribution"]) == 10)
        check("shifted OOV rate > in-distribution OOV rate",
              rep_shift["signals"]["oov_rate"]["value"] > rep_in["signals"]["oov_rate"]["value"],
              f"(in={rep_in['signals']['oov_rate']['value']}, shifted={rep_shift['signals']['oov_rate']['value']})")
        sev = {"stable": 0, "moderate": 1, "significant": 2}
        check("shifted verdict >= in-distribution verdict",
              sev[rep_shift["verdict"]] >= sev[rep_in["verdict"]],
              f"(in={rep_in['verdict']}, shifted={rep_shift['verdict']})")

        bad = tmp / "bad.csv"
        bad.write_text("quote,writer\nhello,world\n")
        r3 = run_cli(bad, tmp / "bad.json")
        check("CSV without 'text' column fails non-zero", r3.returncode != 0)

    if failures:
        print(f"\n{len(failures)} check(s) failed")
        return 1
    print("\nAll drift CLI checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
