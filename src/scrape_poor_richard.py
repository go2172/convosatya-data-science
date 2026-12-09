"""
Stage 1d — Targeted data expansion (W9, weak-class Franklin).

W5's error analysis found Benjamin Franklin the weakest class by far
(F1 0.12 on the W4 test set), and W4's Wikiquote pass added only +39
Franklin records because his main Wikiquote page is mostly long
letters/passages over the 400-char quote cap. This stage pulls the one
large, cleanly-attributed Franklin corpus Wikiquote hosts separately:
"Poor Richard's Almanack" (1733-1758), the almanac Franklin published
under his pseudonym Richard Saunders. Every saying on that page was
printed by Franklin in the Almanack, so the training label is the
existing "Benjamin Franklin" label.

Page structure differs from the author pages in scrape_wikiquote.py:
there is no "Quotes" section — the content *is* the year sections
(==1733== ... ==1758==). Collection therefore runs from the first year
heading until the first non-year level-2 heading ("See also" /
"External links" / etc.). Top-level bullets only: "**" nested bullets
are cross-references to other authors (e.g. "See Molière ..."), not
Almanack sayings, and are skipped. Lines starting with ":" are the
continuation of the previous bullet in wikitext and are joined onto
it, so multi-line sayings are not truncated. Same cleaning and
20-400 char quote window as scrape_wikiquote.py.

Abu Bakr / Umar note (W9 probe, 2026-12-09): their Wikiquote pages
hold 2 and 12 top-level bullets in total and no alternate-spelling
pages exist ("Abu Bakr al-Siddiq", "Umar ibn al-Khattab",
"Omar ibn al-Khattab", "Caliph Umar" all return missingtitle), so no
comparable targeted source was found for them this week — documented
in reports/targeted_data_w9.md, not worked around with disputed or
misattributed material.

Usage:
    python src/scrape_poor_richard.py [--out data/raw/quotes_poor_richard_raw.json]
"""

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import requests

try:  # works as `python -m src.scrape_poor_richard` from the repo root
    from src.scrape_wikiquote import clean_text
except ModuleNotFoundError:  # works as `python src/scrape_poor_richard.py`
    from scrape_wikiquote import clean_text

API_URL = "https://en.wikiquote.org/w/api.php"
HEADERS = {"User-Agent": "convosatya-data-science/1.0 (data collection bot)"}
PAGE = "Poor Richard's Almanack"
LABEL = "Benjamin Franklin"
MIN_LEN = 20
MAX_LEN = 400

HEADING_RE = re.compile(r"^(={2,})\s*(.+?)\s*\1\s*$")
YEAR_RE = re.compile(r"^\d{4}$")


def quotes_for_page(page: str = PAGE) -> list[str]:
    resp = requests.get(
        API_URL,
        params={
            "action": "parse", "format": "json", "formatversion": 2,
            "redirects": 1, "page": page, "prop": "wikitext",
        },
        headers=HEADERS, timeout=60,
    )
    resp.raise_for_status()
    wikitext = resp.json()["parse"]["wikitext"]

    raw_quotes: list[str] = []
    in_years = False
    current: str | None = None

    def flush() -> None:
        nonlocal current
        if current:
            quote = clean_text(current)
            if MIN_LEN <= len(quote) <= MAX_LEN and "http" not in quote:
                raw_quotes.append(quote)
        current = None

    for line in wikitext.splitlines():
        heading = HEADING_RE.match(line)
        if heading and len(heading.group(1)) == 2:
            title = re.sub(r"<[^>]+>", "", heading.group(2)).strip()
            if YEAR_RE.match(title):
                flush()
                in_years = True
            elif in_years:
                break
            continue
        if not in_years:
            continue
        if line.startswith("* ") and not line.startswith("**"):
            flush()
            current = line[2:]
        elif line.startswith(":") and current is not None:
            # Wikitext continuation of the previous bullet.
            current += " " + line.lstrip(": ")
        # "**" cross-references and anything else: ignored.
    flush()
    # De-duplicate within this source, preserving order.
    return list(dict.fromkeys(raw_quotes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Poor Richard's Almanack (Franklin)")
    parser.add_argument("--out", default="data/raw/quotes_poor_richard_raw.json")
    args = parser.parse_args()

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    quotes = quotes_for_page()
    print(f"{PAGE}: {len(quotes)} quotes")
    records = [
        {
            "text": quote,
            "author": LABEL,
            "tags": [],
            "label": LABEL,  # authorship attribution task
            "source_url": f"https://en.wikiquote.org/wiki/{PAGE.replace(' ', '_')}",
            "scraped_at": now,
        }
        for quote in quotes
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"saved {len(records)} raw records -> {out_path}")


if __name__ == "__main__":
    main()
