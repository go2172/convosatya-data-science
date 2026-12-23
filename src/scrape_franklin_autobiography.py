"""
Stage 1e — Genre-matched targeted data (W11, weak-class Franklin).

W9's lesson was that Poor Richard's Almanack proverbs (median 59 chars)
did not match the genre of the Franklin quotes the test set holds, so
recall rose but precision did not. W10 repeated the prescription: a
*smaller, genre-matched* Franklin addition — letters / the
*Autobiography*. This stage builds that source.

Source: Project Gutenberg eBook #20203, *The Autobiography of
Benjamin Franklin* (public domain, plain text). Only Franklin's own
prose is taken:

- the text is sliced from his opening letter ("Dear son: I have ever
  had pleasure...") to the Gutenberg END marker, which excludes the
  editor's introduction (F. W. Pine, 1916) and front matter;
- indented blocks are dropped (in this edition those are editor
  footnotes, illustrations and transcriber notes, not Franklin prose);
- bracketed illustration/transcriber lines and chapter headings are
  dropped.

The remaining paragraphs are split into sentences and filtered to a
quote-like window (60-300 chars, 10-55 words, terminal punctuation).
Every qualifying sentence is saved as the raw pool; the W11 retrain
script (src/targeted_retrain_w11.py) draws a small, deterministic,
capped sample from it — the "smaller" part of the W11 design is in
the sampling, so the pool itself stays complete and auditable.

Usage:
    python src/scrape_franklin_autobiography.py [--out data/raw/quotes_franklin_autobiography_raw.json]
"""

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import requests

URL = "https://www.gutenberg.org/cache/epub/20203/pg20203.txt"
HEADERS = {"User-Agent": "convosatya-data-science/1.0 (data collection bot)"}
LABEL = "Benjamin Franklin"
START_MARKER = "Dear son: I have ever had pleasure"
END_MARKER = "*** END OF THE PROJECT GUTENBERG EBOOK"
MIN_LEN, MAX_LEN = 60, 300
MIN_WORDS, MAX_WORDS = 10, 55

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")
HEADING_RE = re.compile(r"^([IVXLCDM]+|[A-Z][A-Z ,.'\-]{8,})$")


def clean_sentence(text: str) -> str:
    text = re.sub(r"\[\d+\]", "", text)          # footnote references
    text = text.replace("_", "")                  # Gutenberg italics markers
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_sentences(full_text: str) -> list[str]:
    start = full_text.index(START_MARKER)
    end = full_text.index(END_MARKER, start)
    body = full_text[start:end]

    paragraphs: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if line.startswith("    "):   # footnotes / illustrations in this edition
            continue
        if stripped.startswith("["):  # illustration / transcriber lines
            continue
        if HEADING_RE.match(stripped) and len(stripped.split()) <= 8:
            continue
        current.append(stripped)
    if current:
        paragraphs.append(" ".join(current))

    sentences: list[str] = []
    for para in paragraphs:
        for sent in SENTENCE_RE.split(para):
            sent = clean_sentence(sent)
            words = sent.split()
            if not (MIN_LEN <= len(sent) <= MAX_LEN):
                continue
            if not (MIN_WORDS <= len(words) <= MAX_WORDS):
                continue
            if not sent[0].isupper() or sent[-1] not in ".!?":
                continue
            if "http" in sent or "Illustration" in sent or "Transcriber" in sent:
                continue
            sentences.append(sent)
    # De-duplicate within this source, preserving order.
    return list(dict.fromkeys(sentences))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Franklin Autobiography sentences (Gutenberg #20203)")
    parser.add_argument("--out", default="data/raw/quotes_franklin_autobiography_raw.json")
    args = parser.parse_args()

    resp = requests.get(URL, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    resp.encoding = "utf-8"
    sentences = extract_sentences(resp.text)
    print(f"Autobiography (Gutenberg #20203): {len(sentences)} qualifying sentences")

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    records = [
        {
            "text": s,
            "author": LABEL,
            "tags": [],
            "label": LABEL,
            "source_url": URL,
            "scraped_at": now,
        }
        for s in sentences
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"saved {len(records)} raw records -> {out_path}")


if __name__ == "__main__":
    main()
