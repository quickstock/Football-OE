"""Enforce SSAC's published abstract constraints against the RENDERED abstract.

Verified 2026-08-03 at sloansportsconference.com/research-paper-competition:
  * "Abstracts must contain fewer than 500 words, including title and body."
  * "may include up to two tables or figures combined"

Counted on the rendered PDF, not the .tex: LaTeX markup, macros and captions
would all miscount from source. Title is included, per the rule.

    ~/.cargo/bin/pdf2md footballoe_sloan_abstract.pdf --raw --compact > /tmp/a.md
    python verify_abstract.py /tmp/a.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

WORD_LIMIT = 500          # "fewer than 500", so 499 is the maximum permitted
FIGURE_TABLE_LIMIT = 2


def count_words(rendered: str) -> tuple[int, list[str]]:
    text = rendered.replace("*", "").replace("_", "")
    # Drop the repo URL: it is a required submission element, not prose, and
    # tokenising a URL would inflate the count.
    text = re.sub(r"https?://\S+", "", text)
    # Markdown table pipes and rules are layout, not words.
    text = re.sub(r"^\s*\|?[-: |]+\|?\s*$", " ", text, flags=re.M)
    text = text.replace("|", " ")
    words = [w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", w)]
    return len(words), words


def main() -> int:
    rendered = Path(sys.argv[1]).read_text()
    n, words = count_words(rendered)
    # Strip emphasis BEFORE matching captions: the extractor renders them as
    # "**Table 1:**", so a bare ^Table match silently found zero tables in an
    # abstract that has two -- a check with no power.
    plain = rendered.replace("*", "")
    # Count CAPTIONS anywhere, not line-anchored: the extractor sometimes joins a
    # caption into the preceding table row ("Table 1:|0"), which made a
    # line-anchored match report one table in an abstract that has two. Counting
    # distinct caption numbers also avoids double-counting a "(Table 1)" body
    # reference alongside its caption.
    numbers = set()
    for kind in ("Table", "Figure"):
        numbers |= {
            (kind, n) for n in re.findall(rf"{kind}\s+(\d+)\s*:", plain, flags=re.I)
        }
    tables = len(numbers)

    ok = True
    print(f"word count (title + body, URL excluded): {n}  / limit < {WORD_LIMIT}")
    if n >= WORD_LIMIT:
        print(f"  OVER by {n - WORD_LIMIT + 1} word(s)")
        ok = False
    else:
        print(f"  {WORD_LIMIT - 1 - n} word(s) of headroom")

    print(f"tables/figures: {tables} / limit {FIGURE_TABLE_LIMIT} (combined)")
    if tables > FIGURE_TABLE_LIMIT:
        print("  OVER the combined table/figure allowance")
        ok = False
    elif tables == 0:
        print("  WARNING: found none. Either the abstract has no exhibits or this")
        print("  check lost its power again -- confirm against the PDF before trusting it.")
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
