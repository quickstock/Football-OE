"""Measure the manuscript against IJPAS's typical article length.

IJPAS enforces no rigid maximum. Typical published articles run 5,000-8,000
words INCLUSIVE of main text, tables, figures and references (reported by the
author from the journal's guidance, 2026-08-03). Inclusive is the operative word:
counting body text alone understates by roughly 700 here and would put a
compliant paper below the floor on paper.

    ~/.cargo/bin/pdf2md paper/footballoe.pdf --raw --compact > /tmp/canon.md
    .venv/bin/python paper/verify_length.py /tmp/canon.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TYPICAL_LOW, TYPICAL_HIGH = 5000, 8000


def words(text: str) -> list[str]:
    text = re.sub(r"https?://\S+", " ", text).replace("|", " ")
    text = re.sub(r"^\s*[-: ]+$", " ", text, flags=re.M)
    return [w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", w)]


BODY_TEX = Path(__file__).parent / "footballoe_body.tex"


def caption_words_from_source(source: str | None = None) -> int:
    """Count words inside every \\caption{...} in the manuscript source.

    Braces nest (\\num{303}, \\emph{...}), so the closing brace is found by
    matching depth rather than by regex.
    """
    tex = source if source is not None else BODY_TEX.read_text()
    total = 0
    for match in re.finditer(r"\\caption\{", tex):
        depth, i = 1, match.end()
        while i < len(tex) and depth:
            depth += {"{": 1, "}": -1}.get(tex[i], 0)
            i += 1
        inner = tex[match.end():i - 1]
        inner = re.sub(r"\\[a-zA-Z]+\*?", " ", inner)          # macro names
        inner = re.sub(r"[{}~$\\]", " ", inner)                 # markup residue
        total += len(words(inner))
    return total


def measure(rendered: str) -> dict[str, int]:
    text = rendered.replace("*", "").replace("_", "")
    cut = text.find("## References")
    main, refs = (text[:cut], text[cut:]) if cut > 0 else (text, "")

    is_table = lambda l: l.strip().startswith("|")

    tables = sum(len(words(l)) for l in main.split("\n") if is_table(l))
    references = len(words(refs))
    non_table = len(words("\n".join(
        l for l in main.split("\n") if not is_table(l))))

    # Captions are counted from the LaTeX source, not from the rendered text. The
    # renderer separates every line of a caption with a blank line, so a wrapped
    # caption is structurally indistinguishable from a body paragraph -- an
    # earlier "caption block runs to the next blank line" rule was proven inert
    # against exactly that. Source \caption{} is unambiguous. Body is then the
    # remainder, so the inclusive total is unaffected by where the split falls.
    captions = min(caption_words_from_source(), non_table)
    body = non_table - captions
    return {
        "body": body, "tables": tables, "captions": captions,
        "references": references,
        "inclusive_total": body + tables + captions + references,
    }


def main() -> int:
    parts = measure(Path(sys.argv[1]).read_text())
    for key in ("body", "tables", "captions", "references"):
        print(f"  {key:<16} {parts[key]:>6,}")
    total = parts["inclusive_total"]
    print(f"  {'INCLUSIVE':<16} {total:>6,}   typical {TYPICAL_LOW:,}-{TYPICAL_HIGH:,}")

    if total < TYPICAL_LOW:
        print(f"\n  BELOW the typical range by {TYPICAL_LOW - total:,}. No minimum is")
        print("  enforced, but shorter than a typical article for this journal.")
        return 1
    if total > TYPICAL_HIGH:
        print(f"\n  ABOVE the typical range by {total - TYPICAL_HIGH:,}.")
        return 1
    margin = total - TYPICAL_LOW
    print(f"\n  Inside the range, {margin:,} above the floor and "
          f"{TYPICAL_HIGH - total:,} below the ceiling.")
    if margin < 500:
        print("  NOTE: within 500 words of the floor. Compliant, but at the thin end")
        print("  for this venue. A fuller related-work treatment, in particular the")
        print("  gap statement, would use that headroom on substance.")
    return 0
if __name__ == "__main__":
    sys.exit(main())
