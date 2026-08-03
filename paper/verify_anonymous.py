"""Confirm the anonymised build carries no identifying content.

IJPAS uses double-anonymised peer review (verified 2026-08-03 from the journal's
statement of its review model), so a submitted file naming the author, an e-mail
or the repository breaks the review model.

Checked on the RENDERED pdf: a LaTeX conditional that silently failed to take
effect would still look right in the source.

    ~/.cargo/bin/pdf2md footballoe_ijpas_anon.pdf --raw > /tmp/anon.md
    python verify_anonymous.py /tmp/anon.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Case-insensitive substrings that must not appear in an anonymised manuscript.
FORBIDDEN = {
    "author name": r"krajnc",
    "e-mail address": r"kevinkrajnc",
    "any e-mail": r"[\w.]+@[\w.]+\.\w+",
    "repository host": r"github\.com",
    "repository owner": r"quickstock",
    "project repo name": r"Football-OE",
}
# Phrases that SHOULD be there: the withheld-repository notice. Its absence would
# mean the conditional took the wrong branch and simply dropped the statement.
REQUIRED = {
    "withheld-repository notice": r"withheld for anonymised review",
}


def main() -> int:
    text = Path(sys.argv[1]).read_text()
    status = 0

    for label, pattern in FORBIDDEN.items():
        hits = re.findall(pattern, text, flags=re.I)
        if hits:
            print(f"  LEAK  {label}: {sorted(set(hits))[:3]}")
            status = 1
        else:
            print(f"  ok    no {label}")

    for label, pattern in REQUIRED.items():
        if re.search(pattern, text, flags=re.I):
            print(f"  ok    {label} present")
        else:
            print(f"  FAIL  {label} missing -- the \\ifanon branch may not have fired")
            status = 1

    print()
    print("anonymised build is clean" if status == 0 else "ANONYMISATION FAILED")
    return status


if __name__ == "__main__":
    sys.exit(main())
