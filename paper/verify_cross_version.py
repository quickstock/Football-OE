"""Zero-drift check across paper versions.

verify_numbers.py asks "does the canonical paper contain every ledger value?".
That is the wrong question for a derivative: condensing SHOULD drop numbers. The
right question is the inverse, and it is the one the spec actually requires:

    every number a document quotes must trace to the ledger.

So this walks every decimal literal in each rendered document and requires it to
be either a ledger value or an explicitly allowed non-ledger quantity with a
stated reason. Anything else fails, which is what catches a number that drifted,
got mistyped, or was carried over from an earlier corpus.

    for f in footballoe footballoe_conference footballoe_sloan_abstract; do
      ~/.cargo/bin/pdf2md $f.pdf --raw --compact > /tmp/$f.md
    done
    .venv/bin/python paper/verify_cross_version.py /tmp/footballoe.md ...
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import config  # noqa: E402

# Non-ledger decimals the papers may legitimately state, each with the reason it
# is not an artifact lookup. Anything absent from here AND from the ledger fails.
ALLOWED: dict[str, str] = {
    "0.144": "R2 gain, opportunity minus published; arithmetic on M1/M3",
    "0.205": "reliability loss, published minus opportunity; arithmetic on R1/R3",
    "0.005": "approximate fold-to-fold AUC variation, stated as approximate",
    "0.9956": "xT/Karun Pearson rounded to 4 dp from 0.995595 (B2)",
    "0.9931": "xT/Karun Spearman rounded to 4 dp from 0.993108 (B3)",
    "0.00127": "AUC delta, scoring; G-section verdict",
    "0.00029": "AUC delta, conceding; G-section verdict",
    "0.045143": "scoring log-loss, fitted arm",
    "0.045079": "scoring log-loss, pooled arm",
    "0.012377": "conceding log-loss, fitted arm",
    "0.012357": "conceding log-loss, pooled arm",
    "0.04708": "VAEP scoring OOF log-loss",
    "0.05972": "VAEP scoring baseline log-loss",
    "0.01376": "VAEP conceding OOF log-loss",
    "0.01634": "VAEP conceding baseline log-loss",
    "0.1470": "VAEP scoring Brier skill",
    "0.0572": "VAEP conceding Brier skill",
    "0.6942": "superseded PAOE reliability, labelled as superseded (R12)",
    "0.8083": "superseded DAOE reliability, labelled as superseded (R13)",

    "0.6505": "PAOE split-half Spearman",
    "0.8107": "DAOE split-half Spearman",
    "0.8596": "PAOE raw-ceiling Spearman",
    "0.8929": "DAOE raw-ceiling Spearman",
    "0.4501": "PAOE opportunity Spearman",
    "0.4736": "cross-era Spearman",
    "0.5509": "cross-era Pearson excluding wingers",
    "47.9": "percent of a blended figure from the unnamed competition; and pressures' share of defensive events",
    "50.5": "percent of the opportunity model's gain attributable to touch volume",
    "2019.0": "citation year artefact of extraction",
    "0.000064": "scoring log-loss delta, pooled minus fitted; arithmetic on G-section",
    "0.000020": "conceding log-loss delta, pooled minus fitted; arithmetic on G-section",
    "1.25": "training-pool growth multiple, 1946/1551; stated in the corpus discussion",
}

# Values that are ONLY legitimate when the surrounding prose marks them as
# wrong. A bare 0.6881 is drift; "earlier drafts quoted 0.6881" is a disclosure.
# Membership alone is not enough here, so these are checked in context -- without
# that, substituting the old contaminated reliability for the current one passed
# this check, which is how the hole was found.
NEEDS_CORRECTION_CONTEXT: dict[str, str] = {
    "0.6881": "contaminated PAOE reliability quoted by an earlier draft",
    "0.8087": "contaminated DAOE reliability quoted by an earlier draft",
    "0.6942": "superseded player-grain PAOE reliability",
    "0.8083": "superseded player-grain DAOE reliability",
}
CORRECTION_MARKERS = (
    "earlier draft", "superseded", "contaminated", "was wrong", "corrected",
    "rather than 0", "quoted 0",
)
CONTEXT_WINDOW = 320


def _has_correction_context(text: str, value: str) -> bool:
    """True if every occurrence of `value` sits near language marking it wrong."""
    lowered = text.lower()
    for match in re.finditer(re.escape(value), text):
        lo = max(0, match.start() - CONTEXT_WINDOW)
        window = lowered[lo:match.end() + CONTEXT_WINDOW]
        if not any(marker in window for marker in CORRECTION_MARKERS):
            return False
    return True


# Section cross-references ("Section 5.3") are document structure, not claims. A
# claim would not be a bare single-digit.single-digit, and treating these as
# numbers to verify buries the real signal under sixteen false positives.
SECTION_REF = re.compile(r"^[1-9]\.[0-9]$")
# Integers are far less drift-prone and appear constantly as years, section
# numbers, counts of things and page furniture, so they are not walked. The
# decimals are where a wrong digit hides.


def ledger_values() -> set[str]:
    """Every decimal appearing in the generated ledger, at its stated precision
    and rounded to 4 and 3 dp, since prose legitimately rounds."""
    text = (config.REPO_ROOT / "docs" / "claims-ledger.md").read_text()
    out: set[str] = set()
    for token in re.findall(r"\d+\.\d+", text):
        out.add(token)
        try:
            value = float(token)
        except ValueError:
            continue
        for places in (3, 4, 5, 6):
            out.add(f"{value:.{places}f}")
            out.add(f"{value:.{places}f}".rstrip("0").rstrip("."))
    return out


def decimals(rendered: str) -> list[str]:
    text = rendered.replace("*", "").replace("_", "")
    # The extractor splits math-mode decimals ("0*.*5446"); emphasis is stripped
    # above so they rejoin. Thin-space digit grouping only affects integers.
    return re.findall(r"(?<![\w.])\d+\.\d+(?![\w])", text)


def main() -> int:
    known = ledger_values() | set(ALLOWED) | set(NEEDS_CORRECTION_CONTEXT)
    status = 0
    for path in sys.argv[1:]:
        rendered = Path(path).read_text()
        found = decimals(rendered)
        plain = rendered.replace("*", "").replace("_", "")
        unexplained = sorted({
            d for d in found
            if d not in known and not SECTION_REF.match(d)
        })
        # A superseded/erroneous value must be labelled as such wherever it appears.
        uncontextualised = sorted({
            d for d in found
            if d in NEEDS_CORRECTION_CONTEXT and not _has_correction_context(plain, d)
        })
        name = Path(path).stem
        print(f"{name}: {len(found)} decimal literals, "
              f"{len(set(found))} distinct, {len(unexplained)} unexplained")
        for d in unexplained:
            print(f"    UNEXPLAINED  {d}")
            status = 1
        for d in uncontextualised:
            print(f"    UNLABELLED SUPERSEDED VALUE  {d} "
                  f"({NEEDS_CORRECTION_CONTEXT[d]}) -- stated without marking it wrong")
            status = 1
    if status == 0:
        print("\nzero drift: every decimal in every version traces to the ledger "
              "or to an allowed derived quantity")
    return status


if __name__ == "__main__":
    sys.exit(main())
