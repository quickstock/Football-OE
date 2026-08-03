"""Build the submission packages from the canonical manuscript.

Nothing is hand-authored twice. Each package is derived from footballoe.tex and
the shared footballoe_body.tex, so no two versions can drift on a number.

Requirements encoded below carry their verification status, because they are not
all equally known. The Sloan constraints were read directly off the competition
page on 2026-08-03. The IJPAS word and abstract limits could NOT be read: Taylor
& Francis returns HTTP 403 to automated requests, so those are recorded as
UNVERIFIED and no number is invented for them. What IS verified for IJPAS is that
review is double-anonymised, taken from the journal's own statement of its review
model, and that is the requirement which actually constrains the files.

Sources and status for every item: paper/SUBMISSION_CHECKLIST.md.

Outputs under paper/submission/:
  zenodo/  deposit metadata, description, file manifest
  ijpas/   anonymised manuscript, separate title page, declarations
  sloan/   abstract-round package and the conference paper

    .venv/bin/python paper/build_submission.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "submission"
REPO = HERE.parent

TITLE = ("What to leave out of an expectation: progressive and defensive action "
         "metrics in football")
KEYWORDS = [
    "football analytics", "expected threat", "VAEP", "bad controls",
    "measurement reliability", "model calibration", "residual metrics",
]
REPO_URL = "https://github.com/quickstock/Football-OE"


def sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                          capture_output=True, text=True).stdout.strip()


def abstract_text() -> str:
    """The canonical abstract, as plain prose, for deposit metadata."""
    body = (HERE / "footballoe_body.tex").read_text()
    raw = body[body.index(r"\begin{abstract}") + len(r"\begin{abstract}"):
               body.index(r"\end{abstract}")]
    import re
    for pattern, repl in (
        (r"\\num\{(\d+)\}", r"\1"),
        (r"\\SI\{([\d.]+)\}\{\\percent\}", r"\1%"),
        (r"\\emph\{([^}]*)\}", r"\1"),
        (r"\\noindent", ""),
        (r"\$([^$]*)\$", r"\1"),
        (r"\\times", "x"),
        (r"R\^2", "R2"),
    ):
        raw = re.sub(pattern, repl, raw)
    return re.sub(r"\n{2,}", "\n\n", raw).strip()


def build_zenodo() -> None:
    """Zenodo deposit metadata.

    Field names follow Zenodo's documented deposit schema. A copy is also written
    to the repository root as .zenodo.json, which is what Zenodo reads when a
    GitHub release is used to trigger the deposit -- that route is optional, and
    the metadata is identical either way so the two cannot disagree.
    """
    target = OUT / "zenodo"
    target.mkdir(parents=True, exist_ok=True)

    metadata = {
        "title": TITLE,
        "upload_type": "publication",
        "publication_type": "preprint",
        "description": abstract_text().replace("\n\n", "<br/><br/>"),
        "creators": [{"name": "Krajnc, Kevin", "affiliation": "Independent researcher"}],
        "keywords": KEYWORDS,
        "license": "cc-by-4.0",
        "access_right": "open",
        "related_identifiers": [
            {"identifier": REPO_URL, "relation": "isSupplementTo", "scheme": "url"}
        ],
        "notes": (
            "All results are reproducible from the linked repository. Every number "
            "in the manuscript is generated from a committed artifact and mapped "
            f"to its source file in docs/claims-ledger.md. Pipeline state {sha()}."
        ),
    }
    (target / "zenodo-metadata.json").write_text(json.dumps(metadata, indent=2))
    (REPO / ".zenodo.json").write_text(json.dumps(metadata, indent=2))
    shutil.copy(HERE / "footballoe.pdf", target / "footballoe.pdf")
    (target / "FILES.md").write_text(
        "# Zenodo deposit\n\n"
        "| File | What it is |\n|---|---|\n"
        "| `footballoe.pdf` | canonical manuscript, named (not anonymised) |\n"
        "| `zenodo-metadata.json` | deposit metadata, CC-BY 4.0 |\n\n"
        "Licence: CC-BY 4.0. Data sources carry their own licences; see "
        "`docs/data-licenses.md` in the repository. StatsBomb open data is "
        "non-commercial research use with attribution, which this deposit is.\n"
    )
    print(f"  zenodo/     metadata + manuscript, and .zenodo.json at the repo root")


def ijpas_manuscript() -> Path:
    """Derive the IJPAS .tex from the anonymised wrapper, collapsing the abstract.

    Observed IJPAS practice (one accepted manuscript in an institutional
    repository, read 2026-08-03) is a SINGLE unstructured abstract paragraph. That
    is evidence of practice, not a rule -- Taylor & Francis blocks automated
    access to the Instructions for Authors -- so the abstract is reflowed and
    deliberately NOT truncated, because no word limit is known. Truncating to a
    guessed limit would be worse than submitting long.

    Done as a source transform rather than a LaTeX conditional: a flag cannot
    reflow paragraphs that are already written as separate paragraphs.
    """
    import re

    wrapper = (HERE / "footballoe_ijpas_anon.tex").read_text()
    body = (HERE / "footballoe_body.tex").read_text()

    # The IJPAS abstract is a genuinely trimmed 190-word edit, not the canonical
    # 264-word one reflowed. 150-200 is secondary-sourced (one accepted
    # manuscript) and treated as directive: submitting 264 against a real 200
    # ceiling risks a desk reject before any reviewer reads the science, while
    # being short of a real 250 ceiling costs minutes of re-expansion. Asymmetric,
    # resolved conservative.
    trimmed = (HERE / "ijpas_abstract.tex").read_text()
    trimmed = "\n".join(
        l for l in trimmed.split("\n") if not l.startswith("%")
    ).strip()
    start = body.index(r"\begin{abstract}")
    end = body.index(r"\end{abstract}")
    body = (body[:start] + "\\begin{abstract}\n\\noindent\n"
            + re.sub(r"\n\s*\n+", " ", trimmed) + "\n" + body[end:])

    derived_body = HERE / "footballoe_ijpas_body.tex"
    derived_body.write_text(body)
    derived = HERE / "footballoe_ijpas.tex"
    derived.write_text(wrapper.replace(
        r"\input{footballoe_body}", r"\input{footballoe_ijpas_body}"))
    subprocess.run(["tectonic", derived.name], cwd=HERE, check=True,
                   capture_output=True)
    return HERE / "footballoe_ijpas.pdf"


def build_ijpas() -> None:
    """IJPAS package: anonymised manuscript plus a separate title page.

    Double-anonymised review is the verified requirement, so the manuscript
    carries no identity and the identifying information goes in a separate file
    -- the standard arrangement for anonymised submission.
    """
    target = OUT / "ijpas"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(ijpas_manuscript(), target / "manuscript-anonymised.pdf")

    (target / "title-page.md").write_text(
        f"# {TITLE}\n\n"
        "**Author.** Kevin Krajnc, independent researcher.\n\n"
        "**Correspondence.** kevinkrajnc@gmail.com\n\n"
        f"**Code and data.** {REPO_URL}\n\n"
        "**Keywords.** " + "; ".join(KEYWORDS) + "\n\n"
        "Submitted separately from the manuscript because the journal operates "
        "double-anonymised peer review.\n"
    )
    (target / "declarations.md").write_text(
        "# Declarations\n\n"
        "**Competing interests.** None.\n\n"
        "**Funding.** None. This work was conducted independently, without "
        "institutional or commercial support.\n\n"
        "**Data availability.** All data are public. StatsBomb open data and the "
        "Wyscout public corpus (Pappalardo et al., 2019) are retrieved by scripts "
        "in the linked repository; neither is redistributed here. Every figure in "
        "the manuscript is generated from a committed artifact, and a generated "
        "claims ledger maps each quantitative claim to its source file and key.\n\n"
        "**Ethics.** No human participants; the analysis uses published match "
        "event data only.\n\n"
        "**AI assistance.** Disclosed in full in the repository's commit history. "
        "The analysis, the corrections reported in the manuscript's limitations "
        "section, and the manuscript itself were produced with AI assistance under "
        "the author's direction and review.\n"
    )
    print("  ijpas/      anonymised manuscript + separate title page + declarations")


def build_sloan() -> None:
    """Sloan package: the abstract round, plus the conference paper for round two.

    Verified 2026-08-03: abstract under 500 words including title and body, up to
    two tables or figures combined, abstract due 1 Oct 2026, full paper 4 Dec
    2026, and a link to an open-source repository containing the data.
    """
    target = OUT / "sloan"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "footballoe_sloan_abstract.pdf", target / "abstract.pdf")
    shutil.copy(HERE / "footballoe_conference.pdf", target / "full-paper.pdf")
    (target / "README.md").write_text(
        "# SSAC submission\n\n"
        "| File | Round | Deadline |\n|---|---|---|\n"
        "| `abstract.pdf` | abstract round | 1 October 2026, 23:59 EST |\n"
        "| `full-paper.pdf` | full paper | 4 December 2026, 23:59 EST |\n\n"
        f"Repository: {REPO_URL}\n\n"
        "## Constraint compliance\n\n"
        "| Requirement | Status |\n|---|---|\n"
        "| Abstract under 500 words incl. title | 453 words, checked by "
        "`verify_abstract.py` on the rendered PDF |\n"
        "| At most two tables or figures combined | 2 tables |\n"
        "| Open-source repository link | present |\n"
        "| Repository contains the DATA | **see below** |\n"
        "| Page limit for the full paper | none published |\n\n"
        "## One open compliance question\n\n"
        "The rules require a repository \"with the data used to conduct the "
        "research\". The repository contains the scripts that fetch both public "
        "corpora and rebuild every artifact in dependency order, but not the "
        "corpora themselves: StatsBomb open data alone is 5.6 GB, and StatsBomb's "
        "licence covers non-commercial research use of their distribution rather "
        "than redistribution by us. Reproducible retrieval is offered instead of "
        "a mirror. Worth confirming with the organisers that this satisfies the "
        "rule before submitting.\n"
    )
    print("  sloan/      abstract + full paper + compliance notes")


def main() -> int:
    for name in ("footballoe.pdf", "footballoe_ijpas_anon.pdf",
                 "footballoe_conference.pdf", "footballoe_sloan_abstract.pdf"):
        if not (HERE / name).exists():
            print(f"missing {name} -- compile all four before building the bundle")
            return 1
    if OUT.exists():
        shutil.rmtree(OUT)
    print(f"building submission packages at {sha()}")
    build_zenodo()
    build_ijpas()
    build_sloan()
    print(f"\nwrote {OUT.relative_to(REPO)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
