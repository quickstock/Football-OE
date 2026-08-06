"""Gate 4 citation audit: every citation in every version, re-resolved live.

Stronger than "it verified once at Gate 2". For each key actually cited in each
manuscript this:

  1. confirms the key exists in references.bib
  2. confirms it is in citations_verified.json
  3. re-resolves it live -- CrossRef by DOI, DataCite by DOI for arXiv-minted
     10.48550/* records, OpenAlex by title for venues that mint no DOI at all
     (NeurIPS and PMLR proceedings) -- and checks the returned title still
     matches the title in the .bib
  4. reports any bib entry no manuscript cites

A key failing 1-3 is an unverified citation and must not ship.

Fifteen of these entries were reused from the Overexpected paper's own verified
set. Reuse is not verification, which is the whole point of running this: they
are re-resolved here from scratch, against the DOI, like every other entry.

    .venv/bin/python paper/audit_citations.py
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
POLITE = "kevinkrajnc@gmail.com"
MANUSCRIPTS = [
    "footballoe.tex",
    "footballoe_conference.tex",
    "footballoe_sloan_abstract.tex",
]
TITLE_SIMILARITY_FLOOR = 0.90


def expand_inputs(path: Path, _seen: set[Path] | None = None) -> str:
    """Read a .tex and inline every \\input{...} it pulls in, recursively.

    Without this the audit reads only what a wrapper file literally contains.
    footballoe.tex is a thin wrapper whose entire body is \\input{footballoe_body},
    so it contains ZERO \\cite commands: the audit silently checked 7 keys (the
    self-contained conference paper's) instead of 18, and reported the canonical's
    other 11 as "cited by no manuscript". It passed the whole time. The body was
    split out of the wrapper after the audit was written, and nothing failed when
    it happened, which is how the check went inert without anyone noticing.
    """
    _seen = _seen if _seen is not None else set()
    path = path.resolve()
    if path in _seen or not path.exists():
        return ""
    _seen.add(path)
    tex = path.read_text()

    def sub(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        target = (path.parent / name)
        if not target.suffix:
            target = target.with_suffix(".tex")
        return "\n" + expand_inputs(target, _seen) + "\n"

    return re.sub(r"\\input\{([^}]*)\}", sub, tex)


def cited_keys(tex: str) -> set[str]:
    """Keys from \\cite, \\citep, \\citet, \\citealp, including multi-key forms."""
    keys: set[str] = set()
    for match in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex):
        for key in match.group(1).split(","):
            key = key.strip()
            if key:
                keys.add(key)
    return keys


def bib_entries(bib: str) -> dict[str, str]:
    """key -> title, as written in the .bib."""
    out: dict[str, str] = {}
    for match in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", bib, flags=re.S):
        key, body = match.group(1).strip(), match.group(2)
        title = re.search(r"title\s*=\s*\{(.+?)\},?\s*\n", body, flags=re.S)
        out[key] = re.sub(r"\s+", " ", title.group(1)).strip() if title else ""
    return out


def fetch_datacite(doi: str) -> dict | None:
    """DataCite mints arXiv DOIs (10.48550/*); CrossRef does not hold them."""
    url = f"https://api.datacite.org/dois/{urllib.parse.quote(doi, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": f"FootballOE/1.0 ({POLITE})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            attrs = json.load(response)["data"]["attributes"]
    except Exception:
        return None
    titles = attrs.get("titles") or [{}]
    return {"title": [titles[0].get("title", "")], "_source": "datacite"}


def fetch_openalex(title: str) -> dict | None:
    """For records with no DOI at all -- NeurIPS and PMLR proceedings often have
    none. A missing DOI is a property of the venue, not a verification failure,
    but the record still has to resolve somewhere."""
    url = ("https://api.openalex.org/works?search="
           + urllib.parse.quote(title) + f"&per-page=3&mailto={POLITE}")
    req = urllib.request.Request(url, headers={"User-Agent": f"FootballOE/1.0 ({POLITE})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            results = json.load(response).get("results") or []
    except Exception:
        return None
    if not results:
        return None
    return {"title": [results[0].get("title") or ""], "_source": "openalex",
            "_id": results[0].get("id")}


def fetch_crossref(doi: str) -> dict | None:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}?mailto={POLITE}"
    req = urllib.request.Request(url, headers={"User-Agent": f"FootballOE/1.0 ({POLITE})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)["message"]
    except Exception:
        return None


def normalise(text: str) -> str:
    text = text.replace(r"\&", "&").replace("{", "").replace("}", "")
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalise(a), normalise(b)).ratio()


def main() -> int:
    bib = bib_entries((HERE / "references.bib").read_text())
    verified = {r["key"]: r for r in json.loads((HERE / "citations_verified.json").read_text())}

    cited_by: dict[str, set[str]] = {}
    for name in MANUSCRIPTS:
        path = HERE / name
        if not path.exists():
            print(f"MISSING MANUSCRIPT {name}")
            return 1
        for key in cited_keys(expand_inputs(path)):
            cited_by.setdefault(key, set()).add(name)

    print(f"{len(cited_by)} distinct keys cited across {len(MANUSCRIPTS)} manuscripts\n")

    failures: list[str] = []
    for key in sorted(cited_by):
        where = ", ".join(sorted(n.replace("footballoe", "").replace(".tex", "").strip("_") or "canonical"
                                 for n in cited_by[key]))
        if key not in bib:
            failures.append(f"{key}: cited but absent from references.bib")
            print(f"  FAIL  {key:<26} not in references.bib")
            continue
        if key not in verified:
            failures.append(f"{key}: not in citations_verified.json")
            print(f"  FAIL  {key:<26} not in citations_verified.json")
            continue
        record = verified[key]
        doi = record.get("doi")
        # Resolution order: CrossRef by DOI, then DataCite by DOI (arXiv), then
        # OpenAlex by title for venues that mint no DOI at all.
        live, via = None, None
        if doi:
            live = fetch_crossref(doi)
            via = f"crossref {doi}"
            time.sleep(0.35)
            if live is None:
                live = fetch_datacite(doi)
                via = f"datacite {doi}"
                time.sleep(0.35)
        if live is None:
            live = fetch_openalex(bib[key])
            via = f"openalex (no resolvable DOI)"
            time.sleep(0.35)
        if live is None:
            failures.append(
                f"{key}: did not resolve at CrossRef, DataCite or OpenAlex"
                + (f" (doi {doi})" if doi else " (no DOI on record)")
            )
            print(f"  FAIL  {key:<26} unresolvable")
            continue
        live_title = (live.get("title") or [""])[0]
        score = similarity(bib[key], live_title)
        if score < TITLE_SIMILARITY_FLOOR:
            failures.append(
                f"{key}: bib title does not match CrossRef "
                f"(similarity {score:.2f})\n      bib:  {bib[key]}\n      live: {live_title}"
            )
            print(f"  FAIL  {key:<26} title mismatch, similarity {score:.2f}")
            continue
        reused = " (reused, re-resolved)" if record.get("reused_from") else ""
        print(f"  ok    {key:<26} sim {score:.2f}  via {via}  [{where}]{reused}")

    orphans = sorted(set(bib) - set(cited_by))
    if orphans:
        print(f"\n{len(orphans)} bib entr{'y' if len(orphans) == 1 else 'ies'} cited by no manuscript:")
        for key in orphans:
            print(f"    {key}")
        print("  Not a failure, but dead weight in the bibliography.")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S) -- these must not ship:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"all {len(cited_by)} cited keys re-resolved live "
          "(CrossRef, with DataCite for arXiv DOIs and OpenAlex where a venue mints none)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
