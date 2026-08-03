# Submission checklist — Football OE

Every requirement below carries where it came from and whether it was actually
verified. Requirements are not equally knowable, and a checklist that presents a
guessed limit next to a read one is worse than no checklist.

| status | meaning |
|---|---|
| **VERIFIED** | read directly from the venue on the stated date |
| **EMPIRICAL** | inferred from published practice, with the sample size stated; not a rule |
| **UNVERIFIED** | could not be read; no number invented in its place |
| **ASSUMED** | general convention for the venue type, not read from this venue |

Rebuild the packages with `.venv/bin/python paper/build_submission.py`. It reads
the compiled PDFs, so recompile first.

---

## Zenodo (preprint, immediate DOI)

Chosen over arXiv because arXiv requires endorsement in the relevant category and
Zenodo does not.

| Requirement | Status | Handling |
|---|---|---|
| Deposit metadata: title, creators, description, keywords, licence | VERIFIED — Zenodo deposit schema | `submission/zenodo/zenodo-metadata.json` |
| Licence choice | Author's decision | CC-BY 4.0 |
| Upload type | VERIFIED — schema field | `publication` / `preprint` |
| GitHub-release integration | VERIFIED — Zenodo reads `.zenodo.json` from the repo root | Written there by the build, identical bytes to the package copy, so the two cannot disagree |
| Related identifier to the code | VERIFIED — schema field | `isSupplementTo` the repository |

**Note on data licensing.** The deposit contains the manuscript only. StatsBomb's
open-data licence permits non-commercial research use of *their* distribution and
does not grant us redistribution rights, so no match data is deposited. See
`docs/data-licenses.md`.

---

## IJPAS (International Journal of Performance Analysis in Sport, Taylor & Francis)

| Requirement | Status | Handling |
|---|---|---|
| Double-anonymised peer review | **VERIFIED** — the journal's own statement of its review model, read 2026-08-03 | `manuscript-anonymised.pdf` carries no author, affiliation, e-mail or repository URL; identity is in `title-page.md`. Enforced by `verify_anonymous.py` against the rendered PDF |
| Manuscript word limit | **UNVERIFIED** | Taylor & Francis returns HTTP 403 to automated requests, so the Instructions for Authors could not be read. **No limit is assumed and none is encoded.** Measured: 9 pages, **4,272 words** of body text excluding references and tables; open item below |
| Abstract word limit | **UNVERIFIED** | Same reason. Ours is **264 words**. Observed practice is ~150-200 (n=1), so ours is likely long. Not truncated, because no limit is known |
| Structured abstract required? | **EMPIRICAL (n=1)** | The accepted manuscript examined uses a single unstructured paragraph. The IJPAS build reflows ours to one paragraph accordingly |
| Keyword count | **EMPIRICAL (n=1)** | That manuscript lists 5; we supply 7. Trim to 5 if the guidelines require it |
| Reference style | **EMPIRICAL (n=1)** | That manuscript uses author–date, APA-like. Ours is `apalike` via natbib, which matches |
| Separate title page | ASSUMED — standard for anonymised submission | `title-page.md` |
| Competing interests, funding, data availability, ethics | ASSUMED — standard T&F declarations | `declarations.md` |
| AI-assistance disclosure | ASSUMED — increasingly standard; disclosed regardless | `declarations.md` |

**Open item, needs a human with a browser.** Retried 2026-08-03 across six routes:
the journal's `instructions`, `for-authors` and `about-this-journal` pages, a
publishing-guide mirror, a formatting-template aggregator, and four search
queries. Every Taylor & Francis-adjacent host returns HTTP 403 to automated
requests, and search surfaces no numbers.

What that retry did yield is empirical: an accepted IJPAS manuscript in an
institutional repository uses a single unstructured abstract of roughly 150-200
words, 5 keywords, and author-date citations. One example is not a rule, and it is
recorded as EMPIRICAL above rather than promoted to VERIFIED.

Two known mismatches against that single example: our abstract is 264 words and
we list 7 keywords. Neither is changed on the strength of one sample. Opening the
Instructions for Authors once and reporting the manuscript word limit, abstract
limit and keyword count closes this.

---

## MIT Sloan Sports Analytics Conference

All read from the research-paper competition page on **2026-08-03**.

| Requirement | Status | Handling |
|---|---|---|
| Abstract under 500 words *including title and body* | **VERIFIED** | **453 words.** Checked by `verify_abstract.py` on the rendered PDF, with the repository URL excluded as a submission element rather than prose |
| Up to two tables or figures **combined** | **VERIFIED** | Two tables |
| Abstract deadline | **VERIFIED** | 1 October 2026, 23:59 EST |
| Full-paper deadline | **VERIFIED** | 4 December 2026, 23:59 EST |
| Link to an open-source repository | **VERIFIED** | Present in the abstract and the paper |
| Repository must contain **the data** | **VERIFIED requirement, compliance OPEN** | See below |
| Page limit for the full paper | **VERIFIED: none published** | The competition page states no page count. The derivative is 4 pages by choice, not to a limit |
| Judged on novelty, rigour, reproducibility, application impact | **VERIFIED** | — |

### Repository creation — decided, blocked

Decisions taken 2026-08-03, to apply the moment creation is unblocked:

* **Visibility: public.** Required by the competition.
* **Default branch: `laliga-expansion-and-frontend-rework`.** Not a merge, and
  reversible. A judge landing on `master` would see none of the corpus expansion,
  the season-grain fix or the bad-control finding. Setting the default is honest;
  leaving it stale is what would mislead. Whether to merge to `master` remains a
  separate, still-open decision and nothing here forces it.

**RESOLVED.** The author's unsubmitted Overexpected manuscripts were committed
here as drafting reference and would have been published by a public push. They
are now at `.local-reference/`, gitignored, still available locally. The public
repository is created from an **orphan commit** — a single commit with no prior
history — so those files never existed in the published history and no rewrite of
the local history was needed.

The local repository keeps its full history untouched. Audited clean before
pushing: no secrets in tracked files, no `data/raw` or `data/processed` committed,
`.env*` ignored, no PDFs other than this project's own.

**Open compliance question.** The rules require a repository "with the data used
to conduct the research". The repository ships scripts that fetch both public
corpora and rebuild every artifact in dependency order, but not the corpora
themselves: StatsBomb open data alone is 5.6 GB, and its licence covers
non-commercial research use of StatsBomb's distribution rather than
redistribution by us. Reproducible retrieval is offered in place of a mirror.
**Confirm with the organisers that this satisfies the rule before submitting.**

---

## Cross-version integrity (all venues)

Run before every submission. All four currently pass.

| Check | Command | Current |
|---|---|---|
| Every number traces to the ledger | `paper/verify_cross_version.py` | 0 unexplained across 4 documents |
| Canonical contains every ledger value | `paper/verify_numbers.py` | 34/34 |
| Citations re-resolve live | `paper/audit_citations.py` | 19/19, similarity 1.00 |
| Abstract within Sloan limits | `paper/verify_abstract.py` | 453 words, 2 exhibits |
| Anonymised build leaks nothing | `paper/verify_anonymous.py` | 6 identifiers absent, notice present |
| Ledger regenerated from artifacts | `models/build_claims_ledger.py` | 114 claims, 10 sections |
| Pipeline green | `make test` | 393 passed, 1 xfailed |

The last one matters for the reproducibility claim specifically: the manuscript
states the test count, so a changed suite changes a number in the paper.
