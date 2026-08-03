# SSAC submission

| File | Round | Deadline |
|---|---|---|
| `abstract.pdf` | abstract round | 1 October 2026, 23:59 EST |
| `full-paper.pdf` | full paper | 4 December 2026, 23:59 EST |

Repository: https://github.com/quickstock/Football-OE

## Constraint compliance

| Requirement | Status |
|---|---|
| Abstract under 500 words incl. title | 453 words, checked by `verify_abstract.py` on the rendered PDF |
| At most two tables or figures combined | 2 tables |
| Open-source repository link | present |
| Repository contains the DATA | **see below** |
| Page limit for the full paper | none published |

## One open compliance question

The rules require a repository "with the data used to conduct the research". The repository contains the scripts that fetch both public corpora and rebuild every artifact in dependency order, but not the corpora themselves: StatsBomb open data alone is 5.6 GB, and StatsBomb's licence covers non-commercial research use of their distribution rather than redistribution by us. Reproducible retrieval is offered instead of a mirror. Worth confirming with the organisers that this satisfies the rule before submitting.
