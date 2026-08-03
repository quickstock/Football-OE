# Football OE

Possession value + over-expected framework for football. Values every on-ball action
(xT/VAEP-style backbone), then measures each player's progressive and defensive contribution
against a **personalized, role-and-context-conditioned expectation** — PAOE and DAOE.
Companion to [Overexpected](https://ftaoe.vercel.app) (NBA).

## Layout

| Path | Purpose |
|---|---|
| `data/` | Raw + processed data (gitignored) and the scripts that reproduce it |
| `models/` | Training scripts, one per layer, independently runnable |
| `notebooks/` | Exploration only — never the source of truth |
| `app/` | Next.js frontend (Vercel) |
| `docs/` | Methodology notes, written as we go |
| `tests/` | Validation + sanity checks |

## Reproduce

```bash
make venv      # pinned Python 3.11 venv — the pins are load-bearing, see CLAUDE.md
make test      # offline test suite (361 tests)
make data      # fetch raw data + build all processed tables, in dependency order
make backbone  # fit xT + VAEP, score all 5.57M actions, measure cross-provider drift
make paoe      # progression aggregates, expectation models, PAOE with bootstrap CIs
make daoe      # defensive events, aggregates, expectation model, DAOE with bootstrap CIs
make export    # write app/data/*.json, then: cd app && npm install && npm run build
```

Standalone Phase 0 coverage audit (stdlib only, runs on system Python 3.9):

```bash
python3 data/audit_statsbomb.py
```

`make data` downloads ~5.6 GB and takes over an hour on first run. It is fully resumable and
skips anything already present.

## Documentation

| File | Purpose |
|---|---|
| `project.md` | **The detailed plan** — what we're building, the three layers, methodology, phases |
| `HANDOFF.md` | Current state, how to verify it, data hazards, where to pick up |
| `CLAUDE.md` | Conventions, environment pins, data hazards, status log |
| `docs/roadmap.md` | Phase-by-phase checkbox tracker |
| `docs/methodology-app.md` | **The app** — architecture, the UI decisions the metrics forced, licensing |
| `docs/methodology-daoe.md` | **Layer 3 method + results** — DAOE, the league correction, validation battery |
| `docs/daoe-limitations.md` | **What DAOE cannot see** — the positioning blind spot, stated plainly |
| `docs/methodology-paoe.md` | **Layer 2 method + results** — PAOE, the conditioning decision, validation battery, limitations |
| `docs/methodology-backbone.md` | **Layer 1 method + measured results** — xT, VAEP, sanity checks, drift, and the limitations we do not paper over |
| `docs/phase0-data-audit.md` | What data actually exists, and the licensing findings |
| `docs/data-licenses.md` | Attribution obligations (StatsBomb non-commercial, Wyscout CC BY 4.0) |

**Start with `project.md` for the plan, `HANDOFF.md` to pick up work.**
