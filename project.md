# Football OE — Detailed Project Plan

**Status:** Phases 0–1 complete (2026-07-29). Phase 2 next.
**Companion docs:** `HANDOFF.md` (current state + gotchas) · `CLAUDE.md` (conventions + data hazards) · `docs/roadmap.md` (checkbox tracker) · `docs/phase0-data-audit.md` (what data exists and why) · `docs/data-licenses.md`

This is the authoritative plan. `docs/roadmap.md` is the lightweight progress checklist that
mirrors it; if the two disagree, this file wins and the roadmap should be corrected.

---

## 1. What this project is

The football companion to **Overexpected** (ftaoe.vercel.app), which measured NBA players' free
throw rate and shot quality against what an average player would generate given similar shot
profiles. Same philosophy, different sport: measure a player's output against a **personalized,
role-and-context-conditioned expectation**, not against a league-wide percentile.

### The novel angle (confirmed by literature review)

Public work values football actions in **absolute** terms — xT, VAEP, OBV, Goals Added — or ranks
players against **league-wide** percentiles. Nobody publicly implements a **player-specific,
role-and-context-conditioned baseline** for how much progression or defensive disruption we should
*expect*, then measures over-performance against it. That gap is the whole project.

Concretely: Kanté making 4.2 tackles per 90 is meaningless without knowing that a Leicester
midfielder in a mid-block facing a possession-dominant opponent should be expected to make ~3.1.
The 1.1 difference is the signal. Existing tools give you the 4.2 and a percentile; they don't give
you the 3.1.

### Three layers, built in order

| Layer | Name | What it produces |
|---|---|---|
| 1 | Possession-value backbone | A value for every on-ball action (Δ expected scoring probability) |
| 2 | **PAOE** — Progressive Actions Over Expected | Per-player progression value vs. role-conditioned expectation |
| 3 | **DAOE** — Defensive Actions Over Expected | Per-player defensive disruption vs. role-conditioned expectation |

Layer 1 is a means, not the contribution — it's delegated to `socceraction` where possible. Layers
2 and 3 are the contribution and get the rigor.

### Final deliverable

A Next.js app on Vercel, same spirit as ftaoe.vercel.app: browsable player rankings, filters by
league/season/position, per-player detail views showing actual vs. expected. A methodology paper
follows, written from the `docs/` notes accumulated along the way. Everything reproducible end to
end from a clean clone.

---

## 2. Global constraints (bind every phase)

- **Python 3.11 or 3.12 only.** Pins are load-bearing: `socceraction==1.5.3`, `multimethod<2.0`,
  `numpy<2.0`. See `HANDOFF.md` §3 for why each one exists.
- **Never use socceraction's high-level VAEP facade** (`socceraction.vaep.VAEP`) — its LightGBM and
  CatBoost paths are broken. Low-level API only (`vaep.features` / `.labels` / `.formula`); we own
  every training loop.
- **Reproducible from a clean clone**: fetch → build → train → export → app build. No manual steps,
  no notebook as source of truth. Notebooks are for exploration only.
- **Expectation models never see player identity.** Only role, context, and volume features. A
  player-identity feature would make the model predict the player's own output, collapsing PAOE
  toward zero and destroying the measurement.
- **Cross-validation grouping matters**: group by **match** for Layer 1, by **player** for Layers
  2–3. Ungrouped CV leaks a player's own behaviour into their expectation.
- **Sanity checks are pytest tests** in `/tests`, never one-off notebook eyeballs.
- **Every phase ends**: tests green → docs updated → `CLAUDE.md` status updated → commit → report.
- **License hygiene**: StatsBomb attribution on every public output; Wyscout CC BY 4.0 citation; no
  monetization of StatsBomb-derived outputs (see §7).
- **Derive expected ranges from the data, then assert them.** Two bounds guessed from mental
  arithmetic in Phase 1 were wrong and the data was right. Measure first.

---

## 3. Data (delivered in Phase 1)

### What we have

| Corpus | Coverage | Volume | Role |
|---|---|---|---|
| StatsBomb 2015/16 | PL 380, La Liga 380, Serie A 380, Ligue 1 377, Bundesliga 34 | 1,551 matches, 4.7 GB | Primary: backbone training + rankings |
| Wyscout 2017/18 | All Big-5 + WC 2018 + Euro 2016 | 1,941 matches, 922 MB | Cross-era / cross-provider validation |

Built tables: `spadl_actions.parquet` (5,570,633 actions / 3,492 games), `games.parquet`,
`team_style.parquet` (6,984 rows), `player_match_base.parquet` (43,044 rows / 2,513 players).

### Why this scope

Phase 0 audited every alternative. The findings that determined scope:

- **No legitimate free source has recent-season PL/La Liga event data.** FBref deleted *all*
  advanced data retroactively on 2026-01-20 when Stats Perform terminated their agreement.
  WhoScored has it but its ToS prohibits extraction and it's Cloudflare-gated. Paid feeds
  (Hudl/StatsBomb, Stats Perform) are license-only.
- **StatsBomb open data's 2015/16 seasons are complete and rich** — including pressure events, which
  DAOE depends on and which are absent from most alternatives.
- 2015/16 is a *gift* for validation: the Leicester title season gives unusually strong ground truth
  (Kanté for DAOE, Barcelona's MSN era for PAOE).

The cost is that v1 is a decade old. Accepted deliberately: the contribution is the **method**, the
paper doesn't need current data, and "proven on the most famous title race in Premier League
history" is a better story than a thin current-season version built on ToS-violating scrapes.
Recency is a post-v1 decision (§8).

### Hazards

Eight non-obvious data hazards were discovered in Phase 1 — provider-scoped ids, Wyscout's
`player_id == 0` sentinel, a 58% cross-provider action-density gap, orientation semantics, 95-minute
average match length, phantom post-dismissal position tracking, legitimate zero-minute rows, and
per-period time resets. **All are documented in `CLAUDE.md` and `HANDOFF.md` §5. Read them before
writing analysis code.**

---

## 4. Layer 1 — Possession-value backbone (Phase 2)

**Purpose:** assign every on-ball action a value = change in expected scoring probability, so
progression and disruption can be measured in goal-equivalent units rather than raw counts.

**Approach:** run both models. VAEP is the primary action-value source; xT is the interpretable
zone surface and an independent cross-check. `socceraction` provides both, so this costs little
extra and buys a sanity check on the layer everything else depends on.

### xT (expected threat) — Markov chain, zone-based

- 16 × 12 pitch grid over move actions. Iteratively solve for each zone's value as the fixed point
  of (shoot × score-probability) + (move × destination value).
- Artifact: `models/artifacts/xt_grid.json` plus a heatmap QA plot.
- **Validation:** values must increase monotonically toward the opponent goal; correlate the fitted
  grid against Karun Singh's public 12 × 8 grid (a high correlation means our fit is sane, a low one
  means something's wrong with the action filtering).

### VAEP (valuing actions by estimating probabilities)

- Features via `socceraction.vaep.features` with `nb_prev_actions=3` (an action's value depends on
  the game state it arrives in, so context from prior actions matters).
- Labels via `socceraction.vaep.labels`: `scores` and `concedes` within the next 10 actions.
- Two LightGBM binary classifiers (P(score), P(concede)). **GroupKFold by match** — actions within
  a match are correlated, so ungrouped folds leak.
- Value per action via `socceraction.vaep.formula.value` → `offensive_value`, `defensive_value`,
  `vaep_value`.
- **Validation:** log-loss / AUC / Brier against a naive base-rate baseline, plus reliability
  curves. Calibration matters more than discrimination here — we consume the probabilities as
  quantities, not just rankings.

### Layer 1 sanity checks (as tests)

- 2015/16 top-10 VAEP per 90 (min. 900 minutes) must overlap a curated elite list (Messi, Suárez,
  Neymar tier). If it doesn't, something is broken.
- Completed deep-progression passes must, on average, be valued above own-half sideways passes.
- Season team VAEP totals must correlate with actual goals scored.

### Cross-provider drift

Run the same pipeline on Wyscout 2017/18 and compare action-value distributions (KS statistics).
Given the known 58% action-density gap, expect drift and **document it** in
`docs/methodology-backbone.md` rather than papering over it. Layer 2's cross-era validation depends
on knowing how much of any difference is provider artefact versus real.

---

## 5. Layer 2 — PAOE (Phase 3, novel contribution #1)

**Unit of analysis:** player-match. Aggregate to player-season for reporting.

### Definitions

- **Primary (value-based):** progression value = the backbone's Δ value summed over forward passes
  and carries. This is the headline metric — it weights a line-breaking pass into the box above a
  square ball in midfield.
- **Secondary (count-based):** progressive passes/carries by conventional definitions (into final
  third, into penalty area) for comparability with public metrics. Reported alongside, not instead.

Both defined precisely in `docs/methodology-paoe.md` with unit tests on hand-built action fixtures,
so the definitions are executable rather than prose.

### The expectation model

Predict a player's **expected** progression value in a given match, from context only:

| Feature group | Features |
|---|---|
| Role | `position_group` (GK/CB/FB/CM/W/CF) + `primary_position` (24 detailed StatsBomb positions) |
| Own team style | possession share, field tilt, PPDA, block height |
| Opponent style | same four features for the opponent |
| Opportunity | starting-zone distribution (share of the player's touches by pitch zone) |
| Volume | touch count, minutes played |
| Situation | home/away, minutes by score state |

- **Model:** LightGBM regressor. Consider a two-part formulation (expected count × expected value
  per action) if the single regressor handles the zero-inflated, right-skewed target poorly —
  decide from residual diagnostics, not preference.
- **GroupKFold by player.** Non-negotiable: a player appearing in both train and validation folds
  leaks their own tendency into their own baseline.
- **No player-identity features.** See §2.

**PAOE = actual − expected**, summed to season. Uncertainty via player-match bootstrap (1,000
resamples) → 90% confidence intervals, plus percentiles within position group.

Shared machinery lives in `models/oe_core.py` and is reused by DAOE — one bootstrap implementation,
one aggregation path, tested once.

### Validation battery (`tests/test_paoe.py`)

1. **Split-half stability.** Odd vs. even matches for players with ≥900 minutes. Records the actual
   correlation; hard-fails only if r ≤ 0.2. If PAOE in one half doesn't predict the other half,
   we're measuring noise and must say so.
2. **Known-progressor test.** Messi, Iniesta, Özil, De Bruyne, David Silva, Kroos must land in the
   top decile of PAOE within their position group. This is the "does it pass the eye test"
   check — as a test, not an eyeball.
3. **Residual bias.** Mean over-expected ≈ 0 within every position × team-style bucket. A systematic
   residual by role means the conditioning is incomplete.
4. **Cross-era.** Apply the 2015/16-trained expectation to Wyscout 2017/18 and report rank
   correlation for players present in both. Tests whether the baseline generalizes or is
   season-specific.

### Modeling honesty

The pragmatic implementation is LightGBM with role features. The **rigorous** version is a
hierarchical/mixed-effects model with random effects for player and position — the shape the
Bayes-xG literature uses for shot quality, and arguably the right shape here. We start pragmatic
and **document the tradeoff explicitly** rather than implying LightGBM is the principled choice.
Hierarchical Bayes is the named post-v1 upgrade path (§8).

---

## 6. Layer 3 — DAOE (Phase 4, novel contribution #2)

Same framework applied to defensive events: pressures, tackles, interceptions, recoveries, blocks,
clearances.

### Two architectural facts that must shape the build

**a) SPADL drops pressure events.** StatsBomb's raw events carry 226–363 pressures per match, but
socceraction's SPADL conversion doesn't represent them — `build_team_style.py`'s defensive set is
only `{tackle, interception, clearance, foul, keeper_save}`. Since pressures are the highest-volume
and most informative defensive signal, **Phase 4 must extract pressures directly from raw StatsBomb
events** (`data/raw/statsbomb/events/{game_id}.json`) and join them to `player_match_base.parquet`.
Plan a dedicated extraction step; do not assume SPADL suffices.

**b) DAOE is StatsBomb-only and 2015/16-only.** Wyscout's spec has no pressure events, so the
cross-era validation available to PAOE is **not** available to DAOE in the same form. DAOE stability
must be validated by split-half within 2015/16, and the methodology must state this asymmetry
plainly rather than implying parity between the layers.

### The expectation model

Same architecture and machinery as PAOE (`models/oe_core.py`), with defensive-specific context:

| Feature group | Additions beyond PAOE's set |
|---|---|
| Team pressing | PPDA, block height (already in `team_style.parquet`) |
| Opponent volume | opponent pass volume and zone distribution faced *while the player was on the pitch* |
| Situation | game state (defensive workload differs when leading vs. chasing) |

GroupKFold by player. No identity features. DAOE = actual − expected, bootstrap CIs, position-group
percentiles.

### Validation battery (`tests/test_daoe.py`)

1. **Kanté test.** Kanté must top central-midfield DAOE for 2015/16. This is the single strongest
   ground-truth check available in this dataset — his defensive output that season is about as
   well-established as football analytics facts get.
2. **Pressing forwards.** Suárez, Firmino-types should be over-expected on pressures given their
   team's style.
3. **Split-half stability** and **residual bias by bucket**, as in PAOE.

### The limitation we must not overclaim

**Event data captures defensive *actions*, not defensive *positioning*.** A defender who makes a
pass impossible generates no event and therefore no DAOE credit. This is a known, acknowledged
limitation across the entire field, and DAOE cannot escape it.

We will do better than a disclaimer: a timeboxed (one day) mini-study using **SkillCorner's open
broadcast tracking** (MIT-licensed, 10 matches of 2024/25 A-League) estimating what share of
defensive influence occurs with no nearby event. Not a model — a demonstration that quantifies the
blind spot instead of merely admitting it. Written up in `docs/daoe-limitations.md` and surfaced
prominently in the app's methodology page, not buried.

---

## 7. Deliverable — app and licensing (Phase 5)

### Export

`models/export_app_data.py` produces static JSON the frontend reads — no runtime database:

- Rankings per league-season-position: PAOE, DAOE, components, CIs, percentiles, minutes.
- Per-player detail: actual-vs-expected decomposition, starting-zone map, per-match values.

One command, versioned output, committed to `app/data/` so Vercel builds are hermetic.

### Frontend

Next.js App Router + TypeScript on Vercel, statically generated from the exported JSON.

- **Rankings page:** league / season / position / minutes filters, sortable columns, CI whiskers
  (over-expected without uncertainty invites over-reading small differences), position-group
  percentile context.
- **Player detail:** actual vs. expected bars per component, pitch-zone start map, plain-language
  methodology tooltips.
- **Methodology page:** how the expectation is built, what it conditions on, and the DAOE
  positioning limitation stated up front.

Load the `dataviz` and frontend design skills at build time rather than improvising chart styling.

### Licensing constraints on shipping

- **StatsBomb open data is non-commercial.** Clause 1.2.2 bars commercially exploiting the data or
  derived analysis; clause 1.4 requires crediting the StatsBomb logo on published output. Public
  sharing of analysis is explicitly permitted. **So: free public research tool with attribution =
  compliant. Monetization = not compliant** without a license.
- **Wyscout 2017/18 is CC BY 4.0** — commercial use permitted with attribution (Pappalardo et al.
  2019). If this ever needs to be commercial, the Wyscout-trained path is the one that can be.
- Both obligations recorded in `docs/data-licenses.md` and must appear in the app footer.

---

## 8. Phase plan and status

Detailed per-phase task lists live in `docs/roadmap.md` (the tracker) and, at execution time, in a
per-phase plan under `docs/superpowers/plans/`. Summary:

| Phase | Scope | Status |
|---|---|---|
| 0 | Data audit — what exists, what's licensed, which libraries work | ✅ complete |
| 1 | Environment + data foundation (fetch, SPADL, context tables) | ✅ complete 2026-07-29 |
| 2 | Layer 1 backbone: xT grid + VAEP, score the corpus, drift check | ← next |
| 3 | Layer 2: PAOE definitions, expectation model, CIs, validation battery | |
| 4 | Layer 3: DAOE incl. raw-event pressure extraction + limitations study | |
| 5 | Export pipeline + Next.js app + Vercel deploy | |
| 6 | Hardening: one-command reproduction, docs, paper skeleton, tag v1.0 | |

**Working method:** each phase gets a detailed plan written before code
(superpowers:writing-plans), executed task-by-task with a fresh implementer and a review per task
(superpowers:subagent-driven-development), and a verification gate before any completion claim.
Phase 1 validated this approach — reviews caught a fetch script that aborted multi-GB jobs on one
DNS blip, a Wyscout layout socceraction couldn't read, inflated red-card minutes with two
goalkeepers misclassified as midfielders, and two defects in the plan itself.

### Post-v1 backlog (explicitly out of scope for v1)

- **Recent seasons** — WhoScored under a private-research posture (PAOE yes, DAOE only partial since
  Opta has no pressure event), or a paid StatsBomb/Opta license if the output ever goes commercial.
- **Hierarchical Bayesian expectation models** — partial pooling across players and positions; the
  rigorous version of Layers 2–3.
- **360 / freeze-frame features** where available; tracking-based DAOE extension.
- **More leagues** — Serie A and Ligue 1 rankings are nearly free once the pipeline exists (their
  2015/16 data is already downloaded and converted).

---

## 9. Risks and open questions

| Risk | Assessment |
|---|---|
| PAOE/DAOE turn out to be noise | The stability tests are designed to detect exactly this. If split-half r is low, we report that honestly rather than shipping a metric that doesn't replicate. This is the single biggest scientific risk. |
| Expectation model is under-conditioned | Residual-bias-by-bucket tests catch systematic role effects. If they fail, add features or move to the hierarchical formulation. |
| DAOE's positioning blind spot undermines the metric | Cannot be solved with event data. Mitigation is quantification (SkillCorner study) plus prominent disclosure. |
| socceraction is dormant and could break | Already pinned. Budget for vendoring `spadl` + `vaep` modules if a dependency forces an upgrade. |
| v1 data is a decade old | Accepted; the contribution is the method. Recency is a separate post-v1 decision. |
| Cross-provider drift confounds cross-era validation | Measured explicitly in Phase 2.6 before it's relied on in Phase 3.5. |

### Decisions still owned by Kevin

1. Scope confirmation: v1 = 2015/16 PL + La Liga, Wyscout 2017/18 as validation era.
2. Backbone pool: pooled Big-5 2015/16 (recommended) vs. PL + La Liga only.
3. Whether Serie A / Ligue 1 rankings ship in v1 (cheap, since the data is already built).
4. Whether the app ever needs to be commercial — that answer determines whether the StatsBomb path
   is viable long-term or the Wyscout/paid path becomes necessary.
