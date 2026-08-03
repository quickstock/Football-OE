# Football OE — handoff

## Current numbers (2026-08-03) — supersede every figure quoted below

The phase log further down is a DATED RECORD and is deliberately not rewritten:
each entry is what was measured at the time. Where it disagrees with this table,
this table wins, and [`docs/claims-ledger.md`](docs/claims-ledger.md) wins over
both — it is generated from committed artifacts by
`models/build_claims_ledger.py`.

| Claim | Current | Previously quoted |
|---|---|---|
| StatsBomb games (scored) | **1,946** | 1,551 |
| Wyscout games | **1,938** | 1,941 |
| SPADL actions | **6,342,340** | 5,570,633 |
| Backbone FITTED on | **1,517** | 1,551 (and the whole corpus) |
| Player-match rows | **55,144** | 43,044 |
| PAOE season rows | **3,160** | 3,051 |
| Qualifying player-seasons | **1,504** | 1,388 |
| Published cohort | **679** (PL 336, La Liga 343) | 680 (PL 336, La Liga 344) |
| PAOE split-half r | **0.6956** | 0.6979 |
| PAOE raw ceiling | **0.8652** | 0.8600 |
| PAOE opportunity split-half | **0.4905** | 0.552 |
| DAOE split-half r | **0.8201** | 0.8125 |
| Cross-era r (n) | **0.5446** (712) | 0.5340 (733) |
| PAOE R², published / opportunity | **0.3963 / 0.5405** | 0.396 / 0.538 |
| Kanté cohort | **85** | 86 |
| Kanté DAOE rank / value | **4 of 85 / 10.575** | 4 of 86 / 10.860 |
| xT vs Karun, Pearson | **0.99560** | 0.9955 |
| VAEP AUC, scores / concedes | **0.8162 / 0.8010** | 0.8166 / 0.8033 |

**Two corrections to how figures were measured, not just to their values:**

1. **Reliability is now measured at the season grain, scoped to the published
   cohort.** It was measured per player over the whole corpus, which interleaved a
   player's Big-5 2015/16 matches with World Cup 2018-2024 and ISL 2021/22 matches
   inside the same odd/even halves. The superseded player-grain figures
   (0.6942 PAOE,
   0.8083 DAOE) are kept in
   `validation_metrics.json` for comparison.

2. **The training pool grew 1.25×, not 2.51×.** The earlier figure compared the new
   two-provider total against the old StatsBomb-only training pool. Not like for
   like.

**Calibration by regime** (the generalisation finding; predicted / observed):
fitted Big-5 **0.9995**,
held-out tournaments **1.0315**,
held-out ISL **0.8076** on scoring and
**0.6510** on conceding.

Written for whoever (human or AI) picks this up next. Read this, then `CLAUDE.md`
(conventions + hazards), then the specific `docs/methodology-*.md` for whatever
you are touching. **Verify before you trust:** everything below was true at the
last commit, but code and data on disk are the authority, not this file.

---

## 1. What this project is

A football analytics project that measures players against a **personalised,
role-and-context-conditioned expectation** rather than a league-wide percentile.
Companion to Kevin's NBA project *Overexpected* (overexpected.com).

Three layers, all built:

| Layer | What it is | Key output |
|---|---|---|
| **1. Possession-value backbone** | xT (16×12 Markov grid) + VAEP (LightGBM). Every on-ball action priced as a change in scoring probability. | `action_values.parquet` — 5,570,633 actions |
| **2. PAOE** | Progressive Actions Over Expected. Actual progression minus what a comparable player would produce. **Novel contribution.** | `paoe_player_season.parquet` |
| **3. DAOE** | Defensive Actions Over Expected. Same framework on 8 defensive event types. **Novel contribution.** | `daoe_player_season.parquet` |

**Corpus:** StatsBomb open data, 2015/16, Big-5 leagues (1,551 matches) for
training; rankings published for **Premier League + La Liga = 680 players**.
Wyscout 2017/18 used only for cross-era validation.

**Deliverable:** a two-mode Next.js site — a scroll-driven story front door, and
a dense analytics tool — deployed on Vercel, plus a methodology paper later.

---

## 2. Current state (2026-08-02)

**Branch `phase5-export-and-app`, 23 commits ahead of `master`. NOT MERGED.**
Merging is Kevin's call and has not been requested.

- `make test` → **366 passed, 1 xfailed** (the xfail is deliberate — see §5)
- `npm run build` → clean, **686 static pages**
- Deployed preview (behind Vercel Deployment Protection, not public):
  `https://app-4swu1clgy-quickstock-s-projects.vercel.app`

Phases 0–5 complete. Phase 6 (frontend) went through **three full redesigns** at
Kevin's direction — see §6, because the history explains constraints that look
arbitrary otherwise. Phase 7 (hardening, `make all`, paper skeleton, v1.0 tag)
has not started.

---

## 3. How to run it

```bash
make venv      # pinned Python 3.11 venv — the pins are load-bearing, see CLAUDE.md
make test      # 366 offline tests
make data      # fetch raw + build processed tables, in dependency order
make backbone  # fit xT + VAEP, score the corpus
make paoe      # progression aggregates → PAOE + bootstrap CIs
make daoe      # defensive events → DAOE + CIs
make export    # write app/data/*.json   ← the ONLY bridge to the frontend
cd app && npm run dev     # or npm run build for the static export
```

`models/export_app_data.py` is the single bridge between Python and the
frontend. It writes `meta.json`, `rankings.json`, `players/{id}.json` (680),
`xt_grid.json`, `chain.json`, `corridors.json`. **Never hand-place a file in
`app/data/`** — if the app reads it, the exporter must produce it, or a clean
clone breaks.

---

## 4. The site

Two modes that share a design system and behave completely differently.

### Story mode — `/`
Scroll-driven narrative. Five chapters:

1. **The surface** (`ChapterSurface`) — the real fitted xT grid inks column by
   column as you scroll. Sticky canvas.
2. **The chain** (`ChapterChain`) — one real goal, action by action. Chelsea v
   Everton, min 63: Terry wins it, six touches move it nowhere, then Fàbregas's
   pass (+0.058) and Costa's carry (+0.210) are **99.5%** of the move's value.
   Sticky canvas.
3. **The gap** (`ChapterGap`) — expected vs actual as a dumbbell, so the metric
   is a drawn distance. Position group switchable.
4. **Corridors** (`ChapterCorridors`) — value by third × channel over pitch
   geometry, three measures that deliberately disagree.
5. **Findings** (`ChapterFindings`) — the centrepiece. Five findings, one shared
   canvas, reader picks. Two of the five are things the model gets wrong.

Then `Transition` hands off to tool mode.

Chapters 1–2 are scroll-driven; 3–5 are reader-driven (toggles/tabs). Deliberate:
the first two build one object each, which scroll does well; the last three answer
questions the reader chooses between, which scroll does badly.

### Tool mode — `/rankings`
`ToolMode` → **anti-leaderboard**: the beeswarm is the DEFAULT view, the sortable
table is the toggle. Filters in one row scope both. `HoverProvider` gives
cross-chart brushing (hover a list row → its dot highlights, and vice versa;
tap-to-pin for touch). CI drawn for the hovered player only.

Also `/player/[id]` (680 pages), `/methodology`, `/design` (the design system
rendered as a real page — internal reference).

### Design system
- **Theme locked light.** Vanilla ground `#f6f3e9`. No dark mode, no toggle.
- **Type, all free (SIL OFL):** Archivo (display, variable `wdth` axis — narrowing
  to `wdth 78` gives the condensed poster cut, which is why no licensed face was
  bought), Inter (body), JetBrains Mono (every figure).
- **Data hues:** PAOE `#2a78d6` blue, DAOE `#e6602c` orange. **Validated 5/5** on
  the dataviz colourblind checker against both surfaces.
- **Pitch grid is the identity motif** — one `PitchGrid` component draws every
  appearance, all the same 16×12 geometry the xT surface is fitted on.

---

## 5. Things that will bite you

These are all measured, not theoretical. Full list in `CLAUDE.md`.

### Data hazards
- **`team_id`/`player_id` are provider-scoped, no crosswalk.** Always filter by
  `provider` before aggregating.
- **Wyscout uses `player_id == 0` as a sentinel.** Filter it out.
- **SPADL drops pressure events entirely** — 47.9% of all defensive events.
  Anything defensive must read raw StatsBomb JSON.
- **Match length is ~95 min, not 90.** Never assume 11 × 90.
- **`time_seconds` restarts each period.** `action_id` is the canonical order key.
- **Zero-minute player rows exist and are legitimate.** Guard every per-90 divide.
- **Cross-provider transfer fails for penalties** — exclude them from any
  Wyscout-based player comparison.

### Frontend hazards (all found by real-browser QA; none surfaced by build/tsc/tests)
- **`overflow-x: hidden` on html/body silently kills `position: sticky`.** Use
  `overflow-x: clip`. This broke the scrollytelling canvas with no error anywhere.
- **Turbopack/SWC drops JSX text-node leading spaces** after inline markup —
  shipped "caused bybeing". Use explicit `{' '}`. Detect by scanning *rendered*
  output, not source.
- **Never let an animation own a real number's initial state.** A count-up put
  `+0.000` in the static HTML while the whisker beside it said `+0.375`.
- **Reveal thresholds must be `amount: 0`.** A viewport-ratio threshold never
  fires for content taller than the viewport and leaves sections permanently blank.
- **Beeswarm lane spacing must be derived**, not fixed, or dense swarms overflow
  their plot box.
- **Chromium serializes computed colours as `oklch()`** — regexing three numbers
  out of `getComputedStyle` gives nonsense. Paint into a 1×1 canvas for real hex.

### Statistical constraints — do NOT violate these in any UI
1. **PAOE percentiles are within position group, never pooled.** The model
   systematically under-predicts wingers (+6.4 SE, three fixes failed). Recorded
   as a known defect, marked `xfail(strict=True)` in the suite. That xfail is
   the deliberate one; do not "fix" it.
2. **DAOE percentiles are within league, never pooled.** The league feature
   corrects the mean, not the tail.
3. **Never combine the two layers into one score.** They measure different things.
4. **Every point estimate ships with its CI.** ~48% of the cohort has a PAOE
   interval containing zero — they are not measurably different from baseline.
5. **DAOE measures defensive *volume*, not quality.** Event data records actions,
   never positioning. A low DAOE is weak evidence of anything.
6. **Series colours are identity-locked.** Re-run
   `dataviz/scripts/validate_palette.js` before touching either hue.

### Methodology decision worth understanding
The expectation models deliberately **exclude touch volume and zone occupancy**,
even though including them fits better (R² 0.538 vs 0.396). They make the metric
*worse*: split-half stability drops 0.708 → 0.552 and known elite progressors fall
out of the top decile. Touches are partly *caused by* being good — the bad-control
problem. This was decided on measured evidence and should not be revisited casually.

---

## 6. Redesign history (why the frontend looks like it does)

Phase 6 was rebuilt three times, each at Kevin's explicit direction:

1. **Editorial light** — rejected: "not aesthetic", too dashboard-like.
2. **Dark immersive scrollytelling** (neon on `#0a0b0e`) — rejected: I had copied
   overexpected.com too literally, and Kevin wanted an interactive-feature format.
3. **Current: prestige-light two-mode** — driven by two briefs Kevin wrote
   (`claude-code-redesign-prompt.md`, `football-project-design-brief.md`) and a
   plan at `docs/redesign-plan.md`.

Kevin's stated preferences, which are settled: **free assets only** (he rejected a
~$500 display face), **prestige-light on beige/vanilla**, and the centrepiece
chapter should **interactively summarise the findings**.

**Not installed, deliberately:** Bklit and KokonutUI, despite being named in the
brief. Every chart here is football-specific (pitch surface, possession chain,
corridors over pitch geometry, beeswarm with intervals) and none is a Bklit
primitive; adding a shadcn registry for a slider and a toggle already covered by
Radix would be a second component system for no gain. Flagged to Kevin, not
silently skipped. If conventional time-series or sankey views appear later, Bklit
is the right floor and the token layer is already compatible.

---

## 7. How Kevin wants you to work

From `~/CLAUDE.md` and repeated in practice:

- Conversational, like a sharp colleague. Lead with the answer.
- **No em dashes.** No filler, no hedging, no padding.
- If something is wrong or weak, say so.
- Surgical changes. Fix root causes. One correct path, no fallbacks.
- **Report outcomes faithfully** — failing tests reported as failing.
- Verify in a real browser before claiming frontend work is done. This project has
  a hard-won record of defects that only surfaced that way.
- Effort calibration: high reasoning for design/planning/debugging; subagents and
  mechanical work get medium or low.

There is a Playwright QA harness in the session scratchpad (`verify.mjs` — checks
console errors, horizontal overflow at 4 widths, dropped-space regressions, sticky
pinning, reduced-motion). Rebuild something equivalent if you do frontend work; it
has caught real bugs every single time it ran.

---

## 8. Pick up here

**Phase 7 — hardening + ship v1.0.** Nothing is blocked.

1. **One-command reproduction** (`make all`) from clean clone.
2. **Favicon + `og:image`**, generated from the pitch motif — the only open items
   in `docs/asset-manifest.md`. Everything else needs no sourcing.
3. **Paper skeleton** from the `docs/methodology-*.md` files.
4. **Merge `phase5-export-and-app` → `master`** (Kevin's call).
5. **Promote to production** (`vercel deploy --prod`) — Kevin's call. Preview is
   deliberately behind Deployment Protection. To check whether a deploy is public,
   `curl` **without** `-L` and look for a 302 to `vercel.com/sso-api`; following
   redirects returns 200 from Vercel's own login page and is easy to misread as
   "the site is live". That mistake has been made here before.

**Kanté figures — resolved 2026-08-02, recorded so it is not re-litigated.** There
were two figures in the docs that looked contradictory and are not: they measure
different things, and both are correct.

| Measure | Kanté's rank | Value |
|---|---|---|
| **DAOE per 90** (the over-expected metric) | **4 of 86** PL central midfielders | 10.860 |
| **Raw all-8-defensive-actions per 90** | **1 of 86** | 51.7 |
| **Pressures alone per 90** | **4 of 86** | 25.1 |

The raw-event-set figure is the argument for targeting all eight event types
rather than pressures alone; the DAOE figure is the validation result. The only
genuine error was a stale cohort size — `docs/methodology-daoe.md` said "1st of
85" in one paragraph and "1 of 86" in another, and the app's methodology page
repeated the 85. Verified against `daoe_player_season.parquet` and
`player_match_defensive.parquet`: the qualifying cohort is **86** PL central
midfielders at the ≥900-minute threshold. Both stale spots fixed.
