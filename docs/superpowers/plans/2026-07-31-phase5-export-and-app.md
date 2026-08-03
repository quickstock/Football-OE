# Phase 5 — Export Pipeline + Next.js App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Ship a public, browsable app on Vercel that ranks Premier League and La Liga players by PAOE and DAOE against role-and-context-conditioned baselines — with uncertainty visible, limitations stated up front, and licence obligations met.

**Architecture:** A Python export step writes versioned static JSON into `app/data/`, committed to the repo so Vercel builds are hermetic and need no runtime database. A Next.js App Router site statically generates every page from that JSON. No API routes, no server-side data fetching, no runtime dependency on the Python side.

**Tech Stack:** Python 3.11 (export), Next.js App Router + TypeScript + Tailwind, deployed on Vercel.

---

## Global Constraints

- **Reproducible from a clean clone**: `make data && make backbone && make paoe && make daoe && make export`, then `npm run build`. No manual steps.
- **The committed JSON is the app's only data source.** No runtime database, no API routes, no fetching at request time.
- **Licence obligations are not optional.** StatsBomb open data is **non-commercial** and requires the **StatsBomb logo** on published output (user agreement clause 1.4). Wyscout 2017/18 is **CC BY 4.0** and requires attribution to Pappalardo et al. 2019. Both must appear in the footer of every page. See `docs/data-licenses.md`.
- **Never publish a number without its uncertainty.** Over-expected metrics invite over-reading small differences; every ranking row carries a 90% confidence interval.
- **Sanity checks are pytest tests** for the export step, and type-checked components on the frontend.
- Every phase ends: tests green → docs updated → `CLAUDE.md` updated → commit → report.

---

## What the data actually looks like (measured 2026-07-31)

| Source | Rows | Notes |
|---|---|---|
| `paoe_player_season.parquet` | 3,051 | 24 columns; StatsBomb 1,388 + Wyscout 1,663. Carries PAOE, the opportunity variant, the cross-era variant, CIs, percentiles. |
| `daoe_player_season.parquet` | 1,388 | 14 columns. StatsBomb only — Wyscout has no pressure events. |
| Players in **both** layers | **1,388** | Exactly the StatsBomb qualifying pool (≥900 minutes). |
| **Publishable cohort (PL + La Liga)** | **680** | 336 Premier League + 344 La Liga, per `config.RANKING_TARGETS`. |

Full cohort by competition depends on the attribution rule, because **35 of the 1,388 qualifying
players appear in more than one competition** (mid-season transfers between leagues). Measured
counts for PL + La Liga: last appearance 667, mode 679, **dominant by total minutes 680**, any
appearance 694.

**Use dominant-by-total-minutes.** It is the same grouping `daoe_player_season.parquet`'s own
`percentile_competition` was computed over, so a player's exported league label and their exported
within-league percentile stay coherent. Labelling a player "Premier League" while their percentile
was ranked within La Liga would be incoherent, and an earlier draft of this plan said 667 purely
because it used `.last()` — an artifact of row order, not a rule.

**Confidence intervals are on the SEASON TOTAL, not the per-90 rate.** The rankings display per-90; the interval must be converted consistently or displayed against the total. Decide once, in the export, and document it — displaying a season-total interval beside a per-90 point estimate would be wrong.

---

## Five constraints these metrics place on the UI

These come from the validation work and are **not** stylistic preferences. Getting them wrong would publish misleading rankings.

1. **DAOE must be ranked within league, never pooled.** The league feature corrects the mean per-competition offset (0.2409 sd → 0.0553) but not the tail: the pooled top 10 is still Serie A and Ligue 1 heavy (Marco Crimi 18.81/90) while the Premier League list is impeccable. `daoe_player_season.parquet` already carries `percentile_competition` for exactly this.
2. **PAOE must be compared within position group, never across.** PAOE systematically under-predicts wingers (W/high +6.400 SE, all three winger buckets positive), so a winger's PAOE is not comparable to a centre-back's. This is a known, tested, unfixed property — three candidate fixes were tried and none moved it.
3. **Neither metric is a rating.** PAOE measures progression; DAOE measures defensive volume. Cavani is bottom-20 on PAOE and that is correct — he is a poacher. The UI must never imply a combined "best player" ordering.
4. **A low DAOE is weak evidence of anything.** Event data records defensive actions, not positioning, so a positionally excellent defender who is rarely required to act ranks low without that meaning anything. `docs/daoe-limitations.md` says this at length and the app must surface it, not bury it.
5. **The opportunity-conditioned PAOE variant is secondary.** It is less stable (0.517 vs 0.698 split-half) and answers a different question. Label it as a per-touch efficiency view wherever it appears, never as the headline.

---

## File Structure

| File | Responsibility |
|---|---|
| `models/export_app_data.py` | **NEW.** Reads the two season parquets, writes versioned JSON to `app/data/`. The only bridge between Python and the frontend. |
| `tests/test_export_app_data.py` | **NEW.** Task 1. |
| `app/data/*.json` | **NEW, COMMITTED.** Rankings and per-player detail. |
| `app/` (Next.js) | **NEW.** App Router, TypeScript, Tailwind. |
| `app/app/page.tsx` | Rankings — the landing page. |
| `app/app/player/[id]/page.tsx` | Per-player detail, statically generated. |
| `app/app/methodology/page.tsx` | How the metrics work and what they do not mean. |
| `app/components/` | RankingTable, CIWhisker, PositionFilter, MetricToggle, AttributionFooter. |
| `Makefile` | **MODIFY.** Add an `export` target. |
| `docs/methodology-app.md` | **NEW.** Task 6 — what shipped, and the UI decisions the metrics forced. |

---

## Task 1: Export pipeline

**Files:** Create `models/export_app_data.py`, `tests/test_export_app_data.py`. Modify `data/config.py`, `Makefile`.

**Produces**, all under `app/data/`:
- `meta.json` — schema version, build timestamp, corpus description, counts, licence strings.
- `rankings.json` — one row per publishable player-season (**667**, PL + La Liga), carrying both metrics, per-90 values, CIs, within-position and within-competition percentiles, minutes, matches, team, position.
- `players/{player_id}.json` — per-player detail: actual vs expected for both layers, the component breakdown (progression counts, defensive event types), and per-match values.

- [ ] **Step 1: Decide and document the CI convention.** The stored intervals are on season totals. The UI shows per-90. Convert the interval to per-90 by dividing by minutes and multiplying by 90 — the same linear transform applied to the point estimate — and **state in `meta.json` that intervals are per-90 and bootstrap-derived at 90%**. Add a test asserting the exported interval still contains the exported point estimate after conversion.
- [ ] **Step 2: Restrict to `config.RANKING_TARGETS`** (Premier League + La Liga). Assert the exported count is **680** using dominant-by-total-minutes attribution; if it differs, stop and report rather than shipping a different cohort.
- [ ] **Step 3: Join the two layers on `player_id`**, StatsBomb provider only. All 1,388 qualifying players appear in both, so an inner join must not drop anyone — assert that.
- [ ] **Step 4: Include `percentile` (within position group) for PAOE and `percentile_competition` for DAOE**, per constraints 1 and 2 above. Do **not** export a pooled DAOE percentile as the primary field.
- [ ] **Step 5: Versioned output.** `meta.json` carries a `schema_version` integer; the frontend asserts it at build time so a schema change cannot silently ship a broken page.
- [ ] **Step 6: Tests** — exported row count is 680; every CI contains its point estimate; every percentile in [0, 100]; no NaN or null in required fields; the JSON round-trips; `schema_version` present; licence strings present and non-empty.
- [ ] **Step 7: Commit the JSON.** It is data, but it is *derived, small and versioned*, and committing it is what makes Vercel builds hermetic. Confirm total size is reasonable (expect well under 10 MB) and report it.

---

## Task 2: Next.js scaffold

- [ ] Scaffold App Router + TypeScript + Tailwind in `app/`. Static export only — no API routes, no server-side fetching.
- [ ] A typed data layer that reads `app/data/*.json` at build time and **fails the build** if `schema_version` does not match what the components expect.
- [ ] `AttributionFooter` on every page, carrying the StatsBomb logo and the Wyscout CC BY 4.0 citation. **Build this in Task 2, not last** — it is a licence obligation, and the easiest way to ship a violation is to leave it to the end.
- [ ] Load the `dataviz` and a frontend design skill before writing chart or layout code rather than improvising styling.

---

## Task 3: Rankings page

- [ ] Sortable table over the 680 publishable players: name, team, position, minutes, PAOE/90, DAOE/90, each with its 90% interval.
- [ ] **CI whiskers rendered inline**, not just numbers — the visual is what stops a reader over-reading a 0.01 difference.
- [ ] Filters: competition, position group, minimum minutes.
- [ ] **Metric toggle, not a combined score.** PAOE and DAOE are separate orderings and the UI must never compute a blended rank.
- [ ] Percentile context shown **within position group** for PAOE and **within competition** for DAOE, labelled as such.
- [ ] A persistent one-line caveat near the table header: these measure progression and defensive volume against a role baseline, not overall quality.

---

## Task 4: Player detail page

- [ ] Statically generated per player (`generateStaticParams` over the 680).
- [ ] Actual vs expected bars for both layers, with the interval.
- [ ] Component breakdown: progression counts (final-third entries, box entries) and defensive event types (pressures, counterpressures, recoveries, duels, …).
- [ ] Per-match scatter so a reader can see consistency versus one big game.
- [ ] Plain-language tooltips: what "expected" conditions on, and what it deliberately does not.

---

## Task 5: Methodology page

- [ ] Plain-language explanation of the over-expected idea and what each layer conditions on.
- [ ] **The limitations, up front rather than at the bottom**: DAOE's positioning blind spot (`docs/daoe-limitations.md`), PAOE's winger bias, the fact that neither is a rating, and that the corpus is 2015/16.
- [ ] Link to the methodology docs in the repo.
- [ ] Full attribution and licence text.

---

## Task 6: Deploy

- [ ] `vercel` preview build; verify the live preview **in a real browser** with Playwright — not just a successful build.
- [ ] Check: the footer attribution renders, the CI whiskers render, filters work, a player page loads, and the methodology page is reachable from the landing page.
- [ ] Lighthouse sanity pass.
- [ ] **Kevin reviews the preview before production.** Do not promote to production without that.
- [ ] Update `CLAUDE.md`, `docs/roadmap.md`, `README.md`, `HANDOFF.md`; write `docs/methodology-app.md`; commit; report.

---

## Risks

| Risk | Mitigation |
|---|---|
| Shipping a StatsBomb licence violation | Attribution footer built in Task 2, not last; non-commercial framing checked at Task 6. |
| A reader reading PAOE across positions | Percentiles are within position group; the caveat is persistent, not a tooltip. |
| A reader treating DAOE as defensive quality | `docs/daoe-limitations.md` surfaced on the methodology page and linked from every DAOE column header. |
| Schema drift between export and frontend | `schema_version` asserted at build time; the build fails rather than the page rendering wrong. |
| The 2015/16 corpus reading as current | Corpus and season stated in `meta.json` and displayed in the header, not buried. |
