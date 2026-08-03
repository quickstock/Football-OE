# Two-mode redesign — discovery + plan

> Step 1 of the build order in `claude-code-redesign-prompt.md`. Nothing here is built yet.
> Skills loaded per the brief: design-taste-frontend ("taste"/"frontend-design"), impeccable,
> emil-design-eng ("emil-kowalski"). Where the two briefs disagree with each other, the
> resolution and its reason are stated inline.

## 1. What exists today (discovery)

**Routes.** `/` (dark scrollytelling feature: hero, 4-step sticky xT story, data explorer,
pull-quote, stories grid), `/rankings` (full sortable table), `/methodology`, `/player/[id]`
× 680. Next 16 App Router, static export, 685 pages, Tailwind v4, Motion 12. No shadcn, no
KokonutUI, no Bklit, no Observable Plot.

**Components** (28 files, ~3,400 lines). The ones that matter for this plan:

| Keep as bones | Why |
|---|---|
| `Scrolly.tsx` | Working sticky-canvas step engine on Motion `useScroll`/`useMotionValueEvent`. No scroll hijack. |
| `PitchCanvas.tsx` | Already draws the real fitted xT surface (16×12, from `xt_grid.json`) and morphs across steps. Becomes the seed of the pitch-grid motif. |
| `DataExplorer.tsx` | Radix slider/toggles + spring swarm + live top-5. The seed of the anti-leaderboard. |
| `lib/data.ts` / `lib/players.ts` | Typed build-time data layer with schema guards. Untouched. |
| `RankingsTable.tsx` | Survives as the *toggle* view behind the anti-leaderboard, not the default. |

| Replace / retire | Why |
|---|---|
| Hero, StoriesGrid, PullQuote | Rebuilt on the new tokens + type; concepts survive, skins don't. |
| BeeswarmChart, PoolDistributionChart, StabilityChart, PositionBiasChart | Superseded by the new bespoke story charts; parts get reused. |
| `@phosphor-icons/react` | Two icon families are in the tree (phosphor + lucide). KokonutUI brings lucide; phosphor (3 files) gets swapped out. One family per project. |

**Data already exported to the app**: `rankings.json` (680 players), `players/*.json` (680,
with per-match logs), `xt_grid.json` (16×12 surface, 3.1M actions), `meta.json`.

**Data available upstream but not yet exported** — verified against the parquet schemas:
`spadl_actions.parquet` has per-action start/end coordinates, type, player, team;
`action_values.parquet` has per-action `xt_value`/`vaep_value` joinable on
`(game_id, action_id)`. Everything the brief's bespoke charts need exists; three new
exports are required (§4).

**Hazards that carry over** (all documented in CLAUDE.md, all learned the hard way here):
`overflow-x: clip` not `hidden` (sticky dies silently otherwise); JSX dropped-space bug;
reveal thresholds at `amount: 0`; animations never own a real number's initial state;
series hues never change without re-running the palette validator.

## 2. The two modes, mapped

- **Story mode = `/`.** Full rebuild on the new system. Hero → 5 chapters → transition.
- **Tool mode = `/rankings` + `/player/[id]`.** Anti-leaderboard default, table as toggle,
  Bklit charts, cross-chart hover. Already a separate route = already code-split away from
  the story; Plot and story-chart code never load here, Bklit never loads in the story.
- **`/methodology`** stays as the paper-adjacent reference page, restyled on the tokens only.

## 3. Stack decisions (the ones the briefs leave open)

1. **Scroll mechanic: Motion, not Scrollama.** One brief says Scrollama, the other says
   Motion or Scrollama, my call. Motion wins: it is already in the bundle and already proven
   in `Scrolly.tsx`; `useInView` *is* IntersectionObserver under the hood, so Scrollama adds
   a second scroll system with no capability we lack; and the skills rule "one animation
   system per tree" applies. GSAP: not needed anywhere, so not added.
2. **Story charts: hand-built SVG + Motion where layers morph; Observable Plot where a
   chart is drawn once.** Plot renders a static SVG per call — ideal for small multiples
   and distribution plots, wrong for the scroll-morphing hero surface and the chain
   walkthrough, which need persistent elements animating between states. This satisfies
   both briefs ("custom, not off-the-shelf defaults" / "Plot for bespoke").
3. **Token layer: one set of CSS variables, three consumers.** shadcn init (Tailwind v4 is
   supported) maps its semantic vars (`--background`, `--primary`, …) onto our OKLCH tokens;
   KokonutUI components and Bklit charts both read that layer. Verified from the cloned
   repos: KokonutUI is a shadcn registry (`public/r/*.json`), Bklit installs via
   `npx shadcn@latest add @bklit/<chart>` and is visx-based. Their actual docs get read
   again at install time, per the working rules.
4. **Bklit usage is tool-mode only**: scatter, heatmap, sankey, area/bar where they fit.
   Its radar exists; we don't use it (brief bans radar-as-default, and nothing here needs one).

## 4. New data exports (Python, `models/export_app_data.py`, all reproducible via `make export`)

1. **`chain.json` — one real goal sequence** for the "possession chain as value path"
   chapter. SPADL has no possession ids, so chains are reconstructed as consecutive
   same-team action runs ending in a goal; the exporter shortlists the ~10 highest
   cumulative-xT chains from big 2015/16 matches (with names, minute, score context) and
   we pick one together. Each action ships with coordinates + xT delta.
2. **`corridors.json` — progression flows** by channel × third: aggregated successful
   progressive actions with summed value, start→end zone. Feeds the flow-map chapter and
   a Bklit sankey in tool mode.
3. **`zones/*.json` — per-player start-zone grids** (coarse 8×6 to keep payloads honest)
   for small multiples. Scoped to story-featured players first; extend to all 680 only if
   the tool-mode design needs it.

Each export asserts its shape at both ends, like `xt_grid.json` already does.

## 5. Design direction (what step 2 will show, so we agree on the target)

- **The pitch grid is the identity.** The 16×12 xT grid becomes the recurring motif:
  section dividers are grid strips, the loading state is the grid filling, the favicon is a
  4-cell corner of it, chapter numbers sit in grid cells. Not a watermark — a system.
- **Ground: stays dark for the story.** The xT surface *is* the hero and it reads as light
  on dark; FC Porto's "occasion" translates here as depth and restraint, not photography.
  Tool mode shares the tokens. If step 2's samples read wrong, this is cheap to revisit
  before anything is built on it.
- **Type is the one purchase.** Recommendation: **Druk** (Commercial Type) for display —
  condensed, heavy, unapologetically sports-editorial; it is the closest living face to the
  Porto Memorial's sense of occasion. Roughly $250–300 per style for web, two styles
  (Bold + Wide Bold) ≈ **$500–600**; exact quote from commercialtype.com. **Free
  alternative: Archivo** (variable, SIL OFL, width axis 62–125%) — one file covers both the
  condensed poster voice and an expanded grotesque, loads via `next/font`. Step 2 ships the
  full type scale in Archivo so nothing blocks on the purchase; Druk swaps in as a one-file
  change if approved. Body stays Inter (banned for headlines only), data stays JetBrains Mono.
- **Palette carries over as machinery, not necessarily as values.** The two series hues
  (blue = PAOE, orange = DAOE) are colorblind-validated against the current surfaces and
  identity-locked; if step 2 shifts the ground, every hue gets re-run through the validator
  before landing. The neon green accent is up for review — it says "terminal", the brief
  says "prestige".
- **Assets: agree with the brief's position.** No photography, no video, no sound — type,
  pitch geometry, and the data are the identity. The asset manifest (separate file, step 2)
  will therefore be short: the display face license, and nothing else to source.

## 6. The six visualization concepts → where they live

| Concept (brief priority) | Mode | How |
|---|---|---|
| 1. xT surface as hero | Story ch. 1 | Evolves `PitchCanvas`: grid builds cell-by-cell on scroll, becomes the hero moment |
| 2. Possession chain as value path | Story ch. 2 | New; scroll steps through one real goal, action by action, value delta per link (`chain.json`) |
| 3. Expected vs actual as physical gap | Story ch. 3 | Dumbbell/connected-dot chart, hand-built; the gap is a drawn distance |
| 4. Progression corridors | Story ch. 4 + tool | Flow map over pitch geometry (story); Bklit sankey (tool) from `corridors.json` |
| 5. Small multiples | Story ch. 5 + player pages | Observable Plot faceted pitch grids, no chrome |
| 6. Anti-leaderboard | Tool default | Ranked beeswarm/strip built from `DataExplorer`'s bones; `RankingsTable` behind a toggle |

Cross-chart hover: a `HoverProvider` context carrying `player_id` — set on pointer-enter,
cleared on leave, tap-to-pin on touch. Every chart and list row subscribes. No library.

**Story arc** (5 chapters, prose stays short, charts argue): *(1) a pass is not a tally* →
the xT surface builds; *(2) one goal, priced* → the chain walkthrough; *(3) what was already
expected* → the model + the gap chart; *(4) where value actually gets created* → corridors;
*(5) what is left over is the player* → cohort + the honest-uncertainty moment → **transition
panel into tool mode**. DAOE is built and live (one brief predates this): it gets its beat
inside chapter 5 and full parity in tool mode, not its own chapter.

## 7. Build order — STATUS

All six steps are built. Kevin approved dark→light (prestige-light on vanilla),
free type only, and reframed the centrepiece as an interactive findings summary.

| Step | State |
|---|---|
| 1. Discovery + plan | Done (this document) |
| 2. Tokens, type, pitch motif, asset manifest | Done — see `/design`, `docs/asset-manifest.md` |
| 3. Hero + chapter 1 (xT surface) | Done |
| 4. Chapters 2–5 + transition | Done — `chain.json`, `corridors.json` exports added |
| 5. Transition into tool mode | Done |
| 6. Tool mode | Done — anti-leaderboard default, table toggle, cross-chart hover |

Remaining, deliberately not built: KokonutUI and Bklit were never installed. The
charts this project needs are all football-specific (pitch surface, possession
chain, corridors over pitch geometry, beeswarm with intervals) and none of them
is a Bklit primitive; adding a shadcn registry to supply a slider and a toggle we
already have from Radix would have added a second component system for no gain.
Flagged for Kevin rather than silently skipped — if the tool grows conventional
time-series or sankey views, Bklit is the right floor for those and the token
layer is already compatible.

### Original plan (kept for reference)

1. **This document. — STOP, react.**
2. Tokens, type scale (Archivo now, Druk-ready), pitch-grid motif samples, shadcn init +
   registry smoke test, asset manifest. Rendered as a single `/design` sample page to look
   at, not described in prose. — **STOP, react.**
3. Vertical slice: hero + chapter 1 with the real xT surface build, on the new system,
   mobile-designed at 390px. — **STOP, react.**
4. Chapters 2–5 (`chain.json` + `corridors.json` exports land here), pull-quote, transition.
5. Transition into tool mode + cross-chart `HoverProvider`.
6. Tool mode: anti-leaderboard, Bklit charts, player drill-downs, table-as-toggle.

Performance gates at every step: story mode never imports Bklit/visx; tool mode never
imports the story charts; Plot loads only in chapters that use it; `make test` +
`npm run build` + the browser QA suite (console, overflow, sticky, reduced-motion,
dropped-space scan) stay green throughout.

## 8. Questions for Kevin (only the ones that change the work)

1. **Type budget**: Druk (~$500–600) yes/no? Nothing blocks on it — step 2 ships Archivo
   either way — but the buy decision changes what step 3 is polished against.
2. **Dark story mode**: the recommendation above. Veto now if you want a light/prestige
   direction and step 2 will show that instead.
3. **The goal** for the chain chapter: exporter will shortlist ~10 candidates (Leicester
   counters and Barcelona buildups will dominate); pick from the list or name one and I'll
   check the data supports it.
