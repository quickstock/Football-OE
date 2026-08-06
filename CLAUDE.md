# Football OE — Possession Value + Over-Expected Framework

Companion project to Overexpected (ftaoe.vercel.app, NBA free throws). Same philosophy applied
to football: measure players against a **personalized, role-and-context-conditioned expectation**,
not against league-wide percentiles.

## The three layers

1. **Possession value backbone** — xT (Markov, zone-based) and/or VAEP (ML action-value) so every
   on-ball action is valued as a change in expected scoring probability. Delegated to
   `socceraction` if the Phase 0 library audit confirms it's solid; we don't reimplement xT out of pride.
2. **PAOE** — Progressive Actions Over Expected. Expected progressive count + possession-value
   contribution per player, conditioned on position/role, team style, starting-zone distribution,
   touch volume. PAOE = actual − expected. This is the novel contribution.
3. **DAOE** — Defensive Actions Over Expected. Same framework on pressures, tackles, interceptions,
   recoveries, blocks, clearances; conditioned on position, team pressing style (PPDA/block height),
   opponent pass volume, game state. Known limitation (document, don't overclaim): event data
   captures defensive *actions*, not *positioning*.

Final deliverable: Next.js app on Vercel (rankings, filters, per-player actual-vs-expected detail)
plus a methodology paper later. Everything reproducible from a clean clone: fetch → train → export
JSON/parquet → frontend reads it.

## Repo layout

```
/data       raw + processed data (gitignored), fetch/audit scripts that reproduce it
/models     training scripts, one per layer, independently runnable
/notebooks  exploration only, never the source of truth
/app        Next.js frontend (Vercel)
/docs       methodology notes written as we go (feeds the paper)
/tests      validation + sanity checks (incl. known-player checks, e.g. elite progressors must rank high on PAOE)
```

## How to run

```bash
make venv      # pinned Python 3.11 venv (see Environment below — pins are load-bearing)
make test      # offline test suite
make data      # fetch raw data + build all processed tables, in dependency order
make backbone  # fit xT + VAEP, score the corpus, measure cross-provider drift
make paoe      # progression aggregates, Wyscout base, expectation models, PAOE + CIs
make daoe      # defensive events from raw JSON, aggregates, expectation model, DAOE + CIs
make export    # write app/data/*.json for the frontend (then `cd app && npm run build`)
```

- Phase 0 audit (standalone, stdlib only, runs on system Python 3.9): `python3 data/audit_statsbomb.py`
- All outputs land in `data/raw/`, `data/processed/`, `data/audit_output/` — gitignored and reproducible.

## Environment (do not "modernise" these pins)

Python **3.11 or 3.12 only** — created from `/opt/homebrew/bin/python3.11`. System `python3` is
3.9.6 and too old. Each pin was verified necessary in the Phase 0 audit:

- `socceraction==1.5.3` — dormant upstream (last release Aug 2024); treat as frozen
- `multimethod<2.0` — 2.x removed `overload`, which socceraction's `pandera<0.18` needs (upstream #914)
- `numpy<2.0` — socceraction uses `np.string_`, removed in numpy 2 (upstream #898)
- Python 3.13 fails outright (`lxml<5` has no 3.13 wheels)

**Never use socceraction's high-level VAEP facade** (`socceraction.vaep.VAEP`) — its LightGBM and
CatBoost paths are broken with current library versions. Only the low-level API
(`vaep.features` / `.labels` / `.formula`) is permitted; we own every training loop.

## Data state (Phase 1 complete)

| Artifact | Contents |
|---|---|
| `data/raw/statsbomb/` | 1,946 matches, 5.6GB — upstream-mirroring layout, read by `StatsBombLoader(getter="local")` |
| `data/raw/wyscout/` | 1,941 downloaded / 1,938 usable, 966MB — **flat** layout, read by `PublicWyscoutLoader(root=..., download=False)` |
| `data/processed/spadl_actions.parquet` | 6,342,340 actions / 3,884 games, both providers (3 games quarantined, see hazards) |
| `data/processed/games.parquet` | 3,884 games |
| `data/processed/team_style.parquet` | 6,984 rows (2 per game): possession share, field tilt, PPDA, block height |
| `data/processed/player_match_base.parquet` | 55,144 rows / 1,946 games: minutes, positions |
| `data/processed/vaep_features/{statsbomb,wyscout}.parquet` | 568 canonical VAEP features + `scores`/`concedes` labels, 3,882,595 + 2,459,745 rows |
| `data/processed/action_values.parquet` | 6,342,340 per-action values: `p_scores`, `p_concedes`, `offensive_value`, `defensive_value`, `vaep_value`, `xt_value` |
| `data/processed/wyscout_player_match_base.parquet` | Phase 3 — 50,587 rows / 1,826 games / 2,570 players: minutes, coarse role (`GK`/`DF`/`MD`/`FW`) |

**Scored and fitted are different sets** (2026-08-02, Kevin's call — men's pool only; the 1,310-match
women's pool is a separate decision):

| | matches | what it is |
|---|---|---|
| `config.STATSBOMB_TARGETS` | 1,946 | everything converted and **scored** |
| `config.BACKBONE_TRAIN_POOL` | 1,517 | what xT and VAEP are **fitted** on |
| `config.RANKING_TARGETS` | 760 matches → **679 published player-seasons** | what **publishes** (PL + La Liga 2015/16) |

The fitted pool is Big-5 club 2015/16 (PL 380, La Liga 380, Serie A 380, Ligue 1 377). The other 429
matches — Indian Super League 2021/22 (115) and six international tournaments (WC 2018/2022, Euro
2020/2024, AFCON 2023, Copa América 2024, 314) — are scored by a model that never saw them, the same
arrangement Wyscout has always had here.

**Why held out rather than pooled:** rankings publish PL + La Liga 2015/16, so the price of a pass
should be calibrated to that football rather than averaged with a World Cup knockout six years later.
The additions are not a bigger sample of the same thing — tournaments carry different base rates
(assembled squads, knockout caution, extra time) and the ISL is a different standard. Held out, those
429 matches are a **generalisation test** instead of a 1.25× bump in training rows, which is both a
stronger claim and a falsifiable one. `make backbone-compare` fits both arms and evaluates them on
the same held-out Big-5 games (the pooled arm has those games removed from its own training rows, or
it would be scored on what it trained on).

**1. Bundesliga 2015/16 was REMOVED** from the pool: its 34 matches are Bayer Leverkusen in 100% of
them, so a single-club archive had been sitting inside the training data all along.

**Careful with "×N bigger" claims.** The training pool went 1,551 → 1,946 = **1.25×**, and the fitted
pool is 1,517. An earlier note in this file said 2.51×, which came from comparing the new
two-provider total (3,887) against the old StatsBomb-only training pool (1,551). Not like for like.

## Data hazards (learned the hard way — respect these)

- **`team_id` / `player_id` are provider-scoped with no crosswalk.** Always filter by `provider`
  before aggregating on an id. `build_team_style.py` asserts no cross-provider collision.
- **Wyscout uses `player_id == 0` as a sentinel** (16,154 rows in SPADL; also 8 occurrences in
  `formation.substitutions[].playerIn` across the 5-league corpus). Filter it out when aggregating
  players.
- **Wyscout DOES ship lineups — an earlier documented assumption here was wrong.** Every club-league
  team-match in `matches_{league}.json`'s `teamsData[team_id].formation` has an 11-player `lineup`,
  a `bench`, and `substitutions` (`playerIn`/`playerOut`/absolute-match-minute) — confirmed at
  **100% coverage** (3,652/3,652 team-formations across the four Big-5 leagues + Germany). Built
  into `wyscout_player_match_base.parquet`. Two things to know before touching it again:
  (1) `formation`'s own `redCards`/`yellowCards` fields are **not reliable dismissal FLAGS** (not a
  0/1 count) — confirmed every non-"0" value is instead a string holding the dismissal MINUTE
  (e.g. `"70"`, `"93"`), never a plain count like `"1"`. So dismissal minutes come **primarily**
  from `events_{league}.json` tags **1701** ("red card") / **1703** ("second yellow card"),
  converting `eventSec` via the same period-restart rule as SPADL's `time_seconds`
  (`minute = eventSec/60` for `1H`, `45 + eventSec/60` for `2H`) — `formation`'s field is used only
  as a documented fallback for the one row where no tagged event exists (see
  `wyscout_player_match_base.parquet`'s build script). (2) `formation.substitutions` is
  occasionally the literal **string `"null"`**, not JSON `null`/`[]` — iterating over it silently
  yields characters instead of raising unless normalized first.
- **Action density differs ~58% across providers** (StatsBomb ~2003 actions/game vs Wyscout ~1270),
  so raw per-game counts are not cross-provider comparable — normalise per-90 or by share.
- **StatsBomb lineups keep tracking sent-off players** under a phantom post-dismissal position.
  Playing time and `primary_position` must be truncated at the `cards` dismissal timestamp, or
  minutes inflate (~30 min mean) and position groups corrupt (goalkeepers became midfielders).
- **`play_left_to_right` orientation is load-bearing**: every action sits in the ACTING team's
  attacking frame. PPDA's asymmetric thresholds (`< 63` opponent frame, `> 42` team frame) follow
  from this and are mutation-tested — a swap silently inverts every pressing metric.
- **Match length is ~95 min, not 90** (mean 95.0, std 2.9). Never assume 11 × 90 for reconciliation;
  use the structural invariant `team_minutes ≈ 11 × match_length`, adjusted for dismissals.
- **SPADL `time_seconds` restarts each period** — deriving a match's end requires period offsets,
  and should be cross-checked against raw `"Half End"` events rather than itself.
- **4 StatsBomb player-match rows legitimately have `minutes == 0`** — stoppage-time cameos and one
  substitute sent off 28 seconds after coming on (Migliaccio, game 3879644: on 75:13, red card
  75:41). These are correct, not bugs. But **any per-90 calculation must guard the zero
  denominator** or it produces inf/NaN. Later phases apply a minutes threshold anyway (≥900 min
  for stability checks), which incidentally excludes them — do not rely on that accidentally.
  **Wyscout has the same shape of hazard, at larger scale: 29 rows in `wyscout_player_match_base.parquet`
  have `minutes == 0`** (14 from the late-entry clamp — a substitute whose recorded minute exceeds
  the events-derived match_length by a small amount, Wyscout has no independent final-whistle
  oracle to correct this the way StatsBomb's "Half End" events do — plus 15 from rounding a
  sub-0.5-minute cameo down to 0). The same per-90 zero-denominator guard applies to both providers.

### Added in the story-mode rebalance (2026-08-04) — all five found by looking at the page

- **A reveal that owns a real number will ship that number wrong, and this has now happened
  TWICE.** `CountUp` did it with text; `ChapterGap` then did it in SVG, animating the filled
  "actual" dot from the expected position with `whileInView`. Measured on the built
  `out/index.html`: **all 8 rows shipped `gap drawn = 0.00px`** and 8 of 10 connectors were
  zero-length — on the one chapter whose entire argument is that the gap IS the metric. The rule
  is no longer a comment, it is `app/lib/useOffscreenReveal.ts`: it arms only when the element is
  offscreen at mount and reduced motion is off, which forces the caller to render the truth by
  default. **Use the hook. Do not hand-roll `initial`/`whileInView` on anything carrying a value.**
- **`initial opacity 0` + `whileInView` gates content on a scroll event that many renderers never
  fire.** Full-page screenshots, print, and crawlers that run JS once get blank bands. A full-page
  capture showed all of chapter one as an empty column beside the pitch, and the ending section
  the same. Both were unwrapped. A reveal must enhance an **already-visible** default —
  `amount: 0` is not sufficient, because the event still has to happen.
- **Stepped or tabbed content must render every panel, not just the active one.** Converting the
  chain chapter to a step control silently cut five of its six prose blocks out of the static
  export. Inactive panels are now `hidden`: still in the HTML for crawlers, out of the
  accessibility tree for everyone else.
- **A QA-harness needle must be VISIBLY rendered, not merely present.** `verify.mjs` reads
  `document.body.innerText`, which excludes `hidden` subtrees. The `/` needle was
  "Progressive Actions", which moved into a hidden beat, and the check went red — correctly. Point
  needles at something on screen at first paint, and power-check them against another route.
- **SPADL's `result` is not reader-facing truth.** `chain.json`'s opening interception carries
  `result: "fail"` while the player then dribbles the ball out of his own box with it, so a
  readout rendering it printed "interception · fail" at the head of a move that ends in a goal.
  Show the action type and the value; do not surface `result` to a reader without checking what it
  means for that action type.

### Frontend hazards (added in Phase 6 — all three found by real-browser QA, not by tests)

The build being green and the types checking proves nothing about any of these. Open the page.

- **A viewport-*ratio* reveal threshold never fires for content taller than the viewport.**
  `whileInView` with `viewport={{ amount: 0.3 }}` around the ~680-row rankings table left the
  entire section at `opacity: 0` permanently — 30% of it can never be on screen at once.
  `components/Reveal.tsx` now hard-codes `amount: 0`; don't reintroduce a ratio.
- **Turbopack/SWC silently drops the leading space of a JSX text node** that follows an inline
  element or expression, so `<em>caused by</em> being` ships as `caused bybeing` and
  `{threshold.toFixed(1)} is` ships as `0.2is`. Structurally identical lines a few paragraphs
  apart behaved differently, so don't reason about when it applies: **write `{' '}` explicitly**
  wherever a space between markup and prose is load-bearing. Detect regressions by scanning the
  *rendered* output (`</em>` or a digit glued to a letter), not the source.
- **Never let a reveal animation own a real number's initial state.** `CountUp` initialised its
  display to 0, so the exported static HTML carried `+0.000` as a player's headline
  actual-minus-expected figure while the CI whisker's own `aria-label` two nodes away said
  `+0.375`. Crawlers, no-JS readers and anything scraping text got the wrong number. The true
  value must be the default; motion arms only when the element is offscreen at mount, so a reader
  already looking at it never sees a placeholder. This is a data-integrity rule on this project,
  not a polish preference.
- **Don't pass multi-child JSX as a component prop.** Handing `ActualExpectedPanel` a ready-made
  `<span>{icon}{text}</span>` as its `title` made React treat the two children as a dynamic array
  and log a missing-`key` warning *against the panel's own file*, where no list exists. Pass the
  icon as its own prop and let the component compose static JSX.
- **Chromium serializes computed colors in `oklch()`,** so scraping `getComputedStyle(...)` and
  regexing out three numbers yields nonsense (`oklch(98.5% 0 0)` read as `#620000`, a dark red, for
  a near-white page). To get a real hex, paint the value into a 1x1 canvas and read the pixel back.
  This matters because the palette validator takes hex surfaces.
- **`overflow-x: hidden` on html/body silently disables `position: sticky`** for every descendant.
  It makes those elements a scroll container, and the scrollytelling canvas simply scrolled away
  with no error anywhere — its viewport offset tracked the scrollbar 1:1. Use **`overflow-x: clip`**,
  which contains the same horizontal overflow without establishing a scrollport. Marked
  load-bearing in `globals.css`; do not swap it back.
- **`transform-style: preserve-3d` gives absolutely-positioned children their own 3D plane.** A
  border/background child of a tilting card rendered as a bright ghost outline offset from the
  card. Put the surface on the transforming element itself and let children flatten.
- **A beeswarm needs its lane spacing derived, not fixed.** With a constant gap the dense middle of
  a 680-point swarm produces enough lanes to overflow the plot box and run dots through the axis
  labels. Assign lanes first, then divide the available height by the lanes actually used.
- **The app's figures must agree with each other.** The whisker labels, the static HTML and the
  rendered DOM are three views of one number; the count-up bug was caught only by diffing them.
  Worth re-checking whenever a display component gains state.

### Added with the men's corpus expansion (knockout football)

Adding six international tournaments put extra time and penalty shootouts into the corpus for the
first time. Four defects followed, none of which league football could expose. All four are now
caught by tests that run in seconds rather than 20 minutes into a rebuild.

- **Penalty shootouts are not football and must never reach SPADL.** 25 matches, 241 shootout
  penalties. They add ~7 min of phantom match length to every per-90 denominator in those games
  (Colombia v England: 133.2 → 140.4), and `vaep.formula` applies a fixed **0.792453** scoring prior
  to `shot_penalty`, so a shootout reads as a run of near-certain chances. The VAEP labels are worse:
  they look 10 actions ahead, which inside a shootout means "did someone score later in the
  shootout". Dropped at the one provider-agnostic boundary (`build_spadl._convert_game`). **Extra
  time (periods 3-4) is real football and is kept.**
- **StatsBomb fires `Half End` for period 5 too.** The SPADL-derived and raw-JSON match lengths exist
  to cross-check each other, and both sum per-period durations — so on shootout games they would have
  **agreed while both were wrong**. Both now skip period 5. Two views agreeing is not evidence when
  they share an assumption.
- **Lineup `cards[].time` is rendered at a fixed two-character minute width.** A dismissal at minute
  111 is written `"11:21"`, one at 124 as `"12:55"`. Nothing marks them as truncated, so read
  literally they place the send-off in the opening quarter-hour and the span truncation then discards
  every minute the player actually played. Big-5 league football never reaches this (its highest
  dismissal minute is 98). **Dismissal instants come from the card EVENTS**, whose `minute`/`second`
  are not width-limited — the same rule Wyscout already needed, for the same reason. Measured across
  the corpus: 460 dismissals agree within 1s, 5 differ, all 5 are the truncation.
- **`Secondary Striker` is a 25th position string** (16 spells, World Cup only). Mapped to CF on
  StatsBomb's own evidence: their `position_id` ordering runs strictly back-to-front and it is 25,
  immediately after the forward block (22-24); the players carrying it are Cavani, Gómez, Seferović.
- **Three Wyscout games have a whole team-period in the wrong coordinate frame** — pre-existing, not
  caused by any of the above. Teams change ends at half time and socceraction's Wyscout converter
  does not always apply it. The tell is that **defensive actions sit further upfield than attacking
  ones** (game 2058004, Spain v Russia: def_x 74.8 vs att_x 33.4), and that team's *successful*
  penalty is at x 11.55 instead of ~94. `build_spadl._drop_misoriented_games` quarantines any game
  with a team-period of ≥3 shots averaging `start_x` < 45, which is physically unambiguous — you
  cannot shoot three times from your own half. **`def_x > att_x` was tried first and rejected**: it
  also flags StatsBomb team-periods where a side made 12 tackles and 300 dribbles and the means
  differ by 2 units. 3 of 3,887 games (0.08%); the quarantine refuses to write if it ever wants more
  than 0.5%.
- **The shootout fix EXPOSED that last one rather than causing it.** Shootout penalties at x≈94 had
  been dragging one bad game's shot mean above the frame guard's threshold. The previous corpus
  silently contained all three mis-oriented games. Removing a masking artefact is how latent data
  bugs surface; expect the next corpus change to do the same.

### Added in Phase 4

- **SPADL drops pressure events entirely** — confirmed by count, not assumption: 34,175 pressures
  over 120 PL games appear in raw JSON and none in SPADL. Pressures are **47.9%** of all defensive
  events, so anything defensive must read `data/raw/statsbomb/events/*.json` directly.
- **Thresholds must be scale-free or noise-aware.** Two set by analogy in this project were wrong:
  an absolute residual-mean bound copied across targets differing 193x in scale, and a 0.02-sd
  bucket-bias bound that sat *below* the sampling-noise floor. Use `|residual| / target_std`, and
  compute bucket standard errors **cluster-aware** (n = distinct players, since player-matches are
  clustered within player).
- **Pooled cross-league rankings need a league feature**, and even then only the mean is corrected.
  Publish within competition.

### Added in Phase 3

- **Wyscout DOES ship lineups** — 100% coverage, with `substitutions` minutes and per-player
  `redCards`. Earlier docs claimed otherwise and that claim was wrong. But **`formation.redCards`
  is broken as a flag while reliable as a minute**: second-yellow dismissals read `redCards="0"`
  with the minute hiding in `yellowCards`. Dismissal times come from event tags **1701/1703**,
  whose `eventSec` **restarts each period** while substitution minutes are absolute — so second
  halves need `+45` or every dismissal looks first-half.
- **Wyscout `player_name` is a SHORT name** ("L. Messi") against StatsBomb's full legal names.
  Cross-provider matching on it yields **2 players**; use `player_name_full` (decoded
  `firstName`+`lastName`) **and fold accents**, which yields 733.
- **Wyscout roles are 4 coarse codes** `{GK, DF, MD, FW}` against StatsBomb's 6 groups. Measured
  crosswalk: CB→DF, CF→FW, GK→GK all 100%, CM→MD 97.9%, FB→DF 95.0%, **W splits 55/43 MD/FW**.
- **Never feed an expectation model a component of its own target**, and beware features that are
  *caused by* the thing being measured — see the conditioning decision above.

### Added in Phase 2

- **The stored SPADL parquet is in the ACTING-TEAM frame, but socceraction's VAEP feature
  transformers need the FIXED home-team frame.** `fs.play_left_to_right` re-orients an entire
  game-state window onto the frame of the team performing the *most recent* action, so
  acting-team input mixes frames inside one window and corrupts every delta feature (`dx_a01`,
  `space_delta`, …). xT is the opposite — it consumes the stored frame directly, with no
  transform. Always go through `models/backbone_frames.py`; never call an orientation function
  directly.
- **`fs.gamestates(actions, 3)[0]` IS the input DataFrame, and `fs.play_left_to_right` mutates it
  in place.** Compute labels before building features, and hand the transformers a copy.
- **`socceraction.vaep.labels`' own-goal branch is dead code on our corpus.** Own goals are
  `bad_touch` + `owngoal` in both providers (134 StatsBomb, 168 Wyscout), not `shot` + `owngoal`.
  `models/vaep_labels.py` owns the fixed version — proven bit-identical to upstream on
  own-goal-free games — without which 134 of 4,093 StatsBomb goals (3.3%) go unlabelled.
- **`scipy.interpolate.interp2d` is importable but raises `NotImplementedError`** (removed in
  SciPy 1.14; we run 1.17.1). So `ExpectedThreat.interpolator()` and `rate(use_interpolation=True)`
  are dead — a third broken socceraction path after the facade's LightGBM and CatBoost. Always
  pass `use_interpolation=False` and own any resampling.
- **`action_id` is the canonical order key**, not `time_seconds` (which has ties and restarts each
  period). `vaep.labels` and `vaep.formula` use positional shifts, so they must be called **per
  game on a clean `RangeIndex`** — use `backbone_frames.load_game_actions`. `vaep_labels` now
  rejects a multi-game frame outright, because `pd.concat(..., ignore_index=True)` produces a
  clean RangeIndex and would otherwise leak labels across the seam.
- **Cross-provider transfer fails for penalties.** `vaep.formula` applies a fixed 0.792453 scoring
  prior to `shot_penalty`, but Wyscout records penalties across a wide coordinate spread
  (`start_x` std 14.62 vs StatsBomb's 0.11 — many are not at the spot), so the StatsBomb-trained
  model predicts 0.303 mean P(score) on them versus 0.775, and every Wyscout penalty is debited
  about half a goal (mean `vaep_value` −0.492 vs −0.019). Open play transfers cleanly. This is
  0.027% of Wyscout actions but concentrated on penalty takers, so **Phase 3 must exclude
  penalties from any Wyscout-based player comparison.**
- **Nine `player_id`s carry more than one name string**, so name substrings must be long enough
  to resolve uniquely: bare `"Suárez"` matches six players with ≥900 minutes and bare `"Silva"`
  matches 34. Also, **Kanté is stored as `N''Golo Kanté` with a doubled apostrophe** — `"N'Golo"`
  matches zero rows, which will bite the Phase 4 Kanté test.
- **`fs.goalscore` columns carry no `_a0` suffix** — they are `goalscore_team`,
  `goalscore_opponent`, `goalscore_diff`.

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

## Status & decisions

- **2026-07-27 — Phase 0 (data audit) done.** See `docs/phase0-data-audit.md` for the full
  coverage report (StatsBomb open data, FBref, Understat, soccerdata, socceraction, WhoScored).
  Key facts: StatsBomb open data has full 2015/16 seasons for PL, La Liga, Serie A (380 each)
  and Ligue 1 (377), all with pressures + position labels; La Liga adds the Barcelona-centric
  2004/05–2020/21 archive; 3,961 open-data matches total. **FBref deleted ALL advanced data
  retroactively on 2026-01-20** (Opta agreement terminated) — the FBref-aggregates fallback is
  dead. Wyscout's public 2017/18 Big-5 dataset (Pappalardo et al.) is the only other free
  full-season PL+La Liga event corpus (no pressures though). No free source has recent-season
  PL/La Liga event data. `socceraction` 1.5.3: use Python 3.11/3.12, pin `multimethod<2.0`,
  `numpy<2`, use the low-level VAEP API (facade's lightgbm/catboost paths broken).
  `soccerdata` 1.9.1 needs Python ≥3.10.
- **2026-07-28 — Phase 0 addendum.** Checked 12 community repos Kevin found + a "free football
  data" survey; none fill the event-data gap (mostly student projects, World-Cup-only, or
  `hudl/open-data` = `statsbomb/open-data` renamed after the Hudl acquisition, same data).
  Two real findings: (1) **StatsBomb open data's license (read directly from LICENSE.pdf)
  forbids commercial exploitation** — public research/portfolio use is fine with StatsBomb
  credit, monetization is not, without a real license; (2) **Wyscout 2017/18 confirmed CC BY 4.0**
  on the actual events.zip file via the figshare API — commercial-use-friendly, promotes it from
  "validation-only" to a real backbone candidate. SkillCorner opendata (MIT) now ships 10
  matches of 2024/25 Australian A-League, not the Big-5 2019/20 sample often cited — useful only
  as a small tracking-data check for the DAOE positioning-limitation section. Full detail in the
  `docs/phase0-data-audit.md` addendum.
- **2026-07-29 — Phase 1 (environment + data foundation) COMPLETE.** Branch
  `phase1-data-foundation`, 7 tasks, all reviewed. Exit criteria met: `make test` 79 green,
  `make data` reproduces every artifact in dependency order, all four parquets present, StatsBomb
  counts match the Phase 0 audit exactly, no data committed. Plan:
  `docs/superpowers/plans/2026-07-28-phase1-data-foundation.md`.
  Reviews caught real defects worth remembering: a fetch script that aborted multi-GB jobs on one
  DNS blip; a Wyscout layout socceraction couldn't read; red-card minutes inflated in ~90% of
  dismissal rows with two goalkeepers misclassified as midfielders; and two of my own plan defects
  (a test that let a silently-zeroed provider pass, and a reconciliation test that validated
  minutes against the same function that produced them).
- **2026-07-30 — Phase 2 (possession-value backbone) COMPLETE.** Branch
  `phase2-possession-value-backbone`, 8 tasks, every one reviewed. `make test` 146 green,
  `make backbone` reproduces every artifact. Plan:
  `docs/superpowers/plans/2026-07-29-phase2-possession-value-backbone.md`. Full method and
  measured results: `docs/methodology-backbone.md`.
  **Delivered:** `data/processed/action_values.parquet` (5,570,633 per-action values),
  `vaep_features/{statsbomb,wyscout}.parquet` (568 canonical features + labels), and committed
  artifacts `xt_grid.json`, `xt_metrics.json`, `vaep_metrics.json`, `backbone_drift.json`,
  `vaep_feature_names.json` plus two QA PNGs. Boosters are gitignored (reproducible).
  **Headline numbers:** xT 16×12 monotone toward goal across all 16 x-bands, centre lanes 3.82×
  wide lanes, Pearson 0.9955 vs Karun Singh's public grid. VAEP out-of-fold (GroupKFold by
  match): `scores` AUC 0.8166, log-loss 0.04716 vs 0.05984 baseline, Brier skill 0.1467, mean
  predicted 0.01083 vs observed 0.01084; `concedes` AUC 0.8033, 0.01380 vs 0.01644, Brier skill
  0.0585. Top-10 VAEP/90 is Bale, Messi, Ibrahimović, Di María, James Rodríguez, Boufal, Suso,
  Mahrez, Pastore, Agirretxe — Messi rank 2 of 1,388.
  **Reviews caught defects that would have reached a paper.** The most serious: the methodology
  doc's VAEP metrics table was *fabricated from memory* rather than read from
  `vaep_metrics.json` — five of six cells wrong, including a `concedes` figure that read as "the
  model is worthless" when the real improvement over baseline is 16%. Also: two sanity tests had
  no statistical power (a constant `vaep_value` scored r = 0.8755 and passed the team-goals
  check; the GroupKFold leakage test passed with plain ungrouped `KFold` substituted); adding
  `is_unbalance=True` left all 9 model tests green because they only read a committed JSON; and
  the acting-frame guard paired one game's actions with another game's `home_team_id`, so it
  could never fire.
- **2026-07-30 — Phase 3 (PAOE, Layer 2) COMPLETE.** Branch `phase3-paoe`, 8 tasks, every one
  reviewed. `make test` 260 green, `make paoe` reproduces everything. Plan:
  `docs/superpowers/plans/2026-07-30-phase3-paoe.md`; method and results:
  `docs/methodology-paoe.md`.
  **Delivered:** `paoe_player_season.parquet` (3,051 player-seasons with PAOE, 90% bootstrap CIs
  and position-group percentiles), `player_match_progression.parquet` (43,044 x 40),
  `wyscout_player_match_base.parquet` (50,587 rows — Wyscout DOES ship lineups), plus
  `models/oe_core.py` which Phase 4's DAOE reuses unchanged.
  **PAOE replicates.** Split-half r = **0.6979** against a raw-progression ceiling of 0.8600
  (hard-fail was 0.2). Residual bias: worst of 18 position x possession buckets is -0.0043 against
  a 0.02 tolerance. Cross-era: **r = 0.5340 over 733 players** matched into Wyscout 2017/18.
  Known progressors: 4 of 6 in the top decile, 6 of 6 in the top half; Messi 1/233.
  **The key decision, made on measured evidence:** conditioning on touch volume and zone occupancy
  makes the model fit better (R2 0.538 vs 0.396) and the metric *worse* (split-half 0.552 vs
  0.708; 2 of 6 known progressors top-decile vs 4 of 6). Touches and zones are partly *caused by*
  being a good progressor, so conditioning on them subtracts a player's own quality from their own
  baseline — the bad-control problem, with `touches` alone at 50.5% of the opportunity model's
  gain. **Published PAOE therefore conditions on role, team style, score state and minutes only**;
  the opportunity-conditioned variant ships as a secondary per-touch efficiency view.
- **2026-07-31 — Phase 4 (DAOE, Layer 3) COMPLETE.** Branch `phase4-daoe`, 6 tasks, all reviewed.
  `make test` 342 green + 1 deliberate xfail. Plan: `docs/superpowers/plans/2026-07-30-phase4-daoe.md`;
  method: `docs/methodology-daoe.md`; blind spot: `docs/daoe-limitations.md`.
  **Delivered:** `defensive_events.parquet` (1,051,463 events extracted from raw JSON — SPADL
  drops pressures, which are 47.9% of the set), `player_match_defensive.parquet` (43,044 x 51),
  `daoe_player_season.parquet` (1,388 player-seasons with CIs and within-league percentiles).
  **DAOE is more repeatable than PAOE**: split-half **0.8125** vs 0.6979, and far less sensitive
  to conditioning (0.814-0.819 across four variants vs PAOE's 0.552-0.708). **Kanté ranks 4 of 86**
  PL central midfielders (1 of 86 on raw defensive actions); all five curated pressing forwards
  land top-quartile.
  **A league feature was required.** Without it, mean DAOE/90 ran Bundesliga +1.14 to La Liga
  -1.03, a 0.2409 sd spread that put Serie A and Ligue 1 players atop the pooled table. Adding
  `competition_name` cuts it to 0.0553 sd. It corrects the mean, not the tail — **rankings publish
  within league**.
  **Two PAOE defects surfaced by Phase 4's new tests and deliberately left visible:** PAOE's
  per-competition spread is 0.4625 sd (barely inside the 0.5 bound, no league feature), and PAOE
  **systematically under-predicts progression for wingers** (W/high +6.418 SE, all three winger
  buckets positive and monotonic) — which explains why 12 of its top 20 are wingers. Marked
  `xfail(strict=True)`, recorded for a Phase 3 revisit, not fixed inside Phase 4.
- **2026-07-31 — Phase 5 (export + app) BUILT, not yet deployed.** Branch `phase5-export-and-app`.
  `make test` 361 green + 1 xfail; `npm run build` clean, **684 static pages**. Plan:
  `docs/superpowers/plans/2026-07-31-phase5-export-and-app.md`; what shipped and why:
  `docs/methodology-app.md`.
  **Delivered:** `models/export_app_data.py` → committed `app/data/` (meta + rankings + 680 player
  files, 5.5 MB), and a Next.js App Router + TS + Tailwind static export with a rankings page,
  680 player pages and a methodology page.
  **Publishable cohort is 680** (PL 336 + La Liga 344), not 667 — 35 qualifying players appear in
  more than one competition, so the count depends on the attribution rule. Dominant-by-total-minutes
  is used because it matches the grouping `percentile_competition` was computed over.
  **Deployment is the remaining step and needs Kevin's review before production.**
- **2026-07-31 — Phase 6 (frontend redesign) COMPLETE, preview deployed.** Branch
  `phase5-export-and-app` (continued). `make test` 366 passed + 1 xfail; `npm run build` clean at
  684 pages; palette re-validated 6/6 in both modes; no horizontal overflow at 390/768/1024/1440
  in either theme. Preview is behind Vercel Deployment Protection; production promotion is still
  Kevin's call.
  **Delivered:** an editorial/journalism rebuild of all three pages. Source Serif 4 display +
  Geist body + Geist Mono on every figure (`next/font`, no runtime request); `motion/react` for
  scroll reveals with `MotionConfig reducedMotion="user"`; `@phosphor-icons/react`. Three new
  components — `PoolDistributionChart` (PAOE/DAOE histograms across the whole 680-player pool),
  `StabilityChart` (split-half r per metric variant against the 0.2 hard-fail line, replacing a
  bare table), `CountUp` — plus `Reveal` and `MotionProvider`.
  **Every statistical guardrail is unchanged:** PAOE percentiles within position group, DAOE within
  league, CI whiskers on every point estimate, no combined score, the four limitations' text
  verbatim, StatsBomb logo + Wyscout citation on every page, zero external requests.
  **The redesign's real value was the three defects browser QA found** — a permanently invisible
  rankings section, dropped JSX spaces, and a wrong number in the static HTML. All three are
  recorded under "Frontend hazards" above; the third was a data-integrity bug, not a cosmetic one.
- **2026-07-31 — Phase 6 revision: rebuilt on the Overexpected design system.** The first Phase 6
  pass was rejected as not aesthetic enough and lacking a journalism purpose. Re-read
  overexpected.com's *live* tokens (Playwright + computed styles, not approximation) and adopted
  them, so the two properties share one identity: **Bricolage Grotesque** bold display,
  **Source Serif 4** prose, **JetBrains Mono** figures; cool neutral ramp (hue 270); 896px article
  column; hairline section rules instead of cards; one 64px sticky header.
  **The font roles had been inverted** — serif on headlines, grotesk on body — which is what made
  the app read as a dashboard. Serif carries prose, grotesk carries display.
  **The landing page is now a narrative**, not a table with a hero: claim + two reads → PAOE
  beeswarm → DAOE beeswarm → the leader's season as a running sum → the winger bias charted →
  what it doesn't measure → the table. Three new charts: `BeeswarmChart`,
  `CumulativeSeasonChart`, `PositionBiasChart`.
  **Three honesty calls worth keeping:** (1) the position-bias chart plots group **means, not
  medians** — PAOE per 90 is right-skewed, so every group's median sits below zero as a pure skew
  artefact and a median chart would invent bias in six groups where there is one; the pool mean is
  −0.0003, which is the honest anchor. (2) The hero shows **two** reads, not three — the only
  candidate third was the per-touch variant, which is the least repeatable of the set *and* led by
  the same player as progression, so a third column would imply a parity that isn't there.
  (3) **DAOE orange moved `#eb6834` → `#e6602c`**: the new darker surfaces put the old step at
  2.99:1, under the 3:1 floor. Re-validated 6/6 in both modes against both the page plane and the
  card surface — never nudge either series hue without re-running that checker.
- **2026-07-31 — Phase 6 final form: immersive dark scrollytelling feature.** The editorial
  version was still the wrong format; the brief was an interactive feature (The Pudding / NYT
  Sports). Rebuilt on a locked dark canvas with a **sticky scrollytelling engine** (4 steps, Framer
  Motion `useScroll`/`useMotionValueEvent`), a reader-driven **DataExplorer** (Radix slider +
  toggle-groups, live swarm and leaderboard), a tilt **PullQuote**, and a curated **StoriesGrid**.
  Syne 800 / Inter / JetBrains Mono. The rankings table moved from `/` to **`/rankings`**.
  **The scrollytelling canvas renders the real fitted xT surface.** `export_app_data.py` now
  re-exports the Phase 2 artifact to `app/data/xt_grid.json`, asserting the `w x l` shape at both
  the exporter and the frontend data layer — a transposed grid draws a plausible-looking but wrong
  pitch, so it fails the build instead.
  **Palette, measured not chosen:** cyber orange `#ff4d00` + electric blue `#2596ee` as the two
  series, deliberately lightness-matched (0.668 / 0.656) so neither dominates on near-black, 5/5 on
  the checker against both the canvas `#0a0b0e` and the panel `#14161b`. Electric green `#00ff88`
  is the interaction accent ONLY — at L 0.876 it is far outside the series band. **Neon green +
  orange was rejected as the categorical pair: it is a red/green pair whose deuteranopia separation
  collapses to dE 8.6 as the green enters the band, against 29.5 for blue + orange.**
- **2026-08-02 — Frontend reworked after overexpected.com (Basket OE port).** Branch
  `laliga-expansion-and-frontend-rework`, off `phase5-export-and-app`, **not merged**.
  `make test` 366 passed + 1 xfail; `npm run build` clean at **687 static pages**.
  The dark scrollytelling form above was superseded: `/rankings` and `/methodology` are now built
  on Basket OE's light design language. **Basket OE is read-only reference and nothing was written
  back to it.**
  **Tokens are Tailwind v4 `@theme`, so they are namespaced `--color-*`.** The rename left 21 files
  referencing the old flat names (`var(--paper)`, `var(--ink-2)`, …) resolving to nothing — the same
  class of silent breakage as the earlier `--page-plane` → `--canvas` rename. Retokenised. Two
  utility classes (`.label`, `.display-xl`, 28 usages) were also dropped in the rewrite and restored.
  **The two series hues changed job, not value.** Basket OE uses its pole pair as a *diverging*
  encoding (above/below the league rate); here they are *categorical metric identity* — PAOE is
  always the blue `#005fc6`, DAOE always the orange `#d0440b`, on every chart, never sign and never
  competition. Re-validated 5/5 against **both** surfaces actually used (paper `#f7f7f7`, wash
  `#f0f0f1`): protan ΔE 26.6, tritan 32.7, normal-vision 35.1.
  **Percentiles now floor rather than round** (`formatPercentile`, distinct from `formatOrdinal`,
  which keeps round-half for true ranks). Kanté is at 99.702 among PL central midfielders and was
  printing as "100th" — read as best in the league, while he is 4th of 86. Two rows rounded up
  falsely. A genuine 100.0 still prints 100th, and four players legitimately hold it because each
  tops a *different* position group.
- **Frontend hazard — a QA check can be inert by construction.** `app/scripts/verify.mjs` is the
  browser harness (render, console, overflow ×4 widths, dropped spaces, sticky, reduced motion,
  ⌘K). Two of its checks had **zero power** when first written:
  (1) `OUT` used `URL.pathname`, which percent-encodes the space in `"Football OE"`, so every route
  served `404.html` and every check passed against an error page. Each route now asserts a string
  only its own page renders.
  (2) The overflow check read `documentElement.scrollWidth`, which **can never exceed
  `clientWidth`** while html/body carry `overflow-x: clip` — verified inert against an injected
  2400px div. It is now measured per element, skipping deliberate `overflow-x:auto` containers.
  Rewritten, it immediately found a real bug: the CI tooltip was centre-anchored with
  `whitespace-nowrap`, so near a viewport edge it left the page — and under `clip` that means cut
  off and unreachable, not scrolled to. **Mutation-test every check in this harness before trusting
  a green run**; all seven are currently proven to fail on an injected defect.
- **2026-08-06 — The paper is REFRAMED as a metrics paper, all five gates done.** Branch
  `laliga-expansion-and-frontend-rework`, unmerged. The manuscript now INTRODUCES PAOE and DAOE
  and leads with the football result: raw progression × raw defensive volume correlate −0.29 (CM)
  and −0.30 (W) within group; conditioned, −0.09 and −0.17; the joint tail sits at independence
  (7 vs 6.8 at p90², CI-clean and named); the collapse **survives disattenuation** (CM −0.32→−0.12,
  W −0.33→−0.22 — computed to preempt the attenuation objection). Headline lives in
  `models/artifacts/independence_metrics.json` (+ `make validation`); ledger rebuilt to **231
  claims / 11 sections**; `verify_numbers` rewritten for the new print-set (118/118, mutation-
  power-checked — single-digit integer claims carry no substring power, guarded by artifact
  tripwires instead). The old thesis (bad control, calibration-by-regime) is DEMOTED, not deleted:
  method justification + limitations. Sloan abstract (461 w, 2 exhibits) and 4-page conference
  derivative rewritten; bundle rebuilt with cover letter (novelty = the new thesis), 350dpi PNGs,
  anonymised build clean, IJPAS abstract = canonical abstract (182 w rendered). **Gate-0 export
  fix:** team attribution was corpus-wide dominant-by-minutes — FOUR published rows carried clubs
  from outside their competition-season (Kovačić "Croatia", Santana "NorthEast United", Khazri
  "Bordeaux", Koné "Lorient" — the last two invisible to name-scans); now scoped to the row's own
  competition-season with a regression test. Title (Kevin's pick): **"The one percent player: progression and defensive work in player evaluation."**
  Findings source: `docs/findings-exploration.md`.
- **2026-08-05 — The site is HALF-SPACES: full creative redesign complete (five gates).** Branch
  `laliga-expansion-and-frontend-rework`, unmerged, unpushed. Its own identity, deliberately not a
  sibling of overexpected.com: warm newsprint neutrals (hue 95), **ochre `#ca8a04` (PAOE) +
  indigo `#4338ca` (DAOE)** — validated 4/4 on both surfaces (protan ΔE 35.9 / tritan 30.8 /
  normal 41.6); five more characterful pairs were tested and killed by the validator (magenta/teal
  and crimson/pine collapse to ΔE ~5.5 under deuteranopia). Type: Archivo (WIDE, wdth 118) +
  Newsreader + JetBrains Mono, all SIL OFL. The mark: five channels, the two half-spaces filled.
  **Every series hue has a text-safe twin** (`--paoe-text #8a5f03`; chart ochre is 2.60:1 as text)
  — marks wear the chart hue, words wear the text token, rule documented in `globals.css` and
  mirrored in `lib/color.ts` (poles converted with real OKLab math, text clamp at L 0.518).
  Landing: **Gap Comb** masthead (679 hairlines, expectation spine vs actual fray) →
  **Price-a-Pass** (the signature interaction: click two points, the fitted grid prices the pass) →
  the goal chapter (scroll-advancing again, stepper secondary, scroll position the single source of
  truth) → the gap → **the half-spaces chapter** (five channels; in the attacking third they return
  85% of the centre's rate at 3.6× its volume — computed, never asserted) → findings → handoff.
  Player pages follow overexpected.com's card grammar mapped to football (lens chips, headline
  4-up, rank bars with stated cohort scope, season-as-a-gap, trailing-5 form, per-player zone grid
  from the additive `progression_zones` export — 679 files verified zero-value-change). Bad-control
  and calibration blocks live on `/methodology` (`#bad-control`, `#domain`), all figures from
  exported meta keys. Gate 5: `scripts/a11y.mjs` (canvas-read contrast per the oklch hazard +
  keyboard probe) found ink-faint at 4.48:1 on wash and the findings stat at 2.4:1 — both fixed at
  the token level; all four routes now clear AA; lens/findings/stepper keyboard paths verified
  in-browser. The side-stripe `Limit` callouts became border-top. `meta.corpus.description` is
  ledger-frozen and still says "Football OE:" — **rebranding happens at display time** (footer +
  methodology), never in the data.
- **2026-08-04 — The paper is COMPLETE through Gate 5.** Branch
  `laliga-expansion-and-frontend-rework`, still unmerged. One canonical manuscript
  (`paper/footballoe.tex`, 12 pages, 5,596 words inclusive) plus three derived packages under
  `paper/submission/` — Zenodo, IJPAS (anonymised, 190-word trimmed abstract), Sloan (500-word
  abstract + 5-page conference paper). Everything is derived from one shared body, so no two
  versions can drift on a number. Eight checks green: `verify_numbers` 34/34,
  `verify_cross_version` zero drift, `verify_length` inside 5,000–8,000, `verify_abstract` 2
  exhibits, `verify_anonymous` clean, `audit_citations` 17/17 at similarity 1.00,
  `build_claims_ledger` 114 claims, `make test` 393 passed + 1 xfailed.
  **Two figures, `make figures`, generated from committed artifacts and asserted against the
  ledger's published values** — a bad-control fit-vs-reliability panel and a calibration-by-regime
  reliability diagram. `build_submission.py` refuses to package if either is missing.
  **The three IJPAS items (abstract limit, keyword count, citation style) are author-accepted as
  of 2026-08-04**, closed as decisions on one observed manuscript rather than promoted to
  VERIFIED. T&F blocks automated reads; all three are cheap to reverse at desk-check.
  Full status, sources and every open question: `paper/SUBMISSION_CHECKLIST.md`.
- **Gate 5 found a THIRD inert verification check.** `audit_citations.py` read each manuscript
  literally and did not follow `\input`, so it never saw `footballoe_body.tex` — it audited 7 keys
  (the self-contained conference paper's) and reported the canonical's other 10 as uncited, while
  passing green. It now expands `\input` recursively; power-checked at 0 keys literal vs 17
  expanded. Two real citation defects were hiding behind it, both resolver metadata mistaken for
  venues: Guo et al. 2017 filed under "arXiv (Cornell University)" instead of ICML/PMLR, and
  LightGBM under "HAL (Le Centre pour la Communication Scientifique Directe)" instead of NeurIPS.
  **After `URL.pathname` and `scrollWidth`, that is three checks found inert rather than failing.
  Each was correct when written and something moved underneath it. Assume it will happen again:
  mutation-test a check before trusting its green.**
- **Next: Phase 7** (hardening, one-command reproduction, tag v1.0). Note 7.3 "paper skeleton" is
  now overtaken by events — the paper is written, so that item is done and then some. See
  `docs/roadmap.md`.
- **BLOCKED, needs Kevin's decision: the training corpus.** `docs/corpus-inventory.csv` is the
  verified gate artifact (80 StatsBomb entries, every season checked for multi-team coverage, match
  count, era and gender; Wyscout re-confirmed at 1,941 matches). Nothing has been pulled. Headline:
  55 of 80 StatsBomb entries are **single-club archives** (699 matches) and are disqualified — and
  one of them, **Bundesliga 2015/16 (34 matches, Bayer Leverkusen in 100%), is already inside
  today's 1,551-match training pool**. The proposed men's corpus is **3,887 matches = 2.51×**
  current; the 1,310-match women's pool is a separate call. The original "expand to 12 La Liga
  seasons" premise was **false**: only 2015/16 is a real 380-match season, the other 11 are 31–38
  matches with Barcelona in 100% of them, totalling 758 = 0.49× current.
- **2026-07-30 — Phase 3 Task 3 done** (fix round 1 applied after review). Built
  `wyscout_player_match_base.parquet` (50,587 rows / 1,826 games / 2,570 players), correcting a
  wrong project assumption: Wyscout ships lineups at 100% coverage, it does not ship none.
  Dismissal minutes come primarily from `events_{league}.json` tags 1701/1703; `formation`'s own
  redCards field is unreliable as a FLAG but reliable as a MINUTE when non-zero, and is used as a
  documented fallback for the one row (of 50,587) with no tagged event (France, game 2500725,
  M. Amalfitano — corrected from 94 to 70 minutes in fix round 1). Match length is not assumed to
  be 90: derived per match as 45 + that match's own max `2H` `eventSec` (mean 93.67, std 1.51,
  n=1,826); team-minutes reconcile to the 11-a-side invariant (ratio mean 0.997, range
  [0.905, 1.005]). Review independently reimplemented the parser from raw JSON and reproduced all
  50,587 rows exactly; fix round 1 corrected a circular reconciliation test (its "independent"
  oracle had called the very function under test — the same defect class Phase 1 already caught
  once) and added an aggregate bound on the late-entry clamp (a systematic match-length shift could
  otherwise push hundreds of rows to 0 minutes while every individual gap stayed under the per-row
  guard). Full reconciliation of the events-vs-formation dismissal-count gap, every parsing
  judgement call, and exact commands run: `.superpowers/sdd/2026-07-30-phase3-paoe/task-3-report.md`.
- Layers 2–3 (PAOE/DAOE) are the novel contribution and must not start before Phase 2 is validated.
- Methodology: superpowers (design before code, small verified increments, real tests, honest
  completion claims). LightGBM is the default for expectation models; hierarchical Bayesian is
  the rigorous upgrade path — start pragmatic, note the tradeoff.
