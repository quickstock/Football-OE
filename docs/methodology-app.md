# The App — What Shipped, and What the Metrics Forced

> **Numbers in this document were re-verified on 2026-08-03 against the expanded
> men's corpus.** The authority is [`docs/claims-ledger.md`](claims-ledger.md),
> generated from committed artifacts by `models/build_claims_ledger.py`; quote from
> there, not from prose here.
>
> Corpus now: **1,946 StatsBomb + 1,938 Wyscout games, 6,342,340 SPADL actions**.
> The backbone is **fitted on 1,517 Big-5 2015/16 matches** and scores the rest
> without having seen it. Published cohort **679**
> (Premier League 336,
> La Liga 343).
>
> Reliability is now measured at the **season grain and scoped to the published
> cohort**. It was previously measured per player over the whole corpus, which
> interleaved a player's Big-5 2015/16 matches with World Cup 2018-2024 and Indian
> Super League 2021/22 matches in the same odd/even halves.


Written during Phase 5. The app is a static Next.js site generated entirely from JSON that
`models/export_app_data.py` writes into `app/data/`. There is no runtime database, no API route
and no server-side fetching.

## Architecture

```
parquets  →  models/export_app_data.py  →  app/data/*.json (committed)  →  Next.js static export
```

Committing the JSON is what makes Vercel builds hermetic — the frontend never needs the Python
side at build time. `meta.json` carries a `schema_version`, and the data layer **fails the build**
if it does not match what the components expect. A schema change breaks the build rather than
silently rendering a wrong page; this is verified by mutation in the task record.

**686 static pages**: rankings, methodology, 679 player pages, and a 404. Roughly 96 KB of HTML
per player page before compression.

## The publishable cohort: 679 players

Premier League 336, La Liga 343 — `config.RANKING_TARGETS` applied to the 1,504 player-seasons with ≥900
minutes who qualify in both layers.

**679, at the per-competition-season grain.** Thirty-five qualifying
players appear in more than one competition (mid-season transfers between leagues), so the count
depends entirely on the attribution rule: last appearance gives 667, mode 679, dominant-by-total-minutes
680, any appearance 694. We use **dominant by total minutes**, because that is the same grouping
`daoe_player_season.parquet`'s own `percentile_competition` was computed over. Any other rule would
let a player be labelled "Premier League" while their displayed within-league percentile was ranked
against La Liga.

## Five UI decisions the metrics forced

These are not styling preferences. Each one exists because the validation work found something.

1. **DAOE is ranked within league, never pooled.** The `competition_name` feature corrects the mean
   per-competition offset (0.2936 sd → 0.0560) but not the tail — the pooled top 10 is still Serie A
   and Ligue 1 heavy. The app shows `daoe_percentile_competition`.
2. **PAOE is compared within position group, never across.** PAOE systematically under-predicts
   wingers (+6.400 SE, all three winger buckets positive), so a winger's PAOE is not comparable to a
   centre-back's. The app shows `paoe_percentile`, ranked within position group.
3. **No blended score, anywhere.** PAOE and DAOE are separate orderings with separate sortable
   columns. Computing a combined "best player" rank would imply a commensurability that does not
   exist.
4. **Confidence intervals are rendered as whiskers, not just numbers.** Many intervals cross zero.
   The whisker is what stops a reader over-reading a 0.01 difference; a number alone does not.
5. **The limitations are on the methodology page near the top**, not in a footnote — because a low
   DAOE is weak evidence of anything, and a reader who does not know that will misread the table.

## Confidence intervals

Stored intervals are on the **season total**; the UI displays **per 90**. The export converts them
with the same linear transform as the point estimate (value ÷ minutes × 90) so both stay on one
scale, and `meta.json` records that intervals are per-90, 90% level, from 1,000 player-match
bootstrap resamples at a fixed seed. A test asserts the exported interval still contains the
exported point estimate for every player.

## Colour

Two categorical hues, assigned as **fixed per-metric identity** — PAOE blue `#2a78d6` (light) /
`#3987e5` (dark), DAOE orange `#eb6834` / `#d95926`. They are never assigned by sign or by rank, so
a filter that changes which players are shown never repaints the survivors.

Validated with the `dataviz` skill's script rather than by eye: **all checks pass** across light and
dark, adjacent-pair and all-pairs. Worst CVD ΔE 24.7 light / 26.8 dark; worst normal-vision ΔE 33.6
/ 31.8 — both well clear of the floors. Dark mode is stepped from the ramps and validated against
the dark surface, not an automatic inversion.

Never a dual-axis chart: PAOE (≈0.02) and DAOE (≈−9) live on scales two orders of magnitude apart
and get separate panels.

## Licensing — an obligation, not decoration

The attribution footer was built in the **scaffold task, not last**, because leaving it to the end
is how a violation ships. It renders on every page type (verified on rankings, methodology and a
player page) using the strings in `meta.json.licenses`:

- **StatsBomb open data is non-commercial**, and its user agreement requires crediting StatsBomb on
  published output. A logo asset is still TODO and is marked as such in the UI; the required text
  credit is present.
- **Wyscout 2017/18 is CC BY 4.0**, attributed to Pappalardo et al. 2019.

The site makes **no external requests** — no hotlinked images, no CDN fonts. Verified by grep over
the built HTML.

## Known issues carried into deployment

- **`npm audit` reports 3 high-severity advisories** (postcss, sharp) which persist under
  `--omit=dev`. Both are **build-time only and not exploitable here**: postcss processes only our own
  Tailwind CSS with no attacker-controlled input, and sharp is Next's image optimiser, which a
  static export with no images never invokes. The offered remedy, `npm audit fix --force`, installs
  **next@9.3.3** — a downgrade far worse than either advisory. **Accepted deliberately.**
- **TypeScript is pinned to `^6.0.3`.** `typescript@latest` (7.0.2) is the native-compiler port and
  lacks an API `next build` requires.
- **The StatsBomb logo asset is not yet included** — the text credit satisfies attribution, but the
  logo should be added before any wider promotion.
