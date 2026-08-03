# Layer 3 — DAOE: Defensive Actions Over Expected (Methodology)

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


Written during Phase 4. Feeds the methodology paper. Every number here was read from a committed
artifact, and everything is reproducible with `make daoe`.

**Read `docs/daoe-limitations.md` alongside this.** DAOE measures defensive *volume* over
expectation, not defensive *quality*, and the gap between those two is large.

## What this layer produces

`data/processed/daoe_player_season.parquet` — **1,504 player-seasons** (StatsBomb,
≥900 minutes, the same qualifying pool PAOE uses) carrying DAOE, its bootstrap confidence
interval, position-group percentiles and within-competition percentiles.

**DAOE = actual defensive actions − expected defensive actions**, summed over a player's matches.
The expectation comes from a model that never sees player identity.

## Why this layer reads raw JSON

**socceraction's SPADL conversion drops pressure events entirely.** Over 120 Premier League
matches, raw extraction yields 34,175 pressures while SPADL's defensive set for the same games is
clearance 6,398, tackle 5,045, foul 2,981, interception 2,262, keeper_save 731 — no pressure at
all.

Since pressures are **47.9% of all defensive events**, a DAOE built on SPADL would be built on
roughly half the signal. `models/build_defensive_events.py` is therefore the only module in the
project that reads `data/raw/statsbomb/events/*.json` directly.

**Extracted: 1,280,966 defensive events across all 1,946 games.**

| Event type | Count | Share |
|---|---|---|
| Pressure | 503,490 | 47.9% |
| Ball Recovery | 166,584 | 15.8% |
| Duel | 128,320 | 12.2% |
| Clearance | 74,650 | 7.1% |
| Block | 60,727 | 5.8% |
| Foul Committed | 46,659 | 4.4% |
| Interception | 38,321 | 3.6% |
| Dribbled Past | 32,712 | 3.1% |

**21.1% of pressures are counterpressures** (Bundesliga 22.7%, La Liga 22.0%, Premier League 21.0%,
Ligue 1 20.9%, Serie A 20.4%).

## The target

**All eight defensive event types, not pressures alone.** That choice was made on ground truth
rather than preference: over the full Premier League season, N'Golo Kanté ranks **1st of 85**
central midfielders on all defensive actions per 90 (51.7) but only **4th on pressures alone**
(25.1). The full set is what makes the strongest available ground-truth check work.

Note the two Kanté figures quoted in this document measure different things and are both
correct: **1 of 85 on the raw event set** (the target-choice argument above) and **4 of 85 on
DAOE** (the over-expected metric, below). The qualifying cohort is 86 Premier League central
midfielders at the ≥900-minute threshold in both cases.

Target distribution per player-match: mean **24.43**, std **14.47**, **skew 0.36**, only **0.72%
zero**. Far better behaved than PAOE's target (skew 2.36), so a single regressor is comfortable.

Pressures per 90 by position group: **CM 20.37, W 17.19, CF 16.07, FB 13.67, CB 9.10, GK 0.13.**
Note forwards press more than full-backs — the pressing-forward effect the validation battery
tests for.

## The expectation model

LightGBM regressor, `GroupKFold(5)` by **player**, out-of-fold predictions pooled.

| Group | Features |
|---|---|
| Role | `position_group` (6) + `primary_position` (24), one-hot |
| **League** | **`competition_name`, one-hot** |
| Own team style | possession share, field tilt, PPDA, block height |
| Opponent style | the same four |
| Situation | home/away, starter, three score-state shares |
| Volume | minutes |

**Never a feature:** any defensive count or component, `def_mean_x`, any identity column, and —
mirroring PAOE — `touches` and the zone shares.

**Why league is in but touches is out.** A player does not cause their league, so league is
legitimate context. A player's touch count *is* partly caused by their quality, so conditioning on
it subtracts their own contribution — the bad-control problem Phase 3 measured and rejected.

| | out-of-fold R² | residual mean | features |
|---|---|---|---|
| Without league feature | 0.6807 | −0.010993 | 44 |
| **With league feature (published)** | **0.6823** | **−0.014356** | **49** |

Residual mean is judged **scale-free**, as `|residual| / target_std`: **0.000992** for DAOE against
0.000958 for PAOE. The two layers' targets differ in scale by 193×, so an absolute tolerance
cannot be shared between them.

### The league feature fixes a real defect

Without it, mean DAOE per 90 by competition ran:

| | Bundesliga | Ligue 1 | Serie A | Premier League | La Liga |
|---|---|---|---|---|---|
| **Before** | +1.144 | +0.824 | +0.258 | −0.294 | −1.032 |

That is a **0.2409 standard-deviation spread**, and it put Serie A and Ligue 1 players atop the
pooled leaderboard while the Premier League list was impeccable. Adding `competition_name` reduces
the spread to **0.0560 sd**.

**It does not fix the tail.** The pooled top 10 is still Serie A and Ligue 1 heavy (Marco Crimi
18.81/90, Lorenzo Lollo 15.62, Vincent Koziello 14.76). The league term corrects the mean offset,
not the variance. **Rankings therefore publish within competition**, and `daoe_player_season.parquet`
carries within-competition percentiles for exactly this reason.

## Uncertainty

90% confidence intervals from **1,000 player-match bootstrap resamples** at a fixed seed, via
`models/oe_core.py` — the same machinery PAOE uses, reused unchanged. **Intervals are on the
season total**, not the per-90 rate. The interval contains the point estimate for all 1,504
players.

## Validation

In `tests/test_daoe.py`. Every threshold is a floor to detect breakage, not a target.

### Kanté — the strongest ground truth this dataset offers

**Rank 4 of 85 Premier League central midfielders** by DAOE/90 (10.575, 99.70th percentile
overall); **9 of 357** pooled. On raw defensive actions per 90 he is **1 of 85**.

The three above him are **Firmino (13.878)** — classified CM but functionally a forward —
**Gueye (12.654)**, who led the league in tackles and interceptions that season at Aston Villa,
and **Behrami (11.057)**. `project.md` asked that Kanté *top* central-midfield DAOE; he does not,
and the three players above him are defensible, so the test asserts top-5 and prints the company
he keeps rather than forcing the stronger claim.

### Pressing forwards

All five curated names land in the top quartile within their position group: **Firmino 8/357**
(98.04th pctl), Callejón 31/233, Belotti 33/175, Griezmann 38/175, Morata 43/175.

### Split-half stability — DAOE is more repeatable than PAOE

| Metric | Pearson | Spearman |
|---|---|---|
| **DAOE per 90** | **0.8201** | 0.8107 |
| PAOE per 90 | 0.6956 | 0.6505 |

Odd versus even matches, ≥900 minutes. **Defensive volume is markedly more repeatable than
progression value** — unsurprising, since it is closer to a count than to a valuation.

DAOE is also far **less sensitive to conditioning choices** than PAOE. Four feature variants gave
split-half r of 0.8193 / 0.8189 / 0.8188 / 0.8144, against PAOE's 0.552–0.708 range. The
bad-control problem that dominated Phase 3 barely moves this layer.

### Residual bias by bucket

`position_group` × possession tercile, using **cluster-aware standard errors** — player-matches are
clustered within player, so the standard error is computed from the between-player spread with
*n* = distinct players in the bucket, not player-matches. Worst DAOE bucket: **CM/high, 128
players, +1.880 SE** against a 3-SE bound. Clean pass.

### Residual bias by competition

**DAOE 0.1038 sd** — comfortably inside the 0.5 bound.

## A finding about PAOE, surfaced by this layer's tests

The per-competition and cluster-aware bucket tests were written here and applied **retroactively to
PAOE**, which had neither. Both found something:

1. **PAOE's per-competition spread is 0.4625 sd** — passing the 0.5 bound, but only barely, and
   driven largely by a 17-player Bundesliga sample. DAOE received a league feature and sits at
   0.1038; **PAOE did not and probably should.**
2. **PAOE systematically under-predicts progression for wingers.** All three winger buckets are
   positive and monotonic — W/low +1.571 SE, W/mid +2.258 SE, **W/high +6.418 SE** (+0.033
   progression value per 90) — while every other bucket sits under 1.9 SE. That is a coherent,
   significant residual, and it explains why 12 of PAOE's top 20 are wingers.

Both are **known Phase 3 limitations, deliberately left visible** rather than absorbed by a wider
bound. The winger bias is marked `xfail(strict=True)` so it stays red-flagged and will fail loudly
if a future refit silently changes it. **Neither was fixed inside Phase 4** — they are recorded for
a Phase 3 revisit.

## Limitations

1. **DAOE measures defensive volume, not defensive quality.** See `docs/daoe-limitations.md`. A
   defender who prevents a pass by standing in the lane generates no event and gets no credit. A
   **low DAOE is weak evidence of anything.**
2. **StatsBomb 2015/16 only.** Wyscout has no pressure events, so **there is no cross-era
   validation for DAOE** in the form PAOE received. This asymmetry between the two layers is real
   and is not papered over.
3. **Cross-league comparison is corrected at the mean but not in the tail.** Publish within league.
4. **The positioning mini-study proposed in `project.md` §6 was not done** — the available
   SkillCorner open data is 10 matches of 2024/25 A-League, a different competition and era, so a
   number from it would not measure this metric's blind spot. `docs/daoe-limitations.md` says so
   explicitly and specifies what would answer the question.
5. **`defensive_value` from the VAEP backbone is not used.** Its base rate is 0.233%, so the
   defensive half of `vaep_value` is small and noisy. DAOE is a count-based metric for that reason,
   which is itself a limitation: it treats a last-ditch block and a routine clearance alike.

## Attribution

StatsBomb open data used under its user agreement — non-commercial, StatsBomb credit required on
published output. See `docs/data-licenses.md`.
