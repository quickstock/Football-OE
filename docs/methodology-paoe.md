# Layer 2 — PAOE: Progressive Actions Over Expected (Methodology)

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


Written during Phase 3. Feeds the methodology paper. Every number here is reproducible with
`make paoe`, and every one was read from a committed artifact rather than recalled.

## What this layer produces

`data/processed/paoe_player_season.parquet` — 3,160 player-seasons (StatsBomb: 1,504
players with ≥900 minutes; Wyscout 2017/18: 1,663) carrying PAOE, its bootstrap confidence
interval, position-group percentiles, and two secondary variants.

**PAOE = actual progression value − expected progression value**, summed over a player's matches.
The expectation comes from a model that never sees player identity, so a player cannot be
predicted from themselves.

## The definition of progression

Executable, in `models/progression.py`, rather than prose:

- **Primary (value-based):** the backbone's Δ possession value summed over **successful passes,
  crosses and dribbles that gain more than 5 m toward the opponent goal**. This weights a
  line-breaking pass into the box above a square ball in midfield, which a count cannot.
- **Secondary (count-based):** conventional definitions — moves that *cross into* the final third
  or the penalty area — reported for comparability with public metrics, never instead.

On the StatsBomb corpus this selects **714,951 actions, 23.01% of all actions** (passes 457,187,
dribbles 254,086, crosses 3,678).

Three choices worth defending:

1. **Failed actions never count.** A pass that does not arrive progressed nothing. The backbone
   already charges the turnover through `vaep_value`; counting the attempt would score intent as
   achievement.
2. **Negative values are preserved.** **5.4% of progressive actions carry negative VAEP** — a
   completed forward pass can still reduce scoring probability. Clipping those to zero would make
   PAOE reward volume over judgement, so it is deliberately not done.
3. **Take-ons are excluded.** SPADL records a take-on as coinciding with the dribble that carries
   the ball, so counting both would double-count one carry. Empirically all 29,767 successful
   take-ons have exactly zero x-gain, so the exclusion changes no count today.

## The expectation model, and the decision behind it

**This is the most consequential choice in the layer**, and it was made on measured evidence
rather than preference.

PAOE conditions on context so a player is not credited for their situation. But condition on too
much and the metric measures nothing. Four feature sets were prototyped end to end, each with
`GroupKFold` by player, out-of-fold:

| Variant | Features | R² | **Split-half r** | Known progressors in top decile |
|---|---|---|---|---|
| A — full (zones + touches) | 57 | 0.538 | 0.552 | 2/6 |
| B — no zones | 45 | 0.507 | 0.609 | 2/6 |
| **C — no zones, no touches** | 44 | 0.396 | **0.708** | **4/6** |

> **The four-variant table above is a PRE-EXPANSION measurement and is left as
> recorded.** Variants A, B and D were prototyped once, on the 1,551-match corpus,
> and have not been re-run on the men's pool — so updating their cells would mean
> inventing numbers. Only the two shipped variants were re-measured:
>
> | Variant | OOF R² (now) | Split-half r (now) |
> |---|---|---|
> | Published (no zones, no touches) | 0.3963 | 0.6956 |
> | Opportunity (zones + touches) | 0.5405 | 0.4905 |
>
> The finding is unchanged and, if anything, sharper: conditioning on touch volume
> and zone occupancy raises R² by 0.144 and drops split-half reliability by
> 0.205. Better fit, worse metric.
| D — role + style + minutes | 41 | 0.362 | 0.706 | 4/6 |

**The tradeoff is monotone: the more opportunity you condition on, the better the model fits and
the worse the metric behaves.** David Silva ranks 285/357 under A and 25/357 under C; De Bruyne
159/240 and 87/240.

The cause is **endogeneity**. Touch volume and zone occupancy are partly *caused by* being a good
progressor, so conditioning on them subtracts a player's own quality from their own baseline — the
classic bad-control problem. It also costs stability, which is the opposite of what a control is
supposed to buy. The measured smoking gun: in the opportunity model, **`touches` alone accounts
for 50.5% of total gain**.

**Decision: variant C is the published PAOE; variant A is retained and reported as a secondary
per-opportunity efficiency view.** They answer different questions and both are shipped.

### Feature sets

| Group | **PRIMARY** (published) | **OPPORTUNITY** (secondary) | **CROSS_ERA** |
|---|---|---|---|
| Role | `position_group` (6) + `primary_position` (24) | same | `coarse_role` (4) |
| **League** | **`competition_name` (5), one-hot** | same | — |
| Own team style | possession share, field tilt, PPDA, block height | same | same |
| Opponent style | the same four | same | same |
| Situation | home/away, starter, three score-state shares | same | same |
| Volume | minutes | minutes + **touches** | minutes |
| Opportunity | — | **12 starting-zone shares** | — |

**Never a feature, in any set:** anything derived from the progressive actions themselves (their
count, value or zone distribution), and anything encoding player identity. `GroupKFold` is by
**player**, so no player's own tendency reaches their own baseline. `competition_name` is
deliberately **excluded from CROSS_ERA**: that model is scored against Wyscout 2017/18, a different
provider's competition set entirely, so a StatsBomb Big-5 one-hot has no valid value to take there
— see the Phase 3 revisit subsection below.

| Model | features | out-of-fold R² | mean residual |
|---|---|---|---|
| PRIMARY | 49 | 0.3968 | +0.000160 |
| OPPORTUNITY | 62 | 0.5395 | +0.000294 |
| CROSS_ERA | 18 | 0.3679 | +0.000090 |

Top PRIMARY feature importances (post-revisit): `minutes` 21.8%, `state_leading` 9.7%,
`is_starter` 7.0%, `own_possession_share` 6.7%, `position_group=W` 5.7%. Minutes leads but does not
dominate — the large majority of the gain sits in role, situation and team style, so this remains a
role-and-context model rather than a volume model.

### Phase 3 revisit: the league feature fixes a real per-competition bias

PAOE originally shipped with no `competition_name` feature at all. Phase 4's DAOE work (Task 5,
applied retroactively) measured the consequence: a per-competition residual spread of **0.4625 sd**
on the published `paoe_per90` metric — close to the 0.5 sd validation floor and driven largely by
the 17-player Bundesliga sample (34 games is far short of a full season, so few Bundesliga players
clear the 900-minute qualifying bar). DAOE had already fixed the equivalent defect with a
`competition_name` one-hot (0.1038 sd, comfortably inside the floor); PAOE had not.

**The fix mirrors DAOE's exactly**: `competition_name` one-hot, added to PRIMARY and OPPORTUNITY
(never CROSS_ERA — see above). Mean PAOE per 90 by competition, before and after:

| | 1. Bundesliga | La Liga | Ligue 1 | Premier League | Serie A |
|---|---|---|---|---|---|
| **Before** | −0.0171 | +0.0015 | −0.0037 | −0.0017 | +0.0049 |
| **After** | −0.0104 | +0.0004 | −0.0006 | −0.0011 | +0.0017 |

Spread drops from **0.4625 sd to 0.2579 sd** — a 44% reduction — with the model's out-of-fold R²
essentially unchanged (0.39675 → 0.39680) and split-half stability holding steady (0.698 → 0.695,
both well clear of the 0.5 floor) rather than degrading. There is no material tradeoff on the
standard metrics, which is why the feature was adopted outright rather than treated as a variant to
weigh against PRIMARY.

**It does not touch the winger over-prediction bias.** The cluster-aware residual-bias battery
(`tests/test_paoe.py`, `test_residual_bias_within_sampling_noise_by_bucket`, marked
`xfail(strict=True)`) found all three winger (W) possession-tercile buckets positive and
monotonically increasing, with W/high alone clearing the 3-SE floor: **+6.418 SE before the league
feature, +6.400 SE after** — unchanged within noise. Two further candidate fixes were tested and
also did not move it: higher model capacity (`num_leaves=127`, `min_child_samples=40`,
`colsample_bytree=1.0`, native LightGBM categoricals) left it in the same range, and the excluded
zone-share features — which do cut the per-competition spread further (to 0.1974 sd) and raise R²
to 0.4450 — took the winger bias only from +6.90 to +5.74 SE while dropping split-half stability
from 0.7105 to 0.6519, confirming Phase 3's original decision to keep them out as endogenous. **The
winger bias is structural**, not a missing-context, model-capacity, or encoding problem, and stays
recorded rather than fixed — see Limitations and the `xfail` reason in `tests/test_paoe.py`.

## Uncertainty

Season PAOE carries a **90% confidence interval from 1,000 player-match bootstrap resamples** at a
fixed seed, plus percentiles within position group. Resampling is at the **player-match** level,
not the action level, because match-to-match variation is the uncertainty a reader cares about.
The interval contains the point estimate for all 1,504 qualified player-seasons.

## Validation

All four batteries live in `tests/test_paoe.py` and can genuinely fail.

### Split-half stability — the metric replicates

| Series | Pearson | Spearman |
|---|---|---|
| Raw progression per 90 (**the ceiling**) | 0.8652 | 0.8596 |
| **PAOE per 90 (published)** | **0.6948** | **0.6332** |
| PAOE-per-opportunity per 90 (secondary) | 0.5094 | 0.4531 |

Odd versus even matches, 679 published player-seasons with ≥900 minutes. PAOE strips out the predictable part of
progression, so it necessarily sits below the raw ceiling; **0.695 against a 0.860 ceiling means
the residual carries real, repeatable player signal** rather than noise. The project's hard-fail
threshold was r ≤ 0.2. (Post Phase 3 revisit: essentially unchanged from the pre-league-feature
0.6956 — see the revisit subsection above.)

### Known progressors

Ranks within position group, published metric versus the secondary variant:

| Player | Position | **PAOE** | PAOE-per-opportunity |
|---|---|---|---|
| Messi | W | **1 / 233** | 1 / 233 |
| Özil | CM | **7 / 357** | 38 / 357 |
| Iniesta | CM | **23 / 357** | 12 / 357 |
| David Silva | CM | **31 / 357** | 279 / 357 |
| Kroos | CM | **42 / 357** | 98 / 357 |
| De Bruyne | W | **75 / 233** | 172 / 233 |

Published metric: **4 of 6 in the top decile, 5 of 6 in the top quartile, 6 of 6 in the top half**
— unchanged by the Phase 3 revisit. The secondary variant manages only 2 of 6 in the top decile —
**that contrast is the evidence for conditioning on less**, and it is why David Silva sits at 31st
rather than 279th.

De Bruyne is the honest outlier at 75/233. He is classified **W**, not CM, which places him in a
smaller and more elite group; he is also only top 14.2% on *raw* progression, so no conditioning
choice was ever going to put him top-decile.

### Residual bias

Mean PAOE within every `position_group` × possession-tercile bucket. Worst of 18 buckets:
**GK in the high-possession tercile at −0.00413** (std 0.0362, n=1,047), against a 0.02 tolerance —
roughly 4.8× headroom. The conditioning is not leaving a systematic residual by role at this
(uncorrected, absolute-threshold) granularity.

A separate, cluster-aware check (season-level buckets, standard errors from player count rather
than match count) tells a sharper story: see the Phase 3 revisit subsection above and Limitation 7
below — **wingers on high-possession teams are a coherent, monotonic exception**, and that
exception is unaffected by the league feature added here.

### Cross-era generalisation

The 2015/16-trained baseline applied to Wyscout 2017/18, on **712 players matched across both
eras**:

| Cohort | Pearson | Spearman |
|---|---|---|
| All matched players | 0.5446 | 0.4736 |
| Excluding position group W | 0.5329 | 0.4946 |

The baseline generalises across a two-year gap **and** a provider change. Excluding W barely moves
it, so the result is not propped up by the noisiest part of the role crosswalk.

Two things made this possible and are worth recording, because both nearly went wrong:

- **Player matching required full names and accent folding.** Wyscout stores a short name
  ("L. Messi") against StatsBomb's full legal names; exact matching found **2 players**. Decoding
  `firstName`/`lastName` from `players.json` and folding accents recovers 712. Six of those come
  from accent variants alone (Areola/Aréola, Filipe Luís/Luis, Gayà/Gayá, Di María/di María,
  Yambéré/Yamberé, Rolan/Rolán).
- **The role vocabularies differ.** Wyscout ships only `{GK, DF, MD, FW}` against StatsBomb's six
  groups, so `CROSS_ERA` trains on a shared coarse vocabulary. The crosswalk was measured on the
  matched cohort: CB→DF, CF→FW and GK→GK are 100%, CM→MD 97.9%, FB→DF 95.0%, and **W splits 55.2%
  MD / 42.5% FW** — the one genuinely ambiguous mapping, which is why the cross-era result is also
  reported without W.

## Top of the table

Published PAOE per 90, StatsBomb 2015/16, ≥900 minutes, with 90% intervals (post Phase 3 revisit):

| # | Player | Pos | Min | PAOE | per 90 | 90% CI |
|---|---|---|---|---|---|---|
| 1 | Javier Pastore | CM | 914 | 4.22 | 0.415 | 2.11 – 6.69 |
| 2 | Lionel Messi | W | 2829 | 11.79 | 0.375 | 8.85 – 14.82 |
| 3 | Ángel Di María | W | 2093 | 6.21 | 0.267 | 4.79 – 7.87 |
| 4 | Dries Mertens | W | 1219 | 3.12 | 0.231 | 1.87 – 4.33 |
| 5 | Santi Cazorla | CM | 1358 | 2.97 | 0.197 | 2.08 – 4.01 |
| 6 | Gerard Deulofeu | W | 1482 | 3.22 | 0.195 | 1.95 – 4.90 |
| 7 | Cesc Fàbregas | CM | 3105 | 6.66 | 0.193 | 5.17 – 8.13 |
| 8 | Jorge Franco Alviz | W | 1057 | 2.24 | 0.191 | 1.06 – 3.66 |
| 9 | Ángel Correa | W | 1031 | 2.17 | 0.189 | 0.83 – 3.54 |
| 10 | Antonio Cassano | CF | 1297 | 2.47 | 0.171 | 1.35 – 3.59 |

**The league feature does not reshuffle the leaderboard.** 19 of the pre-revisit top 20 players
still appear in the post-revisit top 20, with only minor reordering (e.g. Correa 5th → 9th, Neymar
10th → 14th) — Neymar drops just outside the top 10, replaced by Cassano at 10th. The one exit from
the top 20 entirely is José Antonio Reyes (was 20th); Nikola Maksimović (CB, 0.131 per 90) takes
the slot. Retraining with the league feature corrects a systematic bias without materially
reshuffling who ranks where.

Bottom of the table is equally informative: Cavani (−0.178), Callejón (−0.164), Fellaini (−0.125),
Keita (−0.110), Fernando (−0.110). These are poachers and destroyers — players whose value is real
but is not progression. **PAOE measures one thing and should never be read as an overall rating.**

## Limitations

1. **PAOE is not a rating.** It measures ball progression against a role-and-context baseline.
   A high-scoring poacher or a positionally excellent destroyer will rank low and should.
2. **Endogeneity is reduced, not eliminated.** Team style is itself partly a consequence of
   personnel: a possession-dominant side is possession-dominant partly *because* of the players
   being evaluated. Conditioning on it removes some of their own contribution.
3. **The secondary variant is the less stable of the two** (0.509 vs 0.695 split-half) and is
   published only as a per-opportunity efficiency view, never as the headline.
4. **Cross-era comparison spans a provider change as well as two seasons.** Action density differs
   ~58% between the corpora, and the role crosswalk is imperfect for wingers. The 0.53 correlation
   bundles genuine baseline drift with provider artefact and should not be attributed wholly to
   either. CROSS_ERA does not carry the league feature (see the Feature sets table above) — it
   cannot, since it is scored against Wyscout's entirely different competition set.
5. **De Bruyne's rank is a reminder, not a bug.** Some players widely regarded as elite
   progressors do not rate as such against a role-conditioned baseline. That is the metric doing
   its job, but it is also where a reader is most likely to disagree with it.
6. **A hierarchical/mixed-effects model is the rigorous upgrade path.** LightGBM with role
   features is the pragmatic implementation; partial pooling across players and positions is the
   principled version and remains the named post-v1 direction.
7. **Wingers on high-possession teams are systematically over-credited, and this is structural.**
   The cluster-aware bucket check finds all three winger possession-tercile buckets positive and
   monotonically increasing (W/low +1.6 SE, W/mid +2.3 SE, **W/high +6.4 SE**), both before and
   after the Phase 3 revisit's league feature. Higher model capacity and the (deliberately
   excluded) zone-share features were also tested and neither moved it. It is recorded, marked
   `xfail(strict=True)` in `tests/test_paoe.py` so it cannot silently regress further, and is part
   of why wingers are over-represented near the top of PAOE's rankings (see "Top of the table").

## Attribution

StatsBomb open data used under its user agreement — non-commercial, StatsBomb credit required on
published output. Wyscout 2017/18 is CC BY 4.0 (Pappalardo et al. 2019). See
`docs/data-licenses.md`.
