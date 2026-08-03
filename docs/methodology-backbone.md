# Layer 1 — Possession-Value Backbone (Methodology)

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


Written during Phase 2. Feeds the methodology paper. Every number here is
reproducible with `make backbone`.

## What this layer produces

`data/processed/action_values.parquet` — 6,342,340 rows, one per SPADL action,
carrying `p_scores`, `p_concedes`, `offensive_value`, `defensive_value`,
`vaep_value` and `xt_value`. Layers 2–3 measure progression and disruption
against these values, so this layer is a means, not the contribution.

## Corpus

Big-5 2015/16 StatsBomb (1,517 matches, 3,043,560 actions) trains both
models; rankings publish for Premier League and La Liga. Wyscout 2017/18
(1,938 matches) is scored with the StatsBomb-trained models
and used only for cross-provider/cross-era drift measurement.

## Coordinate frames (the detail that silently breaks everything)

`spadl_actions.parquet` is stored in the **acting-team frame**. The two models
need different frames, and `models/backbone_frames.py` is the single tested owner
of the conversion:

- **xT** consumes the stored frame directly — `socceraction.xthreat` bins raw
  coordinates with no team logic.
- **VAEP features** need the **fixed home-team frame**, because
  `fs.play_left_to_right` re-orients a whole game-state window onto the frame of
  the team performing the most recent action. Acting-team input mixes frames
  inside one window and corrupts every delta feature.

The transform mirrors away-team rows only, so it is an involution. Our
implementation is pinned to socceraction's on real games.

## xT

16 × 12 grid, Markov fixed point, converged in 40 iterations on 2,559,494 move
actions (2,263,439 successful).

| Check | Result |
|---|---|
| Monotone toward opponent goal | Strictly increasing across all 16 x-bands (Spearman vs x = 1.0000, 0 negative steps) |
| Central vs wide lanes | 0.0361 vs 0.0094 (3.8×) |
| Value range | min 0.00181, max 0.27481, peak in the final x band |
| vs Karun Singh's public 8 × 12 grid | Pearson 0.99560, Spearman 0.99311 |
| Level vs Karun | 0.663× — see below |

The **shape** agreement is the validation. The level offset is expected: the
grids were fitted on different corpora and Karun's carries a higher floor
(his min 0.0064 vs our 0.0018). We report it rather than rescaling to match.

`ExpectedThreat.interpolator()` and `rate(use_interpolation=True)` are **dead
paths** in this environment — they need `scipy.interpolate.interp2d`, removed in
SciPy 1.14 (we run 1.17.1), which is importable but raises on call. We own our
resampling with `RegularGridInterpolator`. This is the third broken socceraction
path after the VAEP facade's LightGBM and CatBoost paths.

## VAEP

Two LightGBM binary classifiers over 568 canonical features
(`nb_prev_actions=3`), labels = scores/concedes within the next 10 actions.
`GroupKFold(5)` grouped by `game_id`; metrics pooled out-of-fold.

| | scores | concedes |
|---|---|---|
| Positive rate | 0.01084 | 0.00233 |
| OOF log-loss (baseline) | 0.04716 (0.05984) | 0.01380 (0.01644) |
| OOF ROC-AUC | 0.8162 | 0.8010 |
| OOF Brier skill score | 0.1467 | 0.0585 |
| Mean predicted vs observed | 0.01083 vs 0.01084 | 0.00231 vs 0.00233 |

**One caveat on these figures.** Early stopping selects each fold's iteration count on
that fold's own validation split, and those same predictions form the pooled
out-of-fold vector. The metrics are therefore mildly optimistic by selection
rather than cleanly held out. With ~620,000 rows per fold and 100-round patience
the effect is small, and we report it rather than correct for it; a fully clean
estimate would need a third, untouched split.

**No class reweighting** (`is_unbalance`, `scale_pos_weight`). VAEP consumes the
predicted probabilities as *quantities* — an action's value is a difference of two
probabilities — so calibration matters more than discrimination, and reweighting
destroys it. `vaep_reliability.png` is the out-of-fold reliability curve.

The `concedes` model is intrinsically weaker: its positive rate is 0.233% versus
1.084% for `scores`, because conceding within 10 actions of possession requires a
turnover *and* a goal. This asymmetry is a property of the VAEP formulation, not
a defect in our fit, and it means the defensive component of `vaep_value` is
small in magnitude. DAOE (Phase 4) must not lean on it as its primary signal.

### One deliberate deviation from socceraction

Own goals. Upstream detects them as `type_name.contains("shot") & result ==
owngoal`, but both providers encode own goals as **`bad_touch` + `owngoal`**
(134 StatsBomb, 168 Wyscout), so upstream's own-goal branch is dead code on this
corpus and 134 of 4,093 StatsBomb goals — 3.3%, exactly the gap between our PL
15/16 shot-goal total of 988 and the real 1,026 — went unlabelled. We detect own
goals by `result_name == "owngoal"` on any action type, in `models/vaep_labels.py`,
and prove our implementation identical to upstream on own-goal-free data.

## Sanity checks (as tests, in `tests/test_backbone.py`)

| Check | Result |
|---|---|
| Top-10 VAEP/90 (≥900 min) | **Bale, Messi, Ibrahimović, Di María**, James Rodríguez, Boufal, Suso, **Mahrez**, Pastore, Agirretxe — 5 of 13 curated elite-tier names |
| Messi's rank by VAEP/90 | 2 of 1,388 qualified players (pre-expansion measurement) |
| Messi / Suárez / Neymar ranks | 2 / 16 / 14 — all inside the top 1.2% |
| Deep progression vs own-half sideways passes | +0.01948 vs +0.00084 mean VAEP (23.2×) |
| Team-season VAEP vs goals, headline | r = 0.9877 over 96 teams |
| Team-season VAEP vs goals, **beyond action volume** | r = **0.8801** (volume-only null 0.7373) |
| xT vs VAEP on successful move actions | r = 0.6772 over 2,263,439 moves |

Own goals are excluded from the goals side of the team correlation so both sides
count the same events; shot-goals undercount the real PL total by ~3.7%.

### Three honesty caveats on these checks

They are stated here rather than in a footnote because each one bounds what the
numbers above are allowed to claim.

1. **The 0.9877 team correlation is largely tautological — do not quote it as
   validation.** Goal-scoring actions are 63.9% of mean team total VAEP (31.2 of
   48.9, at 0.7732 mean VAEP each), so summing team VAEP partly re-counts the goals
   it is being correlated against. Worse, summed team VAEP is dominated by team
   *action count*: a constant `vaep_value` scores r = 0.8755, so the naive check has essentially no power.

   The figure that carries real information excludes **all shot attempts** — both
   successful and failed, so the whole shooting channel is removed rather than half
   of it — normalises per game, and keeps only full-season teams (≥34 games, which
   retains 81 teams and drops the 17 sides appearing only in the 2-game Bundesliga
   sample): **r = 0.8801**.

   The null it must beat is *volume*, not noise. Under the identical construction a
   constant value column scores **0.7373** and a permuted one 0.6483, so the honest
   edge of possession value over pure action volume is **0.1428**. Quote 0.8801 with
   that 0.7373 null beside it; quoting either number alone misleads.

   For completeness: excluding only the goal actions rather than all shots gives
   **r = 0.7979**. Both constructions are defensible — what is not defensible is
   reporting one number under the other's label.
2. **The elite-tier check certifies "elite attackers rank top", not "possession
   value is modelled correctly."** Ranking players by goals per 90 alone also puts
   6 of the 13 names in the top 10; ranking by shots per 90 puts 4. The test does
   fail on constant, shuffled and negated value columns, and P(≥4 of 13 in the top
   10 by chance) is 9.4e-7 — but it cannot discriminate *within* the elite band.
3. **The deep-progression check partly measures field position, not progression.**
   Deep passes run start_x 58.4 → end_x 84.7 while sideways passes run 36.4 → 36.8,
   so a value column of `end_x / 105` would pass it. The substantive claim survives
   when tested within start zone — forward vs sideways mean VAEP is 0.00557/0.00151
   in the defensive third, 0.00922/0.00041 in defensive midfield, 0.01728/0.00026
   in attacking midfield and 0.02790/0.00449 in the attacking third — and that
   within-zone form is what the test now pins.

### A property of VAEP worth stating plainly

**Cristiano Ronaldo ranks 95th by VAEP/90 (0.288) despite 35 La Liga goals.** This
is not a defect. VAEP charges high-volume, lower-efficiency shooting: a failed shot
ends the possession and drops the state value, so a player taking many shots at
moderate conversion accumulates negative value alongside the positive. Any reader
of the rankings needs this stated up front, and Layer 2 (PAOE) should not be
expected to inherit a shot-volume-neutral view of attacking output from Layer 1.

## Cross-provider drift

Measured two independent ways in `models/backbone_drift.py`, because Phase 3's
cross-era validation depends on knowing how much difference is provider artefact.

**Transfer drift** — StatsBomb-trained models applied to Wyscout, two-sample KS
on 200,000 sampled actions per side:

| Value | KS | mean SB | mean Wyscout |
|---|---|---|---|
| `vaep_value` | 0.1009 | +0.001606 | +0.003797 |
| `offensive_value` | 0.0862 | +0.001679 | +0.003286 |
| `defensive_value` | 0.0673 | −0.000073 | +0.000511 |
| `xt_value` | 0.1443 | +0.001357 | +0.002511 |

**Native-fit drift** — a Wyscout-native xT grid vs the StatsBomb one: Pearson
**0.9980**, Spearman **0.9956**, level ratio **1.3499**. The Wyscout-native grid is
also monotone toward goal with zero negative steps (min 0.00360, max 0.33681,
centre/wide 3.28).

**Read those two tables together and the picture is clean:** the xT surface *shape*
is essentially provider-independent, while the *level* scales inversely with action
density. Wyscout records ~1,270 actions per game against StatsBomb's ~2,003, so each
Wyscout action carries proportionally more threat — the 1.35× grid level and the
~2.4× per-action mean values are the same phenomenon, not a modelling failure.

This is exactly why **per-action distributions, never per-game counts, are the
comparable unit across providers**, and why Phase 3 must normalise per 90 or by
share before comparing eras.

### The one place transfer genuinely fails: Wyscout penalties

Open play transfers cleanly. Mean `vaep_value` on successful actions differs by
under 0.02 between providers for passes (0.0029 vs 0.0038), dribbles, tackles,
interceptions, take-ons and crosses, and scored open-play shots agree closely
(0.821 vs 0.886). **Penalties do not.**

| | StatsBomb | Wyscout |
|---|---|---|
| `shot_penalty`, mean predicted P(score) | 0.775 | 0.303 |
| `shot_penalty`, mean `vaep_value` | −0.019 | −0.492 |
| `shot_penalty` `start_x` mean / std | 94.50 / **0.11** | 91.26 / **14.62** |

`socceraction.vaep.formula` applies a fixed 0.792453 scoring prior to
`shot_penalty`. Wyscout records penalties across a wide coordinate spread — many
are simply not at the penalty spot — so the StatsBomb-trained model predicts a
low scoring probability for them, and the fixed prior then debits roughly half a
goal from every Wyscout penalty. `shot_freekick` shows a milder version of the
same gap (0.8961 vs 0.6926, scored shots only).

Penalties alone are 0.027% of Wyscout actions (658 of 2,464,092); including all
free-kick shots, the share rises to 0.116%. This is concentrated on penalty takers.
**Phase 3 must exclude penalties from any Wyscout-based player comparison**, or
every Wyscout penalty taker is silently punished for converting. Pinned by
`tests/test_backbone.py::test_wyscout_penalties_carry_a_known_provider_artifact`
so it cannot change without someone noticing.

Action density already differs ~58% between the providers (StatsBomb ~2,003
actions/game vs Wyscout ~1,270), so **per-action distributions are the only
comparable unit** — never per-game counts. Phase 3 must normalise per 90 or by
share before comparing eras.

## Known limitations

1. **Event data only.** No pressures in SPADL, no positioning, no off-ball runs.
   Phase 4 extracts pressures from raw StatsBomb events for exactly this reason.
2. **`concedes` is a weak signal** at a 0.233% base rate; the defensive half of
   `vaep_value` is correspondingly small.
3. **xT values only successful move actions** — passes, crosses and dribbles that
   retain possession. Everything else is NaN by design, and downstream code must
   treat that as a designed absence, not missing data.
4. **The corpus is a decade old.** Accepted deliberately: the contribution is the
   method. See `project.md` §3.
5. **`formula.value`'s "too long ago" cutoff uses `time_seconds`**, which restarts
   each period. At a period boundary the elapsed-time test trips and the prior
   game state is correctly discarded — benign here, but the coincidence is worth
   knowing before anyone refactors that comparison.

## Attribution

StatsBomb open data used under its user agreement — non-commercial, StatsBomb
credit required on published output. Wyscout 2017/18 is CC BY 4.0 (Pappalardo et
al. 2019). See `docs/data-licenses.md`.
