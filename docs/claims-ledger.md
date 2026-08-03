# Claims ledger — Football OE

**Generated. Do not hand-edit.** `.venv/bin/python models/build_claims_ledger.py`

Pipeline state: `laliga-expansion-and-frontend-rework` @ `9bcba95`.

## Status key

| status | meaning |
|---|---|
| VERIFIED | number read from a committed artifact; safe to cite |
| SUPERSEDED | real artifact, from a measurement later replaced; must not be cited as current |
| ASSERTED | stated somewhere but the generating artifact was not saved; re-run before citing |

## Corrections carried into this ledger

Three figures in the drafting brief did not survive checking against the
artifacts, and one measurement was found to be wrong rather than merely stale.

| | brief / earlier report said | artifact says |
|---|---|---|
| Shipping backbone fit | 1,214 matches | **1,517** (1,214 is the comparison arm, after removing the 303-game holdout) |
| The 336 invariant | Premier League *match* count | **qualifying-player** count; PL has 380 matches |
| Defects found | six | **seven** (the published match-log scope leak) |
| PAOE / DAOE split-half | 0.6881 / 0.8087 | **0.6956 / 0.8201** |

**Two corrections found at Gate 4 by adversarial review.**

1. An earlier draft claimed pooling would absorb a miscalibrated regime's base
   rate and hide it. That was an inference, not a measurement, and it is WRONG.
   Measured (section A): the pooled arm trains ON the Indian Super League and
   still under-predicts its scoring by 17.4% against the fitted arm's 18.4% --
   a ~1 point improvement. At 7.0% of the pooled training pool, a minority
   regime does not get its base rate absorbed.

2. The shipping model's calibration on the fitted regime (section K, 0.9995) is
   IN-SAMPLE: score_actions uses the model refit on all fitting-pool rows. The
   held-out regimes in the same table are out-of-sample, so the two are not
   comparable and 0.9995 must not be quoted as held-out calibration. Section A
   is the consistent comparison: every cell there is out-of-sample, and the
   fitted regime reads 1.0544 on held-out games, not 0.9995. Those K rows are
   marked ASSERTED for that reason.

The reliability correction is a measurement error, not drift. Split-half was
computed per PLAYER over the whole corpus, so for the ~750 players appearing in
more than one competition the odd/even halves interleaved Big-5 2015/16 with
World Cup 2018-2024 and Indian Super League 2021/22 football. The published
metric is a 2015/16 Premier League and La Liga figure. Rows R12 and R13 keep the superseded reading so the size of the error stays visible.

Every quantitative claim either paper may make, with the exact file and key it
comes from. Nothing here is transcribed from a test run or a conversation: a
number with no artifact behind it drifts, which is how PAOE's bad-control R² came
to be quoted as 0.538/0.396 against an artifact reading 0.539/0.397.

Regenerate after any pipeline change, and diff it. A ledger that is not
regenerated is the thing it exists to prevent.

## Corpus

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| C1 | Games, total | `3,884` | `data/processed/games.parquet` | `row count` | VERIFIED |
| C2 | Games, StatsBomb (scored) | `1,946` | `data/processed/games.parquet` | `provider == statsbomb` | VERIFIED |
| C3 | Games, Wyscout (transfer-scored) | `1,938` | `data/processed/games.parquet` | `provider == wyscout` | VERIFIED |
| C4 | SPADL actions, total | `6,342,340` | `data/processed/spadl_actions.parquet` | `row count` | VERIFIED |
| C5 | Backbone FITTED pool (shipping) | `1,517 matches` | `data/config.py` | `BACKBONE_TRAIN_POOL` | VERIFIED |
| C6 | Backbone fitted, games actually used | `1,517` | `models/artifacts/vaep_metrics.json` | `n_games` | VERIFIED |
| C7 | Backbone train_pool flag | `fitted` | `models/artifacts/vaep_metrics.json` | `train_pool` | VERIFIED |
| C8 | Held-out competition-seasons (scored, never fitted) | `7` | `data/config.py` | `STATSBOMB_TARGETS − BACKBONE_TRAIN_POOL` | VERIFIED |
| C9 | Games quarantined (wrong coordinate frame) | `3` | `data/processed/quarantined_games.json` | `row count` | VERIFIED |

## Possession-value backbone

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| B1 | xT grid shape | `12 × 16` | `data/config.py` | `XT_GRID_W/L` | VERIFIED |
| B2 | xT vs Karun Singh's public grid, Pearson | `0.995595` | `models/artifacts/xt_metrics.json` | `karun_reference.pearson` | VERIFIED |
| B3 | xT vs Karun, Spearman | `0.993108` | `models/artifacts/xt_metrics.json` | `karun_reference.spearman` | VERIFIED |
| B4 | VAEP scores OOF ROC-AUC | `0.8162` | `models/artifacts/vaep_metrics.json` | `scores.out_of_fold.roc_auc` | VERIFIED |
| B5 | VAEP scores OOF log-loss | `0.04708` | `models/artifacts/vaep_metrics.json` | `scores.out_of_fold.log_loss` | VERIFIED |
| B6 | VAEP scores baseline log-loss | `0.05972` | `models/artifacts/vaep_metrics.json` | `scores.out_of_fold.baseline_log_loss` | VERIFIED |
| B7 | VAEP scores Brier skill | `0.1470` | `models/artifacts/vaep_metrics.json` | `scores.out_of_fold.brier_skill_score` | VERIFIED |
| B8 | VAEP concedes OOF ROC-AUC | `0.8010` | `models/artifacts/vaep_metrics.json` | `concedes.out_of_fold.roc_auc` | VERIFIED |
| B9 | VAEP concedes OOF log-loss | `0.01376` | `models/artifacts/vaep_metrics.json` | `concedes.out_of_fold.log_loss` | VERIFIED |
| B10 | VAEP concedes baseline log-loss | `0.01634` | `models/artifacts/vaep_metrics.json` | `concedes.out_of_fold.baseline_log_loss` | VERIFIED |
| B11 | VAEP concedes Brier skill | `0.0572` | `models/artifacts/vaep_metrics.json` | `concedes.out_of_fold.brier_skill_score` | VERIFIED |

## Generalisation test: fitted vs pooled

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| G1 | Held-out Big-5 games (both arms, same set) | `303` | `models/artifacts/backbone_compare.json` | `n_holdout_games` | VERIFIED |
| G2 | Fitted arm, training games | `1,214` | `models/artifacts/backbone_compare.json` | `n_fit_games.fitted` | VERIFIED |
| G3 | Pooled arm, training games | `1,643` | `models/artifacts/backbone_compare.json` | `n_fit_games.all` | VERIFIED |
| G4 | Split seed (deterministic) | `20260802` | `models/artifacts/backbone_compare.json` | `seed` | VERIFIED |
| G5 | scores, fitted arm, AUC on held-out Big-5 | `0.81429` | `models/artifacts/backbone_compare.json` | `arms.fitted.scores.auc` | VERIFIED |
| G6 | scores, fitted arm, log-loss | `0.045143` | `models/artifacts/backbone_compare.json` | `arms.fitted.scores.log_loss` | VERIFIED |
| G7 | scores, all arm, AUC on held-out Big-5 | `0.81556` | `models/artifacts/backbone_compare.json` | `arms.all.scores.auc` | VERIFIED |
| G8 | scores, all arm, log-loss | `0.045079` | `models/artifacts/backbone_compare.json` | `arms.all.scores.log_loss` | VERIFIED |
| G9 | scores, AUC delta (pooled − fitted) | `+0.00127` | `models/artifacts/backbone_compare.json` | `verdict.scores.auc_delta_all_minus_fitted` | VERIFIED |
| G10 | concedes, fitted arm, AUC on held-out Big-5 | `0.79651` | `models/artifacts/backbone_compare.json` | `arms.fitted.concedes.auc` | VERIFIED |
| G11 | concedes, fitted arm, log-loss | `0.012377` | `models/artifacts/backbone_compare.json` | `arms.fitted.concedes.log_loss` | VERIFIED |
| G12 | concedes, all arm, AUC on held-out Big-5 | `0.79622` | `models/artifacts/backbone_compare.json` | `arms.all.concedes.auc` | VERIFIED |
| G13 | concedes, all arm, log-loss | `0.012357` | `models/artifacts/backbone_compare.json` | `arms.all.concedes.log_loss` | VERIFIED |
| G14 | concedes, AUC delta (pooled − fitted) | `-0.00029` | `models/artifacts/backbone_compare.json` | `verdict.concedes.auc_delta_all_minus_fitted` | VERIFIED |

## Calibration by regime, BOTH arms, all out-of-sample

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| A1 | fitted_big5_club: games | `303` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.n_games` | VERIFIED |
| A2 | fitted_big5_club: scores observed | `0.010215` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.scores.observed` | VERIFIED |
| A3 | fitted_big5_club: scores pred/obs, fitted arm | `1.0544` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.scores.fitted.ratio_predicted_over_observed` | VERIFIED |
| A4 | fitted_big5_club: scores pred/obs, all arm | `1.0600` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.scores.all.ratio_predicted_over_observed` | VERIFIED |
| A5 | fitted_big5_club: concedes observed | `0.002014` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.concedes.observed` | VERIFIED |
| A6 | fitted_big5_club: concedes pred/obs, fitted arm | `1.1646` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.concedes.fitted.ratio_predicted_over_observed` | VERIFIED |
| A7 | fitted_big5_club: concedes pred/obs, all arm | `1.1918` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.fitted_big5_club.concedes.all.ratio_predicted_over_observed` | VERIFIED |
| A8 | heldout_tournament: games | `314` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.n_games` | VERIFIED |
| A9 | heldout_tournament: scores observed | `0.010202` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.scores.observed` | VERIFIED |
| A10 | heldout_tournament: scores pred/obs, fitted arm | `1.0396` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.scores.fitted.ratio_predicted_over_observed` | VERIFIED |
| A11 | heldout_tournament: scores pred/obs, all arm | `1.0317` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.scores.all.ratio_predicted_over_observed` | VERIFIED |
| A12 | heldout_tournament: concedes observed | `0.002127` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.concedes.observed` | VERIFIED |
| A13 | heldout_tournament: concedes pred/obs, fitted arm | `1.0766` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.concedes.fitted.ratio_predicted_over_observed` | VERIFIED |
| A14 | heldout_tournament: concedes pred/obs, all arm | `1.0945` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_tournament.concedes.all.ratio_predicted_over_observed` | VERIFIED |
| A15 | heldout_isl: games | `115` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.n_games` | VERIFIED |
| A16 | heldout_isl: scores observed | `0.013736` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.scores.observed` | VERIFIED |
| A17 | heldout_isl: scores pred/obs, fitted arm | `0.8157` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.scores.fitted.ratio_predicted_over_observed` | VERIFIED |
| A18 | heldout_isl: scores pred/obs, all arm | `0.8259` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.scores.all.ratio_predicted_over_observed` | VERIFIED |
| A19 | heldout_isl: concedes observed | `0.004010` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.concedes.observed` | VERIFIED |
| A20 | heldout_isl: concedes pred/obs, fitted arm | `0.6664` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.concedes.fitted.ratio_predicted_over_observed` | VERIFIED |
| A21 | heldout_isl: concedes pred/obs, all arm | `0.6921` | `models/artifacts/backbone_compare.json` | `calibration_by_regime_by_arm.heldout_isl.concedes.all.ratio_predicted_over_observed` | VERIFIED |

## Calibration of the SHIPPING model (fitted regime is IN-SAMPLE)

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| K1 | fitted_big5_club: games | `1,517` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.n_games` | VERIFIED |
| K2 | fitted_big5_club: scores predicted | `0.010811` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.scores.predicted` | VERIFIED |
| K3 | fitted_big5_club: scores observed | `0.010817` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.scores.observed` | VERIFIED |
| K4 | fitted_big5_club: scores predicted/observed | `0.9995` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.scores.ratio_predicted_over_observed` | ASSERTED |
| K5 | fitted_big5_club: concedes predicted | `0.002302` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.concedes.predicted` | VERIFIED |
| K6 | fitted_big5_club: concedes observed | `0.002311` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.concedes.observed` | VERIFIED |
| K7 | fitted_big5_club: concedes predicted/observed | `0.9958` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.fitted_big5_club.concedes.ratio_predicted_over_observed` | ASSERTED |
| K8 | heldout_isl: games | `115` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.n_games` | VERIFIED |
| K9 | heldout_isl: scores predicted | `0.011094` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.scores.predicted` | VERIFIED |
| K10 | heldout_isl: scores observed | `0.013736` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.scores.observed` | VERIFIED |
| K11 | heldout_isl: scores predicted/observed | `0.8076` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.scores.ratio_predicted_over_observed` | VERIFIED |
| K12 | heldout_isl: concedes predicted | `0.002610` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.concedes.predicted` | VERIFIED |
| K13 | heldout_isl: concedes observed | `0.004010` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.concedes.observed` | VERIFIED |
| K14 | heldout_isl: concedes predicted/observed | `0.6510` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_isl.concedes.ratio_predicted_over_observed` | VERIFIED |
| K15 | heldout_tournament: games | `314` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.n_games` | VERIFIED |
| K16 | heldout_tournament: scores predicted | `0.010524` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.scores.predicted` | VERIFIED |
| K17 | heldout_tournament: scores observed | `0.010202` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.scores.observed` | VERIFIED |
| K18 | heldout_tournament: scores predicted/observed | `1.0315` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.scores.ratio_predicted_over_observed` | VERIFIED |
| K19 | heldout_tournament: concedes predicted | `0.002233` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.concedes.predicted` | VERIFIED |
| K20 | heldout_tournament: concedes observed | `0.002127` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.concedes.observed` | VERIFIED |
| K21 | heldout_tournament: concedes predicted/observed | `1.0498` | `models/artifacts/validation_metrics.json` | `calibration_by_regime.by_regime.heldout_tournament.concedes.ratio_predicted_over_observed` | VERIFIED |

## Expectation models, and the bad-control decision

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| M1 | PAOE primary OOF R² | `0.3963` | `models/artifacts/paoe_metrics.json` | `primary.out_of_fold.r2` | VERIFIED |
| M2 | PAOE primary features | `54` | `models/artifacts/paoe_metrics.json` | `primary.n_features` | VERIFIED |
| M3 | PAOE opportunity OOF R² | `0.5405` | `models/artifacts/paoe_metrics.json` | `opportunity.out_of_fold.r2` | VERIFIED |
| M4 | PAOE opportunity features | `67` | `models/artifacts/paoe_metrics.json` | `opportunity.n_features` | VERIFIED |
| M5 | PAOE training rows | `55,144` | `models/artifacts/paoe_metrics.json` | `primary.out_of_fold.n` | VERIFIED |
| M6 | PAOE distinct players (fold groups) | `4,350` | `models/artifacts/paoe_metrics.json` | `primary.n_players` | VERIFIED |
| M7 | DAOE primary OOF R² | `0.6869` | `models/artifacts/daoe_metrics.json` | `primary.out_of_fold.r2` | VERIFIED |
| M8 | DAOE no_competition OOF R² | `0.6817` | `models/artifacts/daoe_metrics.json` | `no_competition.out_of_fold.r2` | VERIFIED |

## Reliability (published cohort, season grain)

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| R1 | paoe_primary split-half Pearson | `0.6956` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_primary.pearson` | VERIFIED |
| R2 | paoe_primary split-half Spearman | `0.6505` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_primary.spearman` | VERIFIED |
| R3 | paoe_opportunity split-half Pearson | `0.4905` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_opportunity.pearson` | VERIFIED |
| R4 | paoe_opportunity split-half Spearman | `0.4501` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_opportunity.spearman` | VERIFIED |
| R5 | paoe_raw_ceiling split-half Pearson | `0.8652` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_raw_ceiling.pearson` | VERIFIED |
| R6 | paoe_raw_ceiling split-half Spearman | `0.8596` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_raw_ceiling.spearman` | VERIFIED |
| R7 | daoe_primary split-half Pearson | `0.8201` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.daoe_primary.pearson` | VERIFIED |
| R8 | daoe_primary split-half Spearman | `0.8107` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.daoe_primary.spearman` | VERIFIED |
| R9 | daoe_raw_ceiling split-half Pearson | `0.9392` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.daoe_raw_ceiling.pearson` | VERIFIED |
| R10 | daoe_raw_ceiling split-half Spearman | `0.8929` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.daoe_raw_ceiling.spearman` | VERIFIED |
| R11 | Units in the split-half | `679` | `models/artifacts/validation_metrics.json` | `reliability.published_cohort.paoe_primary.n` | VERIFIED |
| R12 | PAOE, superseded player-grain measurement | `0.6942` | `models/artifacts/validation_metrics.json` | `reliability.superseded_player_grain_whole_corpus.paoe_primary.pearson` | SUPERSEDED |
| R13 | DAOE, superseded player-grain measurement | `0.8083` | `models/artifacts/validation_metrics.json` | `reliability.superseded_player_grain_whole_corpus.daoe_primary.pearson` | SUPERSEDED |

## Cross-era validation

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| X1 | Players matched across eras | `712` | `models/artifacts/validation_metrics.json` | `cross_era.n_matched` | VERIFIED |
| X2 | Cross-era Pearson | `0.5446` | `models/artifacts/validation_metrics.json` | `cross_era.pearson` | VERIFIED |
| X3 | Cross-era Spearman | `0.4736` | `models/artifacts/validation_metrics.json` | `cross_era.spearman` | VERIFIED |
| X4 | Cross-era Pearson, excluding wingers | `0.5509` | `models/artifacts/validation_metrics.json` | `cross_era.excluding_wingers.pearson` | VERIFIED |

## Ground truth

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| T1 | Cohort | `Premier League 2015/2016 central midfielders, >= 900 min` | `models/artifacts/validation_metrics.json` | `kante_ground_truth.cohort` | VERIFIED |
| T2 | Cohort size | `85` | `models/artifacts/validation_metrics.json` | `kante_ground_truth.cohort_size` | VERIFIED |
| T3 | Kanté rank, raw all-eight per 90 | `1` | `models/artifacts/validation_metrics.json` | `kante_ground_truth.raw_all_eight_per90.rank` | VERIFIED |
| T4 | Kanté rank, pressures only per 90 | `4` | `models/artifacts/validation_metrics.json` | `kante_ground_truth.raw_pressures_per90.rank` | VERIFIED |
| T5 | Kanté rank, DAOE per 90 | `4` | `models/artifacts/validation_metrics.json` | `kante_ground_truth.daoe_per90.rank` | VERIFIED |
| T6 | Kanté DAOE per 90 | `10.575` | `models/artifacts/validation_metrics.json` | `kante_ground_truth.daoe_per90.value` | VERIFIED |

## Published output

| # | Claim | Value | Source | Key | Status |
|---|---|---|---|---|---|
| P1 | Published cohort | `679` | `app/data/meta.json` | `counts.rankings_players` | VERIFIED |
| P2 | Published, La Liga | `343` | `app/data/meta.json` | `counts.rankings_by_competition.La Liga` | VERIFIED |
| P3 | Published, Premier League | `336` | `app/data/meta.json` | `counts.rankings_by_competition.Premier League` | VERIFIED |
| P4 | Qualifying minutes threshold | `900` | `data/config.py` | `DAOE_MIN_MINUTES` | VERIFIED |
| P5 | Bootstrap resamples | `1000` | `app/data/meta.json` | `confidence_intervals.n_resamples` | VERIFIED |
| P6 | CI level | `0.9` | `app/data/meta.json` | `confidence_intervals.level` | VERIFIED |
| P7 | Players whose PAOE interval contains zero | `337 of 679` | `app/data/rankings.json` | `computed from paoe_ci_lower/upper_per90` | VERIFIED |
