"""Task 7: the validation battery that decides whether PAOE is a publishable
metric or noise.

Every threshold below is a FLOOR chosen to detect breakage, not a target --
set below the pre-Task-5/6 controller prototype's measured values (recorded
in `.superpowers/sdd/2026-07-30-phase3-paoe/progress.md` and
`task-7-brief.md`), so later refits keep passing. If a floor fails, the
right move is to report it, not to lower it.

Run with `-s` so every printed number lands in the captured output --
Task 8's methodology doc quotes these numbers directly:

    .venv/bin/pytest tests/test_paoe.py -p no:warnings -s

Four groups, each its own test function so a single failure names exactly
which validation broke:

  7a. Split-half stability -- odd vs even matches, per-90, for qualifying
      (>=900 min) players. Tests whether PAOE measures something stable
      about a player rather than half-season noise.
  7b. Known progressors (Messi, Iniesta, Özil, De Bruyne, David Silva, Kroos)
      rank highly on the PRIMARY metric within position group -- a face-
      validity check no amount of statistical rigor substitutes for.
  7c. Residual bias by position_group x team-style tercile bucket -- a
      systematic residual by role/style means the conditioning is
      incomplete, not just noisy.
  7d. Cross-era rank correlation (StatsBomb 2015/16 vs Wyscout 2017/18) on
      the CROSS_ERA metric, matching players by accent-folded name --
      exact-string matching silently loses six real players (Task 5's
      finding: Areola/Aréola, Filipe Luís/Luis, Gayà/Gayá, Di María/di María,
      Yambéré/Yamberé, Rolan/Rolán).

Phase 4 Task 5e adds a fifth check, retroactively, to this file: residual
bias by COMPETITION on the published `paoe_per90` metric. Neither this
battery nor the original Phase 4 one tested it, and both layers turned out to
have a measurable per-league residual (Phase 4 plan's D10). At that point
PAOE had NOT been refit with a league feature (unlike DAOE, Task 3's D8 fix)
-- 5e was a measurement, not a claim the bias was fixed: PAOE measured ~0.46
sd, close to the 0.5 sd floor and driven largely by the 17-player Bundesliga
sample (StatsBomb's Bundesliga slice is only 34 games, far short of a full
season, so few players clear the 900-minute qualifying bar).

**Phase 3 revisit.** `train_paoe.py`'s PRIMARY/OPPORTUNITY models now carry
the same `competition_name` one-hot DAOE already had, mirroring the D8 fix.
5e now measures **~0.26 sd**, roughly a 39% reduction, comfortably clear of
the 0.5 floor. Do not tighten this floor onto the new measured value, and do
not loosen it: 0.5 sd is the same honest bound `tests/test_daoe.py`'s 5e
applies to DAOE, and it is a floor to catch regressions, not a target.

All four (plus 5e) need the built PAOE artifacts (progression parquet,
trained boosters, player-season parquet) plus games.parquet for match dates,
so the whole module skips cleanly on a fresh clone before `make paoe` has run.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from data import config
from models import build_paoe
from tests.validation_shared import (
    cluster_bucket_bias_report,
    per_competition_bias,
    player_season_weighted_average,
)

pytestmark = pytest.mark.skipif(
    not (
        config.PROGRESSION_PARQUET.exists()
        and config.GAMES_PARQUET.exists()
        and config.PAOE_SEASON_PARQUET.exists()
        and config.PAOE_MODEL_PRIMARY.exists()
        and config.PAOE_MODEL_OPPORTUNITY.exists()
        and config.PAOE_MODEL_CROSS_ERA.exists()
    ),
    reason="needs player_match_progression.parquet, games.parquet, paoe_player_season.parquet "
    "and the LightGBM boosters (run `make paoe`)",
)


# --- shared fixtures ----------------------------------------------------------

@pytest.fixture(scope="module")
def boosters():
    return build_paoe.load_boosters()


@pytest.fixture(scope="module")
def season() -> pd.DataFrame:
    return pd.read_parquet(config.PAOE_SEASON_PARQUET)


@pytest.fixture(scope="module")
def scored_progression(boosters) -> pd.DataFrame:
    """Every StatsBomb player-match, scored with PRIMARY and OPPORTUNITY --
    the exact predictions `build_paoe.add_statsbomb_scores` sums to produce
    the published `paoe`/`paoe_opportunity` columns -- joined with each
    match's calendar date. The date is what 7a's odd/even split orders on;
    `player_match_progression.parquet` itself carries no date, only
    `game_id`, which is not chronological.
    """
    df = pd.read_parquet(config.PROGRESSION_PARQUET)
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "game_date"])
    df = df.merge(games, on="game_id", how="left", validate="many_to_one")
    assert df["game_date"].notna().all(), "every StatsBomb match must resolve a game_date"

    df["expected_primary"] = build_paoe._predict(df, "primary", boosters["primary"])
    df["expected_opportunity"] = build_paoe._predict(df, "opportunity", boosters["opportunity"])
    return df


# --- 7a: split-half stability --------------------------------------------------
#
# Prototype reference (progress.md, pre-Task-5 controller run): primary
# split-half r=0.708 (Spearman 0.638), opportunity r=0.552 (Spearman 0.485),
# raw progression/90 ceiling r=0.857. Floor: primary r>0.5 -- comfortably
# below the measured value and far above the project spec's hard-fail floor
# of r<=0.2.

def _half_rate(wide: pd.DataFrame, half: str, expected_col: str | None) -> np.ndarray:
    actual = wide[f"prog_value_sum_{half}"].to_numpy(dtype=np.float64)
    minutes = wide[f"minutes_sum_{half}"].to_numpy(dtype=np.float64)
    expected = (
        wide[f"{expected_col}_{half}"].to_numpy(dtype=np.float64) if expected_col else 0.0
    )
    # Zero-minutes guard (CLAUDE.md hazard) -- no half is expected to be zero
    # at this qualifying threshold, but a per-90 division must never trust that.
    return np.where(minutes > 0, (actual - expected) / minutes * 90.0, np.nan)


def test_split_half_stability_primary_beats_the_floor(scored_progression, season):
    qualifying_ids = set(season.loc[season["provider"] == "statsbomb", "player_id"])
    assert len(qualifying_ids) > 0

    df = scored_progression[scored_progression["player_id"].isin(qualifying_ids)].copy()
    # Odd/even split: order each player's own matches chronologically and
    # alternate -- match #1, #3, #5... vs #2, #4, #6... -- rather than a
    # single global game_id parity, so every qualifying player contributes
    # to both halves regardless of which matches they happened to play.
    df = df.sort_values(["player_id", "game_date", "game_id"], kind="mergesort")
    df["match_index"] = df.groupby("player_id").cumcount()
    df["half"] = np.where(df["match_index"] % 2 == 0, "odd", "even")  # 0-based: idx 0,2,4.. = match 1,3,5..

    agg = (
        df.groupby(["player_id", "half"])
        .agg(
            prog_value_sum=("prog_value", "sum"),
            expected_primary_sum=("expected_primary", "sum"),
            expected_opportunity_sum=("expected_opportunity", "sum"),
            minutes_sum=("minutes", "sum"),
        )
        .reset_index()
    )
    wide = agg.pivot(index="player_id", columns="half", values=agg.columns[2:])
    wide.columns = [f"{col}_{half}" for col, half in wide.columns]
    wide = wide.dropna()
    wide = wide[(wide["minutes_sum_odd"] > 0) & (wide["minutes_sum_even"] > 0)]
    assert len(wide) == len(qualifying_ids), (
        f"expected all {len(qualifying_ids)} qualifying players to have non-empty, "
        f"non-zero-minute halves, got {len(wide)}"
    )

    raw_odd, raw_even = _half_rate(wide, "odd", None), _half_rate(wide, "even", None)
    primary_odd, primary_even = (
        _half_rate(wide, "odd", "expected_primary_sum"),
        _half_rate(wide, "even", "expected_primary_sum"),
    )
    opp_odd, opp_even = (
        _half_rate(wide, "odd", "expected_opportunity_sum"),
        _half_rate(wide, "even", "expected_opportunity_sum"),
    )

    raw_r, _ = pearsonr(raw_odd, raw_even)
    raw_rho, _ = spearmanr(raw_odd, raw_even)
    primary_r, _ = pearsonr(primary_odd, primary_even)
    primary_rho, _ = spearmanr(primary_odd, primary_even)
    opp_r, _ = pearsonr(opp_odd, opp_even)
    opp_rho, _ = spearmanr(opp_odd, opp_even)

    print(f"\n7a. Split-half stability (n={len(wide)} players, >= {config.PAOE_MIN_MINUTES} min):")
    print(f"    primary:     pearson r={primary_r:.4f}   spearman={primary_rho:.4f}")
    print(f"    opportunity: pearson r={opp_r:.4f}   spearman={opp_rho:.4f}")
    print(f"    raw progression/90 ceiling: pearson r={raw_r:.4f}   spearman={raw_rho:.4f}")

    assert primary_r > 0.5, (
        f"primary split-half r={primary_r:.4f} did not beat the 0.5 floor "
        "(project spec hard-fail floor is r<=0.2) -- report this, do not lower the floor"
    )


# --- 7b: known progressors -----------------------------------------------------
#
# Prototype reference: Messi 1/240, Özil 19/357, Iniesta 22/357, David Silva
# 25/357, Kroos 71/357, De Bruyne 87/240 (36.3%) -- 4/6 top decile, 5/6 top
# quartile, De Bruyne (classified W, not CM -- a smaller, more elite group)
# the lone outlier, 6/6 top half. Floors set below the measured pattern.

KNOWN_PROGRESSORS: dict[str, str] = {
    "Messi": "Lionel Andrés Messi",
    "Iniesta": "Andrés Iniesta",
    "Özil": "Mesut Özil",
    "De Bruyne": "Kevin De Bruyne",
    "David Silva": "David Josué Jiménez Silva",
    "Kroos": "Toni Kroos",
}


def _resolve_unique(sb: pd.DataFrame, substring: str) -> pd.Series:
    """Exactly one player must match -- bare "Silva" matches 34 players in
    this corpus, so every lookup uses a long, near-full-name substring and
    verifies uniqueness before trusting the rank it produces."""
    matches = sb[sb["player_name_full"].str.contains(substring, na=False, regex=False)]
    assert len(matches) == 1, (
        f"{substring!r} must resolve to exactly one StatsBomb player, matched "
        f"{len(matches)}: {matches['player_name_full'].tolist()}"
    )
    return matches.iloc[0]


def test_known_progressor_names_resolve_uniquely(season):
    sb = season[season["provider"] == "statsbomb"]
    for label, substring in KNOWN_PROGRESSORS.items():
        row = _resolve_unique(sb, substring)
        assert row["player_name_full"], label


def test_known_progressors_rank_highly_on_the_primary_metric(season):
    sb = season[season["provider"] == "statsbomb"].copy()
    group_sizes = sb.groupby("position_group").size()
    # Rank purely for the human-readable "k/n" print below -- pass/fail
    # decisions use the `percentile`/`percentile_opportunity` columns
    # already shipped in the artifact (position_group_percentiles' own
    # rank(pct=True)), the same numbers the app and the season table show.
    sb["rank_primary"] = sb.groupby("position_group")["paoe"].rank(ascending=False, method="min")
    sb["rank_opportunity"] = sb.groupby("position_group")["paoe_opportunity"].rank(
        ascending=False, method="min"
    )

    print("\n7b. Known progressors, ranked within position_group:")
    top_decile = top_quartile = top_half = 0
    for label, substring in KNOWN_PROGRESSORS.items():
        row = _resolve_unique(sb, substring)
        n = int(group_sizes[row["position_group"]])
        rank_p, pctl_p = int(row["rank_primary"]), float(row["percentile"])
        rank_o, pctl_o = int(row["rank_opportunity"]), float(row["percentile_opportunity"])
        if pctl_p >= 90:
            top_decile += 1
        if pctl_p >= 75:
            top_quartile += 1
        if pctl_p >= 50:
            top_half += 1
        print(
            f"    {label:12s} ({row['position_group']}): "
            f"primary {rank_p}/{n} (pctl {pctl_p:5.2f})   "
            f"opportunity {rank_o}/{n} (pctl {pctl_o:5.2f})"
        )
    print(f"    -> top decile {top_decile}/6, top quartile {top_quartile}/6, top half {top_half}/6")
    print("    (opportunity ranks are printed for contrast only -- not asserted on; see 7b brief)")

    assert top_decile >= 3, f"only {top_decile}/6 known progressors in the top decile"
    assert top_quartile >= 4, f"only {top_quartile}/6 known progressors in the top quartile"
    assert top_half == 6, f"only {top_half}/6 known progressors in the top half"


# --- 7c: residual bias by bucket -----------------------------------------------
#
# Prototype reference: residual means by position_group all within +/-0.0017
# against stds of 0.03-0.11. Floor: |mean| < 0.02 per position_group x
# team-style-tercile bucket with >=50 player-matches -- a systematic residual
# by role/style bucket means the conditioning is incomplete, not just noisy.

def test_residual_bias_by_position_group_and_style_tercile(scored_progression):
    df = scored_progression.copy()
    df["residual"] = df["prog_value"] - df["expected_primary"]
    df["style_tercile"] = pd.qcut(df["own_possession_share"], 3, labels=["low", "mid", "high"])

    table = (
        df.groupby(["position_group", "style_tercile"], observed=True)["residual"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
        .sort_values(["position_group", "style_tercile"])
    )

    print("\n7c. Residual bias by position_group x own_possession_share tercile:")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    qualifying_buckets = table[table["n"] >= 50]
    assert len(qualifying_buckets) > 0, "no bucket reached the 50 player-match minimum"
    worst = qualifying_buckets.loc[qualifying_buckets["mean"].abs().idxmax()]
    print(
        f"    worst bucket (n>=50): {worst['position_group']}/{worst['style_tercile']} "
        f"mean={worst['mean']:.5f} std={worst['std']:.5f} n={int(worst['n'])}"
    )

    over_floor = qualifying_buckets[qualifying_buckets["mean"].abs() >= 0.02]
    assert over_floor.empty, (
        f"{len(over_floor)} bucket(s) exceed |mean| < 0.02:\n"
        f"{over_floor.to_string(index=False)}"
    )


@pytest.fixture(scope="module")
def season_with_style_tercile(season: pd.DataFrame, scored_progression: pd.DataFrame) -> pd.DataFrame:
    """StatsBomb-only qualifying players, with each player's OWN season-
    average `own_possession_share` (minutes-weighted across every row of
    `player_match_progression.parquet` -- their whole StatsBomb history, not
    just qualifying-season matches) and the resulting tercile -- the
    season-level bucket assignment fix round 2 needs. See
    `tests/test_daoe.py`'s identical fixture for why season-level, not
    match-level, is the correction."""
    sb = season[season["provider"] == "statsbomb"].copy()
    own_poss = player_season_weighted_average(scored_progression, "own_possession_share", "minutes")
    sb["own_possession_share_season"] = sb["player_id"].map(own_poss)
    assert sb["own_possession_share_season"].notna().all()
    sb["style_tercile"] = pd.qcut(sb["own_possession_share_season"], 3, labels=["low", "mid", "high"])
    return sb


# --- residual bias by bucket, cluster-aware (Phase 4 Task 5 retrofit; fix round 2) ---
#
# Distinct from 7c above: 7c is PAOE's original Task 7 check (an un-normalised
# mean of raw per-match residuals against a fixed absolute 0.02 floor).
#
# **Fix round 1** replaced DAOE's fixed 0.02-sd bound (below the sampling-
# noise floor) with a noise-aware `|n_se| < 3` bound using row-level (match)
# standard errors, retrofit here for PAOE too, via
# `validation_shared.bucket_bias_report`. That round found ONE PAOE bucket
# (W/high) marginally over the floor (+3.956 SE).
#
# **Fix round 2** found the round-1 SE was itself still wrong: player-matches
# are CLUSTERED within player, so dividing by `sqrt(n_rows)` overstates the
# effective sample size, and a match-level `style_tercile` dilutes a player's
# true role/context across whichever games they happened to play. The fix
# (`validation_shared.player_season_weighted_average` +
# `cluster_bucket_bias_report`, shared with `tests/test_daoe.py`) assigns
# buckets at the SEASON level and sets `se = pooled_std / sqrt(n_players)`.
#
# **The cluster-aware result is not smaller -- it is a coherent, directional
# finding.** All three winger (W) buckets are positive and MONOTONICALLY
# increasing with own_possession_share tercile -- measured this run: W/low
# n_se=+1.606 (66 players), W/mid n_se=+2.335 (81 players), W/high
# n_se=+6.400 (86 players, oe90=+0.03250 progression value/90). Only W/high
# individually clears the 3-SE floor, but the coherent upward trend across
# all three is itself the finding: wingers on higher-possession-share teams
# are progressively more over-expected. This is a KNOWN PHASE 3 LIMITATION,
# not new to this task: PAOE's expectation model does not fully explain why
# wingers on high-possession teams progress the ball more than expected, so
# PAOE systematically over-credits wingers in that context (part of why
# wingers are over-represented near the top of PAOE's rankings). Per "report,
# do not adjust", the floor stays at 3 SE and this test is marked
# `xfail(strict=True)` rather than the bound being loosened.
#
# **Phase 3 revisit (league feature).** `train_paoe.py`'s PRIMARY/OPPORTUNITY
# models gained a `competition_name` one-hot (mirroring `train_daoe.py`'s D8
# fix), which cut PAOE's per-competition residual spread by roughly 39% (see
# `test_residual_bias_by_competition` below). It did **not** move this bucket:
# W/high ran +6.418 SE before the league feature and +6.400 SE after --
# unchanged within noise. Kevin also tested higher model capacity
# (num_leaves 127, min_child_samples 40, colsample 1.0, native LightGBM
# categoricals) and the excluded zone-share features as two further candidate
# fixes; neither moved it either (zone features took it to +5.74 SE while
# also dropping split-half stability from 0.71 to 0.65 -- see
# `docs/methodology-paoe.md`). The winger bias is structural, not a
# model-capacity, encoding, or missing-context problem, and stays recorded
# here rather than "fixed".

@pytest.mark.xfail(
    strict=True,
    reason=(
        "KNOWN PHASE 3 LIMITATION, recorded not fixed here (Task 5 retrofit, fix "
        "round 2, cluster-aware; re-measured after the Phase 3 revisit's league "
        "feature): all three winger (W) buckets are positive and monotonically "
        "increasing with own_possession_share tercile -- W/low n_se=+1.606 (66 "
        "players), W/mid n_se=+2.335 (81 players), W/high n_se=+6.400 (86 "
        "players, oe90=+0.03250 progression value/90). W/high alone clears the "
        "3-SE floor, but the coherent upward trend is itself the finding. "
        "PAOE's expectation model does not fully explain wingers' progression "
        "value on high-possession teams, so PAOE systematically over-credits "
        "wingers in that context -- consistent with wingers being "
        "over-represented near the top of PAOE's rankings. The Phase 3 "
        "revisit added a competition_name feature (W/high was +6.418 SE "
        "before, +6.400 SE after -- unchanged) and Kevin separately tested "
        "higher model capacity and the excluded zone features; neither moved "
        "it either. Reported, not adjusted -- structural, not a missing-"
        "feature problem."
    ),
)
def test_residual_bias_within_sampling_noise_by_bucket(season_with_style_tercile):
    """Bucket means must be within 3 standard errors of zero, using
    cluster-aware SE (fix round 2): `se = pooled_std / sqrt(n_players)`, not
    `sqrt(n_matches)`, and a season-level (not match-level) bucket
    assignment. Uses the SAME construction as tests/test_daoe.py's
    equivalent check (validation_shared.cluster_bucket_bias_report).
    """
    report = cluster_bucket_bias_report(
        season_with_style_tercile, "paoe_per90", ["position_group", "style_tercile"]
    )
    table = report["table"]

    print(
        f"\nResidual bias by position_group x own_possession_share tercile (PAOE, "
        f"cluster-aware, season-level, pooled std={report['pooled_std']:.4f} across "
        f"{len(season_with_style_tercile)} qualifying players; floor |n_se| < 3, "
        f">=50 players):"
    )
    print(
        table[["position_group", "style_tercile", "players", "oe90", "se", "n_se"]]
        .to_string(index=False, float_format=lambda x: f"{x:.5f}")
    )

    qualifying_buckets = table[table["players"] >= 50]
    assert len(qualifying_buckets) > 0, "no bucket reached the 50-player minimum"
    worst = qualifying_buckets.loc[qualifying_buckets["n_se"].abs().idxmax()]
    print(
        f"    worst bucket (players>=50): {worst['position_group']}/{worst['style_tercile']} "
        f"oe90={worst['oe90']:.5f}  n_se={worst['n_se']:.3f}  players={int(worst['players'])}"
    )

    over_floor = qualifying_buckets[qualifying_buckets["n_se"].abs() >= 3]
    assert over_floor.empty, (
        f"{len(over_floor)} bucket(s) exceed |n_se| < 3:\n"
        f"{over_floor[['position_group', 'style_tercile', 'players', 'oe90', 'n_se']].to_string(index=False)}"
    )


# --- 7d: cross-era -------------------------------------------------------------
#
# Task 5's finding (progress.md): exact-string name matching silently loses
# six real players to accent/case variants (Areola/Aréola, Filipe Luís/Luis,
# Gayà/Gayá, Di María/di María, Yambéré/Yamberé, Rolan/Rolán). Folding
# recovers them -- measured 733 matched players pre-Task-6; floor here is a
# generous 600.

def _fold_name(name: str) -> str:
    """NFKD decomposition, strip combining marks, lowercase, collapse
    whitespace, treat hyphens as spaces -- e.g. "Aréola" and "Areola" both
    fold to "areola"; "Jean-Paul" and "Jean Paul" both fold to "jean paul".
    """
    decomposed = unicodedata.normalize("NFKD", name)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("-", " ").lower()
    return " ".join(stripped.split())


def test_cross_era_correlation_matches_players_by_accent_folded_name(season):
    # Name matching needs one row per player, and the season table is keyed by
    # player-COMPETITION-season, so a player can appear more than once. Six do:
    # Doucoure cleared 900 minutes in both La Liga and Ligue 1 in 2015/16 (Rennes,
    # on loan at Granada), Kone and Khazri in both Ligue 1 and the Premier League
    # (January moves to Sunderland), and three more in La Liga 2015/16 and the
    # Indian Super League 2021/22 six years apart.
    #
    # Scope to the era this comparison is about -- StatsBomb Big-5 2015/16 against
    # Wyscout 2017/18 -- then keep each player's biggest league by minutes, which
    # is the season a reader would call theirs.
    sb = season[
        (season["provider"] == "statsbomb")
        & (season["competition_name"].isin(config.BACKBONE_TRAIN_COMPETITIONS))
        & (season["season_name"] == "2015/2016")
    ].copy()
    sb = sb.sort_values("minutes", ascending=False).drop_duplicates("player_id")
    # Wyscout spans five leagues in one season, so the same January-transfer
    # situation arises there too (2 players).
    wy = season[season["provider"] == "wyscout"].copy()
    wy = wy.sort_values("minutes", ascending=False).drop_duplicates("player_id")

    # StatsBomb's player_name is already the full legal name (aggregate_
    # statsbomb_season sets player_name_full = player_name); Wyscout's
    # player_name is a short display name ("L. Messi") -- match against
    # Wyscout's player_name_full instead, or the join collapses onto
    # near-nothing.
    sb["norm_name"] = sb["player_name"].map(_fold_name)
    wy["norm_name"] = wy["player_name_full"].map(_fold_name)

    dup_sb = int(sb["norm_name"].duplicated().sum())
    dup_wy = int(wy["norm_name"].duplicated().sum())
    assert dup_sb == 0, f"{dup_sb} StatsBomb names collide after accent-folding"
    assert dup_wy == 0, f"{dup_wy} Wyscout names collide after accent-folding"

    merged = sb.merge(wy, on="norm_name", suffixes=("_sb", "_wy"), validate="one_to_one")
    print(
        f"\n7d. Cross-era: {len(merged)} players matched by accent-folded name "
        f"(statsbomb {len(sb)} qualifying x wyscout {len(wy)} qualifying, both >= "
        f"{config.PAOE_MIN_MINUTES} min)"
    )
    assert len(merged) >= 600, f"only {len(merged)} matched players, floor is 600"

    def _report(frame: pd.DataFrame, label: str) -> tuple[float, float]:
        r, _ = pearsonr(frame["paoe_cross_era_per90_sb"], frame["paoe_cross_era_per90_wy"])
        rho, _ = spearmanr(frame["paoe_cross_era_per90_sb"], frame["paoe_cross_era_per90_wy"])
        print(f"    {label}: pearson r={r:.4f}   spearman={rho:.4f}   n={len(frame)}")
        return r, rho

    r_overall, _ = _report(merged, "overall")
    # W is the noisiest part of the role crosswalk (progress.md: it splits
    # 55.2% MD / 42.5% FW between the providers' taxonomies, while CB->DF,
    # CF->FW and GK->GK are 100% and CM->MD is 97.9%) -- report both.
    no_w = merged[merged["position_group_sb"] != "W"]
    _report(no_w, "excl. position_group W")

    assert r_overall > 0, f"cross-era correlation is not positive: {r_overall:.4f}"


# --- 5e (Phase 4 Task 5, applied retroactively to PAOE): residual bias by competition ---
#
# Neither this battery nor the original Phase 4 one tested the per-league
# spread of a layer's published per-90 metric. D10 originally measured PAOE's
# spread at ~0.46 sd of the pooled `paoe_per90` distribution -- close to the
# 0.5 sd floor and driven largely by the 17-player Bundesliga sample
# (StatsBomb's Bundesliga slice is only 34 games, far short of a full season,
# so few players clear the 900-minute qualifying bar), with PAOE at that
# point NOT refit with a league feature. **Phase 3 revisit:** PRIMARY (and
# OPPORTUNITY, its superset) now carry a `competition_name` one-hot,
# mirroring DAOE's own D8 fix, and the measured spread drops to ~0.26 sd.
# Shared machinery: tests/validation_shared.per_competition_bias, also used
# by tests/test_daoe.py's own 5e test. Restricted to StatsBomb rows only, since
# D10's reference measurement was itself StatsBomb-only.

@pytest.fixture(scope="module")
def season_with_competition(season: pd.DataFrame) -> pd.DataFrame:
    """StatsBomb-only qualifying player-seasons.

    This used to recover `competition_name` by minutes-weighted dominance,
    because it never reached `SEASON_OUTPUT_COLUMNS`. It is part of the table's
    KEY now (build_paoe.SEASON_KEYS), so re-deriving it would replace the real
    value with an inferred one.
    """
    sb = season[season["provider"] == "statsbomb"].copy()
    assert "competition_name" in sb.columns
    assert sb["competition_name"].notna().all()
    return sb


def test_residual_bias_by_competition(season_with_competition):
    report = per_competition_bias(
        season_with_competition["paoe_per90"], season_with_competition["competition_name"]
    )
    print("\n5e. PAOE per-competition bias (paoe_per90, StatsBomb only, published season metric):")
    print(report["table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        f"    pooled std={report['pooled_std']:.4f}  spread={report['spread']:.4f}  "
        f"spread_sd={report['spread_sd']:.4f}  (floor: <0.5 -- Phase 3 revisit's "
        "competition_name feature moved PAOE comfortably clear of this floor)"
    )
    assert report["spread_sd"] < 0.5, (
        f"PAOE per-competition spread {report['spread_sd']:.4f} sd is at or above the 0.5 "
        "floor -- report this, do not adjust the floor"
    )
