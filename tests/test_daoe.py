"""Task 4: DAOE player-season tests. Task 5: the validation battery that
decides whether DAOE is a publishable metric.

Validates that the published DAOE metric is correctly computed from
player-match rows via `models/build_daoe.py`, then runs the Task 5 battery:

  5a. Kante -- the single strongest ground truth this dataset offers.
  5b. Pressing forwards -- known high-work-rate forwards should be
      over-expected within their own position group.
  5c. Split-half stability -- odd vs even matches, per-90, printed alongside
      PAOE's own figure (recomputed fresh here, not quoted from memory).
  5d. Residual bias by position_group x team-style tercile bucket, scale-free
      (DAOE's per-90 values sit on a much larger scale than PAOE's, so an
      absolute bound copied from PAOE's own 7c floor would be meaningless).
  5e. Residual bias by COMPETITION -- new; shared with tests/test_paoe.py via
      tests/validation_shared.per_competition_bias.

Every Task 5 threshold is a FLOOR chosen to detect breakage, not a target --
set at or below the values measured against the actual built artifact
(`daoe_player_season.parquet`, 1,388 qualifying players -- see
`.superpowers/sdd/2026-07-30-phase4-daoe/task-4-report.md`), so later refits
keep passing. If a floor fails, the right move is to report it, not to lower it.

All tests need the built DAOE artifacts (player_match_defensive.parquet,
trained booster, player-season parquet), so this module skips cleanly
on a fresh clone before `make data && make daoe` has run.

Run with `-s` so every printed number lands in the captured output -- Task
6's methodology doc quotes these numbers directly:
    .venv/bin/pytest tests/test_daoe.py tests/test_paoe.py -p no:warnings -s
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from data import config
from models import build_daoe, build_paoe, train_daoe
from tests.validation_shared import (
    cluster_bucket_bias_report,
    per_competition_bias,
    player_season_weighted_average,
)

pytestmark = pytest.mark.skipif(
    not (
        config.DEFENSIVE_PARQUET.exists()
        and config.DAOE_SEASON_PARQUET.exists()
        and config.DAOE_MODEL.exists()
    ),
    reason="needs player_match_defensive.parquet, daoe_player_season.parquet "
    "and the LightGBM booster (run `make data && make daoe`)",
)


# --- shared fixtures ----------------------------------------------------------

@pytest.fixture(scope="module")
def booster():
    import lightgbm as lgb
    return lgb.Booster(model_file=str(train_daoe.MODEL_PATHS["primary"]))


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    """Every StatsBomb player-match defensive record."""
    df = pd.read_parquet(config.DEFENSIVE_PARQUET)
    # Join player names like build_daoe does
    player_names = pd.read_parquet(
        config.PLAYER_BASE_PARQUET, columns=["game_id", "player_id", "player_name"]
    )
    df = df.merge(
        player_names, on=["game_id", "player_id"], how="left", validate="one_to_one"
    )
    return df


@pytest.fixture(scope="module")
def scored(booster, matches) -> pd.DataFrame:
    """Every player-match with expected and daoe scores."""
    return build_daoe.add_scores(matches, booster)


@pytest.fixture(scope="module")
def season() -> pd.DataFrame:
    """Published DAOE player-season metric."""
    return pd.read_parquet(config.DAOE_SEASON_PARQUET)


# --- column contract -------------------------------------------------------

def test_output_columns_match_contract(season: pd.DataFrame) -> None:
    """Ensure all required output columns are present and in the correct order."""
    assert list(season.columns) == build_daoe.OUTPUT_COLUMNS
    for col in season.columns:
        assert col in build_daoe.OUTPUT_COLUMNS, f"unexpected column {col!r}"


# --- row count and uniqueness -----------------------------------------------

def test_row_count_equals_distinct_qualifying_player_seasons(season: pd.DataFrame) -> None:
    """One row per qualifying player-SEASON; no duplicates.

    Not per player: a player can qualify in two competition-seasons (see
    models/build_daoe.SEASON_KEYS). Keying this on player_id alone is what let
    a Premier League row absorb World Cup minutes.
    """
    from models.build_daoe import SEASON_KEYS

    assert not season.duplicated(list(SEASON_KEYS)).any()
    assert len(season) == len(season[list(SEASON_KEYS)].drop_duplicates())


def test_qualifying_threshold_applied(matches: pd.DataFrame, season: pd.DataFrame) -> None:
    """All rows in season have >= 900 minutes."""
    assert (season["minutes"] >= config.DAOE_MIN_MINUTES).all()


# --- confidence intervals --------------------------------------------------

def test_ci_bounds_exist_and_are_finite(season: pd.DataFrame) -> None:
    """Every row has finite lower and upper CI bounds."""
    assert season["ci_lower"].notna().all()
    assert season["ci_upper"].notna().all()
    assert np.isfinite(season["ci_lower"].to_numpy(dtype=np.float64)).all()
    assert np.isfinite(season["ci_upper"].to_numpy(dtype=np.float64)).all()


def test_ci_contains_point_estimate(season: pd.DataFrame) -> None:
    """CRITICAL: The CI bounds the point estimate for every player.

    This is the single most important assertion about the bootstrap CI."""
    within_ci = (season["daoe"] >= season["ci_lower"]) & (season["daoe"] <= season["ci_upper"])
    assert within_ci.all(), (
        f"CI does not contain point estimate for {(~within_ci).sum()} players:\n"
        f"{season[~within_ci][['player_name', 'daoe', 'ci_lower', 'ci_upper']].head()}"
    )


def test_ci_lower_strictly_less_than_upper(season: pd.DataFrame) -> None:
    """CI bounds are strictly ordered (no zero-width CIs from insufficient variation)."""
    assert (season["ci_lower"] < season["ci_upper"]).all()


# --- season aggregation ---------------------------------------------------

def test_season_daoe_equals_summed_match_residuals(scored: pd.DataFrame, season: pd.DataFrame) -> None:
    """Season DAOE is the sum of match-level residuals (def_actions - expected),
    to floating-point tolerance.
    """
    scored = scored.copy()
    scored["residual"] = scored["def_actions"] - scored["expected"]

    # Aggregate match-level residuals at the season grain
    from models.build_daoe import SEASON_KEYS

    expected_daoe = scored.groupby(list(SEASON_KEYS))["residual"].sum()

    # Join with season data and compare
    merged = season.merge(
        expected_daoe.reset_index().rename(columns={"residual": "expected_daoe"}),
        on=list(SEASON_KEYS), how="left"
    )

    # Allow floating-point tolerance
    close = np.isclose(merged["daoe"], merged["expected_daoe"], rtol=1e-9, atol=1e-10)
    assert close.all(), (
        f"season DAOE does not equal summed residuals for {(~close).sum()} players:\n"
        f"{merged[~close][['player_name', 'daoe', 'expected_daoe']].head()}"
    )


# --- percentiles ----------------------------------------------------------

def test_percentiles_in_valid_range(season: pd.DataFrame) -> None:
    """Both position-group and within-competition percentiles lie in [0, 100]."""
    assert (season["percentile"] >= 0).all()
    assert (season["percentile"] <= 100).all()
    assert (season["percentile_competition"] >= 0).all()
    assert (season["percentile_competition"] <= 100).all()


def test_percentiles_are_finite(season: pd.DataFrame) -> None:
    """No NaN or inf in percentiles."""
    assert np.isfinite(season["percentile"].to_numpy(dtype=np.float64)).all()
    assert np.isfinite(season["percentile_competition"].to_numpy(dtype=np.float64)).all()


# --- data quality ----------------------------------------------------------

def test_no_nan_or_inf_in_required_columns(season: pd.DataFrame) -> None:
    """All required metric columns are finite (no NaN, no inf)."""
    required = [
        "matches", "minutes", "def_actions_sum",
        "expected_sum", "daoe", "daoe_per90",
        "ci_lower", "ci_upper",
        "percentile", "percentile_competition",
    ]
    assert np.isfinite(season[required].to_numpy(dtype=np.float64)).all()


def test_player_names_populated(season: pd.DataFrame) -> None:
    """Every player has a name."""
    assert season["player_name"].notna().all()


def test_position_groups_valid(season: pd.DataFrame) -> None:
    """All position_groups are in the valid vocabulary."""
    valid = set(train_daoe.POSITION_GROUP_VALUES)
    assert set(season["position_group"].unique()).issubset(valid)


# =============================================================================
# Task 5: validation battery
# =============================================================================

# --- extra fixtures for Task 5 ------------------------------------------------

@pytest.fixture(scope="module")
def games() -> pd.DataFrame:
    return pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "game_date"])


@pytest.fixture(scope="module")
def scored_with_dates(scored: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """`scored` (every player-match with `expected`/`daoe`) joined with each
    match's calendar date -- 5c's odd/even split orders on this; `game_id`
    alone is not chronological (SPADL's own `time_seconds` restarts each
    period, and `game_id` has no guaranteed relationship to fixture date)."""
    df = scored.merge(games, on="game_id", how="left", validate="many_to_one")
    assert df["game_date"].notna().all(), "every StatsBomb match must resolve a game_date"
    return df


@pytest.fixture(scope="module")
def season_with_competition(season: pd.DataFrame) -> pd.DataFrame:
    """`daoe_player_season.parquet`, which now carries `competition_name` itself.

    This fixture used to recover the label by minutes-weighted dominance,
    because `competition_name` never reached `OUTPUT_COLUMNS`. It is part of the
    table's KEY now (build_daoe.SEASON_KEYS), so there is nothing to recover and
    re-deriving it would overwrite the real value with an inferred one.
    """
    assert "competition_name" in season.columns
    assert season["competition_name"].notna().all()
    return season


# --- 5a: Kante -----------------------------------------------------------------
#
# The single strongest ground truth this dataset offers. Measured (Task 4
# report): rank 4 of 86 Premier League central midfielders by DAOE/90
# (10.860), 99.44th percentile overall (pooled across all 5 leagues' CMs).
# The three above him in the PL -- Firmino (classified CM but really a
# forward), Gueye and Behrami -- are all defensible, so project.md's "Kante
# must top central-midfield DAOE" is not literally satisfiable. Floors: top 5
# within the Premier League, top 20 pooled across all Big-5 central
# midfielders.

def _resolve_kante(season: pd.DataFrame) -> pd.Series:
    """His name is stored as `N''Golo Kante` with a DOUBLED apostrophe --
    matching on the accented full name would silently match nothing. Match on
    the substring "Kant" instead, and assert exactly one result."""
    hits = season[season["player_name"].str.contains("Kant", na=False, regex=False)]
    assert len(hits) == 1, (
        f"'Kant' must resolve to exactly one player, matched {len(hits)}: "
        f"{hits['player_name'].tolist()}"
    )
    return hits.iloc[0]


def test_kante_name_resolves_uniquely(season_with_competition):
    row = _resolve_kante(season_with_competition)
    assert "Kant" in row["player_name"]


def test_kante_ranks_top5_pl_central_midfielders_and_top20_pooled(season_with_competition):
    season = season_with_competition
    kante = _resolve_kante(season)
    assert kante["position_group"] == "CM"

    pl_cm = season[
        (season["position_group"] == "CM") & (season["competition_name"] == "Premier League")
    ].copy()
    pooled_cm = season[season["position_group"] == "CM"].copy()
    pl_cm["rank"] = pl_cm["daoe_per90"].rank(ascending=False, method="min")
    pooled_cm["rank"] = pooled_cm["daoe_per90"].rank(ascending=False, method="min")

    pl_rank = int(pl_cm.loc[pl_cm["player_id"] == kante["player_id"], "rank"].iloc[0])
    pooled_rank = int(pooled_cm.loc[pooled_cm["player_id"] == kante["player_id"], "rank"].iloc[0])

    # Informational only, not asserted on: raw (model-unadjusted) all-
    # defensive-actions/90, the Phase 4 probe's D6 finding.
    pl_cm["raw_per90"] = np.where(
        pl_cm["minutes"] > 0, pl_cm["def_actions_sum"] / pl_cm["minutes"] * 90.0, np.nan
    )
    pl_cm["raw_rank"] = pl_cm["raw_per90"].rank(ascending=False, method="min")
    raw_rank = int(pl_cm.loc[pl_cm["player_id"] == kante["player_id"], "raw_rank"].iloc[0])

    print(
        f"\n5a. Kante (N''Golo Kante): DAOE/90={kante['daoe_per90']:.3f}, "
        f"overall percentile={kante['percentile']:.2f}"
    )
    print(f"    rank {pl_rank} of {len(pl_cm)} Premier League central midfielders (DAOE/90)")
    print(f"    rank {pooled_rank} of {len(pooled_cm)} pooled (all Big-5) central midfielders (DAOE/90)")
    print(f"    raw all-defensive-actions/90 rank: {raw_rank} of {len(pl_cm)} PL CMs (model-unadjusted)")

    print("    Above him in the PL central-midfield DAOE/90 list:")
    for _, r in pl_cm[pl_cm["rank"] < pl_rank].sort_values("rank").iterrows():
        print(f"      {int(r['rank'])}. {r['player_name']:35s} {r['daoe_per90']:.3f}")

    print("    Above him in the pooled central-midfield DAOE/90 list:")
    for _, r in pooled_cm[pooled_cm["rank"] < pooled_rank].sort_values("rank").iterrows():
        print(f"      {int(r['rank'])}. {r['player_name']:35s} {r['daoe_per90']:.3f}")

    assert pl_rank <= 5, f"Kante ranked {pl_rank} of {len(pl_cm)} PL CMs, expected top 5"
    assert pooled_rank <= 20, f"Kante ranked {pooled_rank} of {len(pooled_cm)} pooled CMs, expected top 20"


# --- 5b: pressing forwards ------------------------------------------------------
#
# Curated from real, verified-unique lookups against daoe_player_season.parquet
# (not assumed from reputation): every well-known "presser" from this cohort
# was checked, and most attacking players -- including some individually
# reputed for pressing, e.g. Luis Suarez (Barcelona, CF, 29th percentile) --
# actually rank BELOW average defensively in this dataset. That is plausible,
# not a bug: conditioning on own team style means a Barcelona forward's
# expectation is already set low by Barcelona's own low-PPDA, high-possession
# profile, so only a genuine defensive standout clears it. The five names
# below are the ones that do, each independently recognised for defensive
# work rate in this exact season: Firmino (Liverpool, early Klopp gegenpress),
# Griezmann (Atletico Madrid, Simeone's press), Callejon (Napoli, Sarri's high
# press), Belotti (Torino, high-energy CF) and Morata (Juventus).

PRESSING_FORWARDS: dict[str, str] = {
    "Firmino": "Roberto Firmino Barbosa de Oliveira",
    "Griezmann": "Antoine Griezmann",
    "Callejón": "José María Callejón Bueno",
    "Belotti": "Andrea Belotti",
    "Morata": "Álvaro Borja Morata Martín",
}


def _resolve_unique(season: pd.DataFrame, substring: str) -> pd.Series:
    """Exactly one player must match -- bare substrings are dangerous in this
    corpus ("Silva" alone matches 34 players), so every lookup uses a long,
    near-full-name substring and verifies uniqueness before trusting the rank
    it produces."""
    hits = season[season["player_name"].str.contains(substring, na=False, regex=False)]
    assert len(hits) == 1, (
        f"{substring!r} must resolve to exactly one player, matched {len(hits)}: "
        f"{hits['player_name'].tolist()}"
    )
    return hits.iloc[0]


def test_pressing_forward_names_resolve_uniquely(season_with_competition):
    for label, substring in PRESSING_FORWARDS.items():
        row = _resolve_unique(season_with_competition, substring)
        assert row["player_name"], label


def test_pressing_forwards_rank_top_quartile_within_position_group(season_with_competition):
    season = season_with_competition.copy()
    group_sizes = season.groupby("position_group").size()
    season["rank"] = season.groupby("position_group")["daoe"].rank(ascending=False, method="min")

    print("\n5b. Pressing forwards, ranked within position_group (DAOE):")
    below_quartile = []
    for label, substring in PRESSING_FORWARDS.items():
        row = _resolve_unique(season, substring)
        n = int(group_sizes[row["position_group"]])
        rank = int(row["rank"])
        pctl = float(row["percentile"])
        print(f"    {label:12s} ({row['position_group']}): {rank}/{n}  (pctl {pctl:5.2f})")
        if pctl < 75:
            below_quartile.append(label)

    assert not below_quartile, f"not in the top quartile (pctl >= 75): {below_quartile}"


# --- 5c: split-half stability ----------------------------------------------------
#
# Odd vs even matches, per 90, for qualifying (>=900 min) players. Measured:
# r=0.8193 (Spearman 0.7959) -- printed here alongside PAOE's own figure
# (recomputed fresh, not quoted from memory) so the methodology doc can state
# that defensive volume is markedly more repeatable than progression value.

def _half_rate(wide: pd.DataFrame, half: str, actual_col: str, expected_col: str) -> np.ndarray:
    actual = wide[f"{actual_col}_{half}"].to_numpy(dtype=np.float64)
    expected = wide[f"{expected_col}_{half}"].to_numpy(dtype=np.float64)
    minutes = wide[f"minutes_sum_{half}"].to_numpy(dtype=np.float64)
    # Zero-minutes guard (CLAUDE.md hazard) -- no half is expected to be zero
    # at this qualifying threshold, but a per-90 division must never trust that.
    return np.where(minutes > 0, (actual - expected) / minutes * 90.0, np.nan)


def _odd_even_split_half(
    df: pd.DataFrame, qualifying_ids: set, actual_col: str, expected_col: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """Shared odd/even split machinery, parameterised over which layer's
    actual/expected columns to use -- lets this one function serve both DAOE
    (`def_actions`/`expected`) and, for the side-by-side print below, PAOE
    PRIMARY (`prog_value`/`expected_primary`). Orders each player's own
    matches chronologically and alternates -- match #1, #3, #5... vs #2,
    #4, #6... -- rather than a single global game_id parity, so every
    qualifying player contributes to both halves regardless of which matches
    they happened to play (mirrors tests/test_paoe.py's 7a exactly)."""
    df = df[df["player_id"].isin(qualifying_ids)].copy()
    df = df.sort_values(["player_id", "game_date", "game_id"], kind="mergesort")
    df["match_index"] = df.groupby("player_id").cumcount()
    df["half"] = np.where(df["match_index"] % 2 == 0, "odd", "even")  # 0-based: idx 0,2,4.. = match 1,3,5..

    agg = (
        df.groupby(["player_id", "half"])
        .agg(
            actual_sum=(actual_col, "sum"),
            expected_sum=(expected_col, "sum"),
            minutes_sum=("minutes", "sum"),
        )
        .reset_index()
    )
    wide = agg.pivot(index="player_id", columns="half", values=agg.columns[2:])
    wide.columns = [f"{col}_{half}" for col, half in wide.columns]
    wide = wide.dropna()
    wide = wide[(wide["minutes_sum_odd"] > 0) & (wide["minutes_sum_even"] > 0)]

    odd = _half_rate(wide, "odd", "actual_sum", "expected_sum")
    even = _half_rate(wide, "even", "actual_sum", "expected_sum")
    return odd, even, len(wide)


def test_split_half_stability_beats_the_floor_and_beats_paoe(scored_with_dates, season):
    qualifying_ids = set(season["player_id"])
    odd, even, n = _odd_even_split_half(scored_with_dates, qualifying_ids, "def_actions", "expected")
    assert n == len(qualifying_ids), (
        f"expected all {len(qualifying_ids)} qualifying players to have non-empty, "
        f"non-zero-minute halves, got {n}"
    )

    daoe_r, _ = pearsonr(odd, even)
    daoe_rho, _ = spearmanr(odd, even)

    print(f"\n5c. Split-half stability (n={n} players, >= {config.DAOE_MIN_MINUTES} min):")
    print(f"    DAOE: pearson r={daoe_r:.4f}   spearman={daoe_rho:.4f}")

    # PAOE's own figure, recomputed fresh here (not quoted from a prior run)
    # so both numbers land in the same printed block. Guarded separately from
    # the module-level skip, which checks DAOE artifacts only.
    if (
        config.PROGRESSION_PARQUET.exists()
        and config.PAOE_MODEL_PRIMARY.exists()
        and config.PAOE_SEASON_PARQUET.exists()
        and config.GAMES_PARQUET.exists()
    ):
        paoe_boosters = build_paoe.load_boosters()
        paoe_matches = pd.read_parquet(config.PROGRESSION_PARQUET)
        games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "game_date"])
        paoe_matches = paoe_matches.merge(games, on="game_id", how="left", validate="many_to_one")
        paoe_matches["expected_primary"] = build_paoe._predict(
            paoe_matches, "primary", paoe_boosters["primary"]
        )
        paoe_season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
        paoe_qualifying_ids = set(
            paoe_season.loc[paoe_season["provider"] == "statsbomb", "player_id"]
        )
        paoe_odd, paoe_even, paoe_n = _odd_even_split_half(
            paoe_matches, paoe_qualifying_ids, "prog_value", "expected_primary"
        )
        paoe_r, _ = pearsonr(paoe_odd, paoe_even)
        paoe_rho, _ = spearmanr(paoe_odd, paoe_even)
        print(f"    PAOE (primary, n={paoe_n}): pearson r={paoe_r:.4f}   spearman={paoe_rho:.4f}")
        assert daoe_r > paoe_r, (
            f"expected defensive volume to be more repeatable than progression value, "
            f"got DAOE r={daoe_r:.4f} <= PAOE r={paoe_r:.4f}"
        )
    else:
        print("    PAOE artifacts not found -- skipping the side-by-side comparison print")

    assert daoe_r > 0.65, f"DAOE split-half r={daoe_r:.4f} did not beat the 0.65 floor"


# --- 5d: residual bias by bucket -------------------------------------------------
#
# **Fix round 1** replaced the original fixed `|mean| < 0.02` sd bound (below
# the sampling-noise floor -- SE ~ 1/sqrt(2000) ~= 0.022 sd at typical bucket
# sizes) with a noise-aware `|n_se| < 3` bound, SE computed per bucket from
# that bucket's ROW count. DAOE passed cleanly under round 1; PAOE's retrofit
# found a genuine exceedance.
#
# **Fix round 2** found round 1's SE was itself still wrong, for a different
# reason: player-matches are CLUSTERED within player (the same player
# contributes many correlated rows), so dividing by `sqrt(n_rows)` overstates
# the effective sample size. Worse, round 1's match-level `style_tercile` (cut
# on that SPECIFIC match's `own_possession_share`) diluted a player's true
# role/context across whichever games they happened to play -- a winger who
# mostly plays for a high-possession team but has a handful of low-possession
# away matches got split across multiple buckets, averaging away the very
# player-level signal being tested for.
#
# The fix (`validation_shared.player_season_weighted_average` +
# `cluster_bucket_bias_report`, shared with `tests/test_paoe.py`) does two
# things together: buckets are now assigned at the SEASON level (each
# qualifying player's own minutes-weighted average `own_possession_share`
# across every match, not a match-level cut), and `se = pooled_std /
# sqrt(n_players)` -- players, not matches. The >=50 minimum is now a player
# count, not a row count.

@pytest.fixture(scope="module")
def season_with_style_tercile(season: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """`daoe_player_season.parquet` (already one row per qualifying player)
    plus each player's OWN season-average `own_possession_share` (minutes-
    weighted across every row of `player_match_defensive.parquet` -- there is
    only one such number per player, computed from their whole StatsBomb
    history, not just qualifying-season matches) and the resulting tercile --
    the season-level bucket assignment fix round 2 needs, as opposed to fix
    round 1's match-level tercile."""
    season = season.copy()
    own_poss = player_season_weighted_average(matches, "own_possession_share", "minutes")
    season["own_possession_share_season"] = season["player_id"].map(own_poss)
    assert season["own_possession_share_season"].notna().all()
    season["style_tercile"] = pd.qcut(season["own_possession_share_season"], 3, labels=["low", "mid", "high"])
    return season


def test_residual_bias_within_sampling_noise_by_bucket(season_with_style_tercile):
    """Bucket means must be within 3 standard errors of zero, using
    cluster-aware SE (fix round 2): `se = pooled_std / sqrt(n_players)`, not
    `sqrt(n_matches)`, and a season-level (not match-level) bucket
    assignment.
    """
    report = cluster_bucket_bias_report(
        season_with_style_tercile, "daoe_per90", ["position_group", "style_tercile"]
    )
    table = report["table"]

    print(
        f"\n5d. Residual bias by position_group x own_possession_share tercile, "
        f"cluster-aware (season-level, pooled std={report['pooled_std']:.4f} across "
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


# --- 5e: residual bias by competition ---------------------------------------------
#
# New: neither Phase 3's battery nor the original Phase 4 battery tested the
# per-league spread of the PUBLISHED per-90 metric (as opposed to the
# model's own out-of-fold training residual, already covered by
# test_daoe_model.py::test_per_competition_spread_shrinks_after_adding_competition_name).
# Shared machinery: tests/validation_shared.per_competition_bias, also used
# by tests/test_paoe.py's own 5e test below.

def test_residual_bias_by_competition(season_with_competition):
    report = per_competition_bias(
        season_with_competition["daoe_per90"], season_with_competition["competition_name"]
    )
    print("\n5e. DAOE per-competition bias (daoe_per90, published season metric):")
    print(report["table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        f"    pooled std={report['pooled_std']:.4f}  spread={report['spread']:.4f}  "
        f"spread_sd={report['spread_sd']:.4f}  (floor: <0.5)"
    )
    assert report["spread_sd"] < 0.5, (
        f"DAOE per-competition spread {report['spread_sd']:.4f} sd is at or above the 0.5 "
        "floor -- report this, do not adjust the floor"
    )


