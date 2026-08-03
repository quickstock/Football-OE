"""Player-season PAOE: the published metric.

Scores every StatsBomb player-match with both trained models (PRIMARY, the
headline; OPPORTUNITY, the secondary per-touch efficiency view -- see
``train_paoe.py``'s module docstring for why the pairing exists and why
OPPORTUNITY must never replace PRIMARY). Also builds Wyscout player-match
progression from scratch (it doesn't exist yet -- only StatsBomb's does, from
``build_progression.py``) and scores it with CROSS_ERA, the one model both
providers can share, so Task 7's cross-era comparison has both eras on one
scale.

Aggregates to player-season with ``oe_core.season_over_expected``, bootstraps
a fixed-seed 90% CI for the primary metric only (``oe_core.bootstrap_ci``),
and ranks players within role group with ``oe_core.position_group_percentiles``.

**Qualification filter.** ``config.PAOE_MIN_MINUTES`` (900) is applied here,
not left to downstream consumers: a season PAOE built from three cameo
appearances is noise, and CLAUDE.md's own hazard notes flag 900 minutes as
"the qualification threshold for stability reporting" already used to build
the cross-era name-matching pool in Task 5 (1,388 StatsBomb / 1,663 Wyscout
players). The written parquet contains exactly these two qualifying
populations, one row each, no more.

**Position/role instability.** Roughly half of StatsBomb's 2,513 players
carry more than one ``position_group`` across their matches (substitutes
appearing in different slots, genuinely versatile players). The season
grain needs exactly one label per player, so it takes the group with the
most total minutes, not the modal match count -- a player's 10 starts at CM
should outweigh 2 late-substitute cameos at W.

**Wyscout's ``position_group`` deliberately equals its ``role_code``.**
Wyscout's role vocabulary ({GK,DF,MD,FW}) shares no strings with StatsBomb's
``position_group`` ({CB,CF,CM,FB,GK,W}) except GK. Writing it into a column
literally named ``position_group`` -- rather than only ``coarse_role`` --
means ``build_design_matrix(wyscout_frame, "primary")`` hits the exact
genuine-vocabulary-mismatch path ``train_paoe.py`` guards (I1, 2026-07-30
review) against real data, not a synthetic frame: DF/MD/FW rows are outside
PRIMARY's position_group vocabulary and raise `ValueError` immediately, before
the design matrix ever reaches ``primary_position`` (which Wyscout doesn't
have at all -- it never gets the chance to raise a less meaningful KeyError
instead, because ``position_group`` is listed first in `PRIMARY_FEATURES` and
is scored column-by-column in that order).

Usage:
    .venv/bin/python models/build_paoe.py 2>&1 | tee logs/build_paoe.log
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import oe_core, progression, train_paoe  # noqa: E402

TARGET = train_paoe.TARGET_COLUMN  # "prog_value"

# Fixed bootstrap seed -- Task 6 brief: "1,000 player-match resamples per
# player, fixed seed." One constant, reused for every player, not derived
# per-player (that would not be "a fixed seed", it would be a fixed *scheme*).
BOOTSTRAP_SEED = 42

WYSCOUT_PROGRESSION_COLUMNS: list[str] = [
    # competition_name/season_name are carried through because they are part of
    # the season grain (SEASON_KEYS), not because any feature uses them.
    "game_id", "player_id", "competition_name", "season_name",
    "team_id", "opponent_team_id",
    "player_name", "player_name_full",
    "minutes", "position_group", "coarse_role", "is_starter", "is_home",
    "touches", "prog_value", "prog_count",
    "state_leading", "state_level", "state_trailing",
    "own_possession_share", "own_field_tilt", "own_ppda", "own_block_height",
    "opp_possession_share", "opp_field_tilt", "opp_ppda", "opp_block_height",
]

SEASON_OUTPUT_COLUMNS: list[str] = [
    # competition_name/season_name are part of the KEY, not decoration: a row is
    # one player in one competition-season (see SEASON_KEYS).
    "provider", "player_id", "competition_name", "season_name",
    "player_name", "player_name_full",
    "position_group", "coarse_role", "matches", "minutes", "touches",
    "prog_value_sum",
    # primary (headline)
    "expected_primary_sum", "paoe", "paoe_per90", "ci_lower", "ci_upper", "percentile",
    # opportunity (secondary, per-touch efficiency view -- StatsBomb only)
    "expected_opportunity_sum", "paoe_opportunity", "paoe_opportunity_per90", "percentile_opportunity",
    # cross-era (both providers, one scale)
    "expected_cross_era_sum", "paoe_cross_era", "paoe_cross_era_per90", "percentile_cross_era",
]


# --- scoring ------------------------------------------------------------------

def load_boosters() -> dict[str, lgb.Booster]:
    """The three trained PAOE boosters, keyed the same way as `train_paoe.MODEL_PATHS`."""
    return {name: lgb.Booster(model_file=str(path)) for name, path in train_paoe.MODEL_PATHS.items()}


def _predict(rows: pd.DataFrame, feature_set: str, booster: lgb.Booster) -> np.ndarray:
    """Design-matrix + predict, mirroring `score_actions.py`'s to_numpy(float32) pattern."""
    design = train_paoe.build_design_matrix(rows, feature_set)
    return booster.predict(design.to_numpy(dtype=np.float32))


def add_statsbomb_scores(rows: pd.DataFrame, boosters: dict[str, lgb.Booster]) -> pd.DataFrame:
    """Score every StatsBomb player-match with all three models.

    `expected`/`paoe` (PRIMARY, headline), `expected_opportunity`/`paoe_opportunity`
    (OPPORTUNITY, secondary -- reported alongside PRIMARY, never instead),
    `expected_cross_era`/`paoe_cross_era` (CROSS_ERA, so StatsBomb sits on the
    same scale as the Wyscout scoring below).
    """
    rows = rows.copy()
    rows["coarse_role"] = rows["position_group"].map(train_paoe.COARSE_ROLE_MAP)

    rows["expected"] = _predict(rows, "primary", boosters["primary"])
    rows["paoe"] = rows[TARGET] - rows["expected"]

    rows["expected_opportunity"] = _predict(rows, "opportunity", boosters["opportunity"])
    rows["paoe_opportunity"] = rows[TARGET] - rows["expected_opportunity"]

    rows["expected_cross_era"] = _predict(rows, "cross_era", boosters["cross_era"])
    rows["paoe_cross_era"] = rows[TARGET] - rows["expected_cross_era"]
    return rows


def add_wyscout_scores(rows: pd.DataFrame, boosters: dict[str, lgb.Booster]) -> pd.DataFrame:
    """Score every Wyscout player-match with CROSS_ERA only. PRIMARY/OPPORTUNITY
    are never applied here -- see `assert_wyscout_primary_scoring_raises` below,
    which proves that would raise rather than silently mis-score."""
    rows = rows.copy()
    rows["expected_cross_era"] = _predict(rows, "cross_era", boosters["cross_era"])
    rows["paoe_cross_era"] = rows[TARGET] - rows["expected_cross_era"]
    return rows


def assert_wyscout_primary_scoring_raises(wyscout_rows: pd.DataFrame) -> str:
    """Confirms, on the real Wyscout frame (not a synthetic test fixture), that
    scoring with PRIMARY raises -- and that it raises for the guarded reason
    (a position_group value outside PRIMARY's StatsBomb-only vocabulary), not
    some other failure. Returns the exception message for logging."""
    try:
        train_paoe.build_design_matrix(wyscout_rows, "primary")
    except ValueError as exc:
        message = str(exc)
        if "position_group" not in message:
            raise AssertionError(
                f"Wyscout+PRIMARY raised, but not for the expected reason: {message}"
            ) from exc
        return message
    raise AssertionError("expected build_design_matrix(wyscout_rows, 'primary') to raise ValueError")


# --- Wyscout progression (does not exist yet; built here from action_values) --

def verify_penalty_exclusion_is_noop(actions: pd.DataFrame) -> dict:
    """Phase 2 finding: `vaep.formula` applies a fixed 0.792453 prior to
    `shot_penalty`, and Wyscout's wide penalty-taker coordinate spread debits
    roughly half a goal per penalty. `progression.PROGRESSIVE_TYPES =
    ("pass", "cross", "dribble")` never includes `shot_penalty`, so excluding
    it from the progression aggregate should already be a no-op -- verified
    here empirically (both prog_value and prog_count summed with and without
    shot_penalty rows present) rather than assumed from reading the type list.
    """
    penalty_mask = actions["type_name"] == "shot_penalty"
    with_penalties_value = float(progression.progression_value(actions).sum())
    without_penalties_value = float(progression.progression_value(actions[~penalty_mask]).sum())
    with_penalties_count = int(progression.is_progressive(actions).sum())
    without_penalties_count = int(progression.is_progressive(actions[~penalty_mask]).sum())
    # float32 pairwise summation is not invariant to removing exactly-zero terms
    # from arbitrary array positions (removing elements shifts the recursive
    # summation tree's split points, changing rounding-error accumulation for
    # the OTHER terms even though the removed terms contribute literally 0.0
    # each) -- so this compares with a tolerance, not exact equality. A
    # genuine semantic effect (penalties actually contributing to prog_value)
    # would move the sum by orders of magnitude more than float32 noise at
    # this scale (~6,600 summed over 2.4M rows).
    value_is_noop = np.isclose(with_penalties_value, without_penalties_value, rtol=1e-5, atol=1e-2)
    return {
        "n_penalty_actions": int(penalty_mask.sum()),
        "prog_value_sum_with_penalties": with_penalties_value,
        "prog_value_sum_without_penalties": without_penalties_value,
        "prog_count_with_penalties": with_penalties_count,
        "prog_count_without_penalties": without_penalties_count,
        "is_noop": bool(value_is_noop) and with_penalties_count == without_penalties_count,
    }


def build_wyscout_progression() -> pd.DataFrame:
    """Wyscout player-match progression aggregates, built from
    `action_values.parquet` (provider="wyscout") + `spadl_actions.parquet`
    coordinates, joined onto `wyscout_player_match_base.parquet` -- the same
    definitions `build_progression.py` applied to StatsBomb, reduced to just
    what `CROSS_ERA_FEATURES` needs (no zones/touches conditioning; CROSS_ERA
    doesn't use them, unlike OPPORTUNITY).
    """
    print("  loading Wyscout action_values + spadl coordinates...", flush=True)
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["game_id", "action_id", "player_id", "type_name", "result_name", "vaep_value"],
        filters=[("provider", "==", "wyscout")],
    )
    before = len(actions)
    # Wyscout's player_id==0 sentinel (CLAUDE.md hazard) -- filter before any
    # aggregation by player_id, or it manufactures a phantom "player 0" bucket.
    actions = actions[actions["player_id"] != 0].copy()
    actions["player_id"] = actions["player_id"].astype("int64")
    print(f"    {len(actions):,} actions ({before - len(actions):,} sentinel player_id==0 rows dropped)")

    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "start_y", "end_x", "end_y"],
        filters=[("provider", "==", "wyscout")],
    )
    actions = actions.merge(spadl, on=["game_id", "action_id"], validate="one_to_one")

    penalty_check = verify_penalty_exclusion_is_noop(actions)
    print(f"    penalty exclusion no-op check: {penalty_check}")
    assert penalty_check["is_noop"], (
        "shot_penalty rows changed prog_value/prog_count when excluded -- the "
        "Phase 2 exclusion is NOT a no-op here; stop and investigate rather "
        "than silently filtering"
    )

    actions["prog_value"] = progression.progression_value(actions)
    actions["is_prog"] = progression.is_progressive(actions)

    print("  aggregating by player-match...", flush=True)
    agg = actions.groupby(["game_id", "player_id"], as_index=False).agg(
        touches=("type_name", "count"),
        prog_value=("prog_value", "sum"),
        prog_count=("is_prog", "sum"),
    )

    print("  computing game-state shares...", flush=True)
    vaep_features = pd.read_parquet(
        config.VAEP_FEATURES_DIR / "wyscout.parquet",
        columns=["game_id", "action_id", "player_id", "goalscore_diff"],
    )
    state_src = actions[["game_id", "action_id", "player_id"]].merge(
        vaep_features, on=["game_id", "action_id", "player_id"], validate="one_to_one"
    )
    state_src["state"] = np.select(
        [state_src["goalscore_diff"] < 0, state_src["goalscore_diff"] == 0],
        ["trailing", "level"], "leading",
    )
    state_counts = state_src.groupby(["game_id", "player_id", "state"]).size().reset_index(name="count")
    state_pivot = state_counts.pivot_table(
        index=["game_id", "player_id"], columns="state", values="count", fill_value=0
    )
    state_shares = state_pivot.div(state_pivot.sum(axis=1), axis=0).fillna(0.0)
    for col in ("leading", "level", "trailing"):
        if col not in state_shares.columns:
            state_shares[col] = 0.0
    state_shares = state_shares.rename(
        columns={"leading": "state_leading", "level": "state_level", "trailing": "state_trailing"}
    ).reset_index()
    agg = agg.merge(
        state_shares[["game_id", "player_id", "state_leading", "state_level", "state_trailing"]],
        on=["game_id", "player_id"], how="left",
    )

    print("  joining wyscout_player_match_base...", flush=True)
    base = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    result = base.merge(agg, on=["game_id", "player_id"], how="left")
    for col in ("touches", "prog_value", "prog_count"):
        result[col] = result[col].fillna(0.0)
    result["touches"] = result["touches"].astype(int)
    result["prog_count"] = result["prog_count"].astype(int)
    for col in ("state_leading", "state_level", "state_trailing"):
        result[col] = result[col].fillna(0.0)

    print("  deriving opponent_team_id, is_home...", flush=True)
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "home_team_id", "away_team_id"])
    result = result.merge(games, on="game_id", how="left")
    result["opponent_team_id"] = np.where(
        result["team_id"] == result["home_team_id"], result["away_team_id"], result["home_team_id"]
    )
    result["is_home"] = result["team_id"] == result["home_team_id"]
    result = result.drop(columns=["home_team_id", "away_team_id"])

    print("  joining team_style (own + opponent)...", flush=True)
    team_style = pd.read_parquet(config.TEAM_STYLE_PARQUET)
    own = team_style[["game_id", "team_id", "possession_share", "field_tilt", "ppda", "block_height"]].rename(
        columns={
            "possession_share": "own_possession_share", "field_tilt": "own_field_tilt",
            "ppda": "own_ppda", "block_height": "own_block_height",
        }
    )
    result = result.merge(own, on=["game_id", "team_id"], how="left")
    opp = team_style[["game_id", "team_id", "possession_share", "field_tilt", "ppda", "block_height"]].rename(
        columns={
            "team_id": "opponent_team_id", "possession_share": "opp_possession_share",
            "field_tilt": "opp_field_tilt", "ppda": "opp_ppda", "block_height": "opp_block_height",
        }
    )
    result = result.merge(opp, on=["game_id", "opponent_team_id"], how="left")

    # Deliberately named position_group, equal to role_code -- see module
    # docstring: this is what makes the PRIMARY-raises guard fire on the real
    # data via the real vocabulary check, not a missing-column KeyError.
    result["position_group"] = result["role_code"]
    result["coarse_role"] = result["role_code"]

    style_cols = [
        "own_possession_share", "own_field_tilt", "own_ppda", "own_block_height",
        "opp_possession_share", "opp_field_tilt", "opp_ppda", "opp_block_height",
    ]
    missing_style = int(result[style_cols].isna().any(axis=1).sum())
    assert missing_style == 0, f"{missing_style} Wyscout player-matches missing team_style"

    assert len(result) == len(base), f"row count mismatch: {len(result)} vs {len(base)}"
    assert not result.duplicated(["game_id", "player_id"]).any(), "duplicate (game_id, player_id)"

    return result[WYSCOUT_PROGRESSION_COLUMNS]


# --- season aggregation --------------------------------------------------------

# The grain of a player-season.
#
# `player_id` ALONE was correct only while every StatsBomb match in the corpus
# belonged to one competition-season. The men's pool broke that: pooled by
# player, Marcus Rashford's "Premier League" row would sum 884 PL minutes from
# 2015/16 with 453 World Cup and 114 Euro minutes from 2018-2021 into a single
# figure, then attribute the whole thing to the Premier League because that is
# where most of it came from.
#
# It was in fact already wrong for mid-season transfers between Big-5 leagues:
# Mauro Zarate was published as a Premier League player on 833 PL + 766 Serie A
# minutes. Keying on the competition-season fixes both.
SEASON_KEYS = ("player_id", "competition_name", "season_name")


def _dominant_by_minutes(rows: pd.DataFrame, group_col: str) -> pd.Series:
    """Per player-season, the group_col value with the most total minutes.

    ~half of StatsBomb's players carry more than one position_group across
    their matches, so a season label needs a tie-breaking rule; minutes-
    weighted dominance outweighs a modal match count that could be driven by
    several short substitute cameos in an unusual slot.
    """
    totals = rows.groupby([*SEASON_KEYS, group_col])["minutes"].sum().reset_index()
    totals = totals.sort_values("minutes", ascending=False)
    return totals.drop_duplicates(list(SEASON_KEYS)).set_index(list(SEASON_KEYS))[group_col]


def _mode_by_player(rows: pd.DataFrame, col: str) -> pd.Series:
    return rows.groupby(list(SEASON_KEYS))[col].agg(lambda s: s.mode().iloc[0])


def _season_metric(rows: pd.DataFrame, expected_col: str) -> pd.DataFrame:
    return oe_core.season_over_expected(rows, TARGET, expected_col, group_cols=SEASON_KEYS)


def aggregate_statsbomb_season(scored: pd.DataFrame) -> pd.DataFrame:
    """Player-season for StatsBomb: PRIMARY (headline), OPPORTUNITY (secondary),
    and CROSS_ERA (comparison scale), all aggregated from the same match rows."""
    primary = _season_metric(scored, "expected").rename(columns={
        "actual_sum": "prog_value_sum", "expected_sum": "expected_primary_sum",
        "over_expected": "paoe", "match_count": "matches", "minutes_sum": "minutes",
    })
    opportunity = _season_metric(scored, "expected_opportunity")[
        [*SEASON_KEYS, "expected_sum", "over_expected"]
    ].rename(columns={"expected_sum": "expected_opportunity_sum", "over_expected": "paoe_opportunity"})
    cross_era = _season_metric(scored, "expected_cross_era")[
        [*SEASON_KEYS, "expected_sum", "over_expected"]
    ].rename(columns={"expected_sum": "expected_cross_era_sum", "over_expected": "paoe_cross_era"})

    season = primary.merge(opportunity, on=list(SEASON_KEYS), validate="one_to_one")
    season = season.merge(cross_era, on=list(SEASON_KEYS), validate="one_to_one")

    touches = scored.groupby(list(SEASON_KEYS), as_index=False)["touches"].sum()
    season = season.merge(touches, on=list(SEASON_KEYS), validate="one_to_one")

    keyed = season.set_index(list(SEASON_KEYS)).index
    season["position_group"] = _dominant_by_minutes(scored, "position_group").reindex(keyed).to_numpy()
    season["coarse_role"] = season["position_group"].map(train_paoe.COARSE_ROLE_MAP)
    season["player_name"] = _mode_by_player(scored, "player_name").reindex(keyed).to_numpy()
    season["player_name_full"] = season["player_name"]  # StatsBomb names are already full legal names
    season["provider"] = "statsbomb"
    return season


def aggregate_wyscout_season(scored: pd.DataFrame) -> pd.DataFrame:
    """Player-season for Wyscout: CROSS_ERA only (the one model that applies)."""
    season = _season_metric(scored, "expected_cross_era").rename(columns={
        "actual_sum": "prog_value_sum", "expected_sum": "expected_cross_era_sum",
        "over_expected": "paoe_cross_era", "match_count": "matches", "minutes_sum": "minutes",
    })

    touches = scored.groupby(list(SEASON_KEYS), as_index=False)["touches"].sum()
    season = season.merge(touches, on=list(SEASON_KEYS), validate="one_to_one")

    keyed = season.set_index(list(SEASON_KEYS)).index
    season["position_group"] = _dominant_by_minutes(scored, "position_group").reindex(keyed).to_numpy()
    season["coarse_role"] = season["position_group"]  # already the shared 4-value vocabulary
    season["player_name"] = _mode_by_player(scored, "player_name").reindex(keyed).to_numpy()
    season["player_name_full"] = _mode_by_player(scored, "player_name_full").reindex(keyed).to_numpy()
    season["provider"] = "wyscout"
    return season


def add_bootstrap_ci(season: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """90% CI on the primary metric (`paoe`) only, per Task 6's scope --
    1,000 resamples, one fixed seed reused for every player."""
    wanted = set(map(tuple, season[list(SEASON_KEYS)].to_numpy()))
    subset = matches[[k in wanted for k in map(tuple, matches[list(SEASON_KEYS)].to_numpy())]]
    records = []
    for keys, group in subset.groupby(list(SEASON_KEYS)):
        lower, upper = oe_core.bootstrap_ci(
            group, TARGET, "expected",
            n_resamples=config.PAOE_BOOTSTRAP_RESAMPLES,
            ci_level=config.PAOE_CI_LEVEL,
            seed=BOOTSTRAP_SEED,
        )
        records.append(dict(zip(SEASON_KEYS, keys), ci_lower=lower, ci_upper=upper))
    ci = pd.DataFrame.from_records(records)
    return season.merge(ci, on=list(SEASON_KEYS), how="left", validate="one_to_one")


def _per90(value: pd.Series, minutes: pd.Series) -> np.ndarray:
    """Per-90 rate, guarded against the zero-minutes hazard (CLAUDE.md: 4
    StatsBomb / 29 Wyscout player-match rows legitimately have minutes==0;
    at season grain a qualifying player's minutes_sum is always >= 900, but
    the guard costs nothing and this function has no way to know that from
    its own signature)."""
    return np.where(minutes > 0, value / minutes * 90.0, np.nan)


def qualifying(season: pd.DataFrame) -> pd.DataFrame:
    return season[season["minutes"] >= config.PAOE_MIN_MINUTES].copy()


def combine_and_finalize(sb_season: pd.DataFrame, wy_season: pd.DataFrame) -> pd.DataFrame:
    """Per-90 columns, then percentiles computed on the concatenated frame.

    Percentiles are safe to compute on the combined frame directly:
    `position_group_percentiles`'s `rank(pct=True)` treats NaN as NaN and
    excludes it from both the rank and the group denominator (verified: a
    4-row group with 2 NaNs ranks the 2 real values as 50/100, not out of 4).
    So `percentile`/`percentile_opportunity` (grouped by `position_group`,
    StatsBomb-only columns) never mix in Wyscout rows, whose values are NaN
    there -- while `percentile_cross_era` (grouped by the shared 4-value
    `coarse_role`) genuinely pools both providers, which is the "one scale"
    Task 7 needs.
    """
    sb_season = sb_season.copy()
    wy_season = wy_season.copy()

    sb_season["paoe_per90"] = _per90(sb_season["paoe"], sb_season["minutes"])
    sb_season["paoe_opportunity_per90"] = _per90(sb_season["paoe_opportunity"], sb_season["minutes"])
    sb_season["paoe_cross_era_per90"] = _per90(sb_season["paoe_cross_era"], sb_season["minutes"])
    wy_season["paoe_cross_era_per90"] = _per90(wy_season["paoe_cross_era"], wy_season["minutes"])

    combined = pd.concat([sb_season, wy_season], ignore_index=True, sort=False)

    combined["percentile"] = oe_core.position_group_percentiles(combined, "paoe", "position_group")
    combined["percentile_opportunity"] = oe_core.position_group_percentiles(
        combined, "paoe_opportunity", "position_group"
    )
    combined["percentile_cross_era"] = oe_core.position_group_percentiles(
        combined, "paoe_cross_era", "coarse_role"
    )

    for column in SEASON_OUTPUT_COLUMNS:
        assert column in combined.columns, f"missing output column {column!r}"
    return combined[SEASON_OUTPUT_COLUMNS]


def main() -> None:
    started = time.perf_counter()

    print("Loading player_match_progression.parquet (StatsBomb)...", flush=True)
    sb_matches = pd.read_parquet(config.PROGRESSION_PARQUET)
    player_names = pd.read_parquet(
        config.PLAYER_BASE_PARQUET, columns=["game_id", "player_id", "player_name"]
    )
    sb_matches = sb_matches.merge(
        player_names, on=["game_id", "player_id"], how="left", validate="one_to_one"
    )
    print(f"  {len(sb_matches):,} rows, {sb_matches['player_id'].nunique():,} players")

    boosters = load_boosters()

    print("Scoring StatsBomb with PRIMARY, OPPORTUNITY, CROSS_ERA...", flush=True)
    sb_scored = add_statsbomb_scores(sb_matches, boosters)

    print("Building Wyscout progression aggregates (do not exist yet)...", flush=True)
    wy_matches = build_wyscout_progression()
    print(f"  {len(wy_matches):,} rows, {wy_matches['player_id'].nunique():,} players")

    print("Scoring Wyscout with CROSS_ERA...", flush=True)
    wy_scored = add_wyscout_scores(wy_matches, boosters)

    print("Confirming PRIMARY raises scoring Wyscout (the vocabulary guard, live)...", flush=True)
    guard_message = assert_wyscout_primary_scoring_raises(wy_scored)
    print(f"  confirmed: {guard_message}")

    print("Aggregating to player-season...", flush=True)
    sb_season_full = aggregate_statsbomb_season(sb_scored)
    wy_season_full = aggregate_wyscout_season(wy_scored)
    print(f"  statsbomb: {len(sb_season_full):,} players total, "
          f"{(sb_season_full['minutes'] >= config.PAOE_MIN_MINUTES).sum():,} qualifying (>= "
          f"{config.PAOE_MIN_MINUTES} min)")
    print(f"  wyscout:   {len(wy_season_full):,} players total, "
          f"{(wy_season_full['minutes'] >= config.PAOE_MIN_MINUTES).sum():,} qualifying (>= "
          f"{config.PAOE_MIN_MINUTES} min)")

    sb_qualifying = qualifying(sb_season_full)
    wy_qualifying = qualifying(wy_season_full)

    print(f"Bootstrapping {config.PAOE_BOOTSTRAP_RESAMPLES}-resample "
          f"{config.PAOE_CI_LEVEL:.0%} CIs for the primary metric "
          f"(seed={BOOTSTRAP_SEED}, {len(sb_qualifying):,} players)...", flush=True)
    bootstrap_started = time.perf_counter()
    sb_qualifying = add_bootstrap_ci(sb_qualifying, sb_scored)
    print(f"  done in {time.perf_counter() - bootstrap_started:.1f}s")

    print("Computing per-90 rates and position-group percentiles...", flush=True)
    season = combine_and_finalize(sb_qualifying, wy_qualifying)

    print("Verifying no inf/NaN leaked into required columns...", flush=True)
    always_finite = ["matches", "minutes", "touches", "prog_value_sum"]
    assert np.isfinite(season[always_finite].to_numpy(dtype=np.float64)).all()
    sb_rows = season["provider"] == "statsbomb"
    sb_required = [
        "expected_primary_sum", "paoe", "paoe_per90", "ci_lower", "ci_upper", "percentile",
        "expected_opportunity_sum", "paoe_opportunity", "paoe_opportunity_per90", "percentile_opportunity",
    ]
    assert np.isfinite(season.loc[sb_rows, sb_required].to_numpy(dtype=np.float64)).all()
    cross_era_required = ["expected_cross_era_sum", "paoe_cross_era", "paoe_cross_era_per90"]
    assert np.isfinite(season[cross_era_required].to_numpy(dtype=np.float64)).all()
    assert (season["percentile_cross_era"].between(0, 100)).all()
    assert not season.duplicated(["provider", *SEASON_KEYS]).any()

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    season.to_parquet(config.PAOE_SEASON_PARQUET, index=False)

    print(f"\nwrote {len(season):,} rows to {config.PAOE_SEASON_PARQUET}")
    for provider, group in season.groupby("provider"):
        print(f"  {provider}: {len(group):,} players")
    print(f"done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
