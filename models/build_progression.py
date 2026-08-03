"""Player-match progression aggregates: actual progression and contextual features.

Each row (game_id, player_id) carries the progression value/count the player
produced, plus all the context (zone, score state, team style) that the
expectation model will condition on. This bridges the raw action-level VAEP
scores and the player-match expectations of Phase 3 Task 5.

Usage:
    .venv/bin/python models/build_progression.py
        Full build from data/processed/{action_values,spadl_actions,
        player_match_base,games,team_style}.parquet and
        data/processed/vaep_features/statsbomb.parquet, writing
        data/processed/player_match_progression.parquet.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config
from models import progression

# The 40-column contract: any rebuild must produce exactly these columns in this order.
# This is enforced by a test assertion and shields against silent column-drop hazards
# (e.g., an unobserved zone from a filtered rebuild, a renamed team_style column).
OUTPUT_COLUMNS = [
    "game_id", "player_id", "team_id", "opponent_team_id", "competition_name", "season_name",
    "minutes", "position_group", "primary_position", "is_starter", "is_home",
    "touches", "prog_value", "prog_value_xt", "prog_count", "final_third_count", "box_entry_count",
    "zone_00", "zone_01", "zone_02", "zone_03", "zone_04", "zone_05",
    "zone_06", "zone_07", "zone_08", "zone_09", "zone_10", "zone_11",
    "state_leading", "state_level", "state_trailing",
    "own_possession_share", "own_field_tilt", "own_ppda", "own_block_height",
    "opp_possession_share", "opp_field_tilt", "opp_ppda", "opp_block_height",
]


def zone_index(actions: pd.DataFrame) -> pd.Series:
    """Zone id in [0, 11] for each action's start location.

    `np.clip` on the band index is what keeps an action exactly on the goal line
    or far touchline inside the grid rather than creating a 13th zone.
    """
    band_x = np.clip(
        (actions["start_x"] / progression.FIELD_LENGTH * config.ZONE_X_BANDS).astype(int),
        0, config.ZONE_X_BANDS - 1,
    )
    lane_y = np.clip(
        (actions["start_y"] / progression.FIELD_WIDTH * config.ZONE_Y_LANES).astype(int),
        0, config.ZONE_Y_LANES - 1,
    )
    return band_x * config.ZONE_Y_LANES + lane_y


def build_player_match_progression() -> pd.DataFrame:
    """Build player-match progression table from action values and team style.

    Returns:
        DataFrame with one row per player-match, including progression metrics
        and contextual features. Columns guaranteed to be OUTPUT_COLUMNS in order.
    """
    print("Loading action values and SPADL coordinates...")
    start_time = time.time()

    # Step 1: Load action_values (StatsBomb only) joined to SPADL coordinates
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["game_id", "action_id", "player_id", "type_name", "result_name", "vaep_value", "xt_value"],
        filters=[("provider", "==", "statsbomb")],
    )

    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "start_y", "end_x", "end_y"],
        filters=[("provider", "==", "statsbomb")],
    )

    actions = actions.merge(spadl, on=["game_id", "action_id"], validate="one_to_one")

    print(f"  {len(actions):,} actions loaded in {time.time() - start_time:.1f}s")

    # Step 2: Compute per-action metrics
    print("Computing per-action progression metrics...")
    start_time = time.time()

    actions["is_prog"] = progression.is_progressive(actions)
    actions["prog_value"] = progression.progression_value(actions)

    # For xT, mask first then fillna(0.0)
    actions["prog_value_xt"] = progression.progression_value(actions, value_column="xt_value")
    actions["prog_value_xt"] = actions["prog_value_xt"].fillna(0.0)

    actions["final_third"] = progression.reaches_final_third(actions)
    actions["box_entry"] = progression.enters_penalty_area(actions)
    actions["zone"] = zone_index(actions)

    print(f"  Done in {time.time() - start_time:.1f}s")

    # Step 3: Aggregate by (game_id, player_id)
    print("Aggregating by player-match...")
    start_time = time.time()

    agg_dict = {
        "type_name": "count",  # touches
        "prog_value": "sum",
        "prog_value_xt": "sum",
        "is_prog": "sum",  # prog_count
        "final_third": "sum",
        "box_entry": "sum",
    }

    prog_agg = actions.groupby(["game_id", "player_id"], as_index=False).agg(agg_dict)
    prog_agg.rename(columns={"type_name": "touches", "is_prog": "prog_count", "final_third": "final_third_count", "box_entry": "box_entry_count"}, inplace=True)

    # Zone shares: make dense to ensure all 12 zones appear, even if unobserved in data
    zone_counts = actions.groupby(["game_id", "player_id", "zone"], as_index=False).size()
    zone_pivot = zone_counts.pivot_table(index=["game_id", "player_id"], columns="zone", values="size", fill_value=0)

    # Reindex to ensure all zones are present regardless of what was observed
    zone_pivot = zone_pivot.reindex(
        columns=range(config.ZONE_X_BANDS * config.ZONE_Y_LANES), fill_value=0.0
    )

    # Normalize to shares for active players
    zone_shares = zone_pivot.div(zone_pivot.sum(axis=1), axis=0).fillna(0.0)
    zone_shares.columns = [f"zone_{i:02d}" for i in zone_shares.columns]
    zone_shares = zone_shares.reset_index()

    prog_agg = prog_agg.merge(zone_shares, on=["game_id", "player_id"], how="left")

    # Step 4: Score-state shares from VAEP features
    print("Loading score state from VAEP features...")
    vaep_features = pd.read_parquet(
        config.VAEP_FEATURES_DIR / "statsbomb.parquet",
        columns=["game_id", "action_id", "player_id", "goalscore_diff"],
    )

    actions_with_state = actions[["game_id", "action_id", "player_id"]].merge(
        vaep_features, on=["game_id", "action_id", "player_id"], validate="one_to_one"
    )

    # Create state labels
    actions_with_state["state"] = np.select(
        [actions_with_state["goalscore_diff"] < 0, actions_with_state["goalscore_diff"] == 0],
        ["trailing", "level"],
        "leading"
    )

    # Aggregate state shares
    state_counts = actions_with_state.groupby(["game_id", "player_id", "state"]).size().reset_index(name="count")
    state_pivot = state_counts.pivot_table(index=["game_id", "player_id"], columns="state", values="count", fill_value=0)
    state_shares = state_pivot.div(state_pivot.sum(axis=1), axis=0).fillna(0.0)
    state_shares = state_shares.reset_index()

    # Ensure all state columns exist
    for state_col in ["leading", "level", "trailing"]:
        if state_col not in state_shares.columns:
            state_shares[f"state_{state_col}"] = 0.0
        else:
            state_shares.rename(columns={state_col: f"state_{state_col}"}, inplace=True)

    prog_agg = prog_agg.merge(state_shares[["game_id", "player_id", "state_leading", "state_level", "state_trailing"]],
                               on=["game_id", "player_id"], how="left")

    print(f"  Done in {time.time() - start_time:.1f}s")

    # Step 5: Left-join onto player_match_base, filling with 0.0
    print("Joining with player_match_base and team_style...")
    start_time = time.time()

    player_base = pd.read_parquet(config.PLAYER_BASE_PARQUET)
    result = player_base.merge(prog_agg, on=["game_id", "player_id"], how="left")

    # Fill missing counts/values with 0, zones/states with 0
    for col in ["touches", "prog_value", "prog_value_xt", "prog_count", "final_third_count", "box_entry_count"]:
        result[col] = result[col].fillna(0.0)

    # M5: Cast count columns to int after filling
    for col in ["touches", "prog_count", "final_third_count", "box_entry_count"]:
        result[col] = result[col].astype(int)

    zone_columns = [c for c in result.columns if c.startswith("zone_")]
    for col in zone_columns:
        result[col] = result[col].fillna(0.0)

    for col in ["state_leading", "state_level", "state_trailing"]:
        result[col] = result[col].fillna(0.0)

    # Step 6: Derive opponent_team_id and is_home from games
    print("  Deriving opponent_team_id and is_home...")
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "home_team_id", "away_team_id"])

    result = result.merge(games, on="game_id", how="left")
    result["opponent_team_id"] = result.apply(
        lambda row: row["away_team_id"] if row["team_id"] == row["home_team_id"] else row["home_team_id"],
        axis=1
    )
    result["is_home"] = result["team_id"] == result["home_team_id"]
    result.drop(columns=["home_team_id", "away_team_id"], inplace=True)

    # Step 7: Join team_style twice (own and opponent)
    print("  Joining team_style...")
    team_style = pd.read_parquet(config.TEAM_STYLE_PARQUET)

    # Own team style
    own_style = team_style[["game_id", "team_id", "possession_share", "field_tilt", "ppda", "block_height"]].copy()
    own_style.rename(columns={
        "possession_share": "own_possession_share",
        "field_tilt": "own_field_tilt",
        "ppda": "own_ppda",
        "block_height": "own_block_height"
    }, inplace=True)

    result = result.merge(own_style, on=["game_id", "team_id"], how="left")

    # Opponent team style - join where opponent_team_id matches the opponent's team_id
    opp_style = team_style[["game_id", "team_id", "possession_share", "field_tilt", "ppda", "block_height"]].copy()
    opp_style.rename(columns={
        "team_id": "opponent_team_id",
        "possession_share": "opp_possession_share",
        "field_tilt": "opp_field_tilt",
        "ppda": "opp_ppda",
        "block_height": "opp_block_height"
    }, inplace=True)

    result = result.merge(
        opp_style,
        on=["game_id", "opponent_team_id"],
        how="left"
    )

    print(f"  Done in {time.time() - start_time:.1f}s")

    # Step 8: Assertions and column contract enforcement
    print("Verifying integrity...")
    assert len(result) == len(player_base), f"Row count mismatch: {len(result)} vs {len(player_base)}"
    assert not result.duplicated(["game_id", "player_id"]).any(), "Found duplicate (game_id, player_id)"

    # I1: Hard assertion on column contract — a missing column would silently break Task 5
    # Ensure we have exactly the specified columns by checking and enforcing
    missing_cols = set(OUTPUT_COLUMNS) - set(result.columns)
    assert not missing_cols, f"Missing columns from OUTPUT_COLUMNS contract: {missing_cols}"

    # Reorder columns to match the contract exactly (drops any extra columns like player_name, team_name)
    result = result[OUTPUT_COLUMNS]

    print(f"Built {len(result):,} player-match rows")
    print(f"  {(result['touches'] == 0).sum():,} with zero actions")

    return result


if __name__ == "__main__":
    print(f"Building player_match_progression...")
    df = build_player_match_progression()

    print(f"Writing to {config.PROGRESSION_PARQUET}...")
    df.to_parquet(config.PROGRESSION_PARQUET, index=False)
    print("Done.")
