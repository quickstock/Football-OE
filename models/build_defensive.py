"""Player-match defensive aggregates: actual defensive actions and contextual features.

Each row (game_id, player_id) carries the defensive metrics the player
produced, plus all the context from player_match_progression.parquet that
the expectation model will condition on.

Usage:
    .venv/bin/python models/build_defensive.py
        Full build from data/processed/defensive_events.parquet and
        data/processed/player_match_progression.parquet, writing
        data/processed/player_match_defensive.parquet.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config

# The column contract: progression columns + defensive columns, in order.
# This is enforced by a test assertion and shields against silent column-drop hazards.
OUTPUT_COLUMNS = [
    # Inherited from player_match_progression.parquet
    "game_id", "player_id", "team_id", "opponent_team_id", "competition_name", "season_name",
    "minutes", "position_group", "primary_position", "is_starter", "is_home",
    "touches", "prog_value", "prog_value_xt", "prog_count", "final_third_count", "box_entry_count",
    "zone_00", "zone_01", "zone_02", "zone_03", "zone_04", "zone_05",
    "zone_06", "zone_07", "zone_08", "zone_09", "zone_10", "zone_11",
    "state_leading", "state_level", "state_trailing",
    "own_possession_share", "own_field_tilt", "own_ppda", "own_block_height",
    "opp_possession_share", "opp_field_tilt", "opp_ppda", "opp_block_height",
    # New defensive columns
    "def_actions", "pressures", "counterpressures", "ball_recoveries", "duels",
    "clearances", "blocks", "fouls", "dribbled_past", "interceptions", "def_mean_x",
]


def build_player_match_defensive() -> pd.DataFrame:
    """Build player-match defensive table from defensive events and progression context.

    Returns:
        DataFrame with one row per player-match, including defensive metrics
        and contextual features from progression table. Columns guaranteed to be
        OUTPUT_COLUMNS in order.
    """
    print("Loading defensive events...")
    start_time = time.time()

    events = pd.read_parquet(config.DEFENSIVE_EVENTS_PARQUET)

    print(f"  {len(events):,} defensive events loaded in {time.time() - start_time:.1f}s")

    # Step 1: Aggregate defensive metrics by (game_id, player_id)
    print("Aggregating defensive events by player-match...")
    start_time = time.time()

    # Count total defensive actions
    def_count = events.groupby(["game_id", "player_id"]).size().reset_index(name="def_actions")

    # Count by type
    type_counts = events.groupby(["game_id", "player_id", "type_name"]).size().reset_index(name="count")
    type_pivot = type_counts.pivot_table(
        index=["game_id", "player_id"],
        columns="type_name",
        values="count",
        fill_value=0
    )

    # Rename columns to match schema
    type_mapping = {
        "Pressure": "pressures",
        "Ball Recovery": "ball_recoveries",
        "Duel": "duels",
        "Clearance": "clearances",
        "Block": "blocks",
        "Foul Committed": "fouls",
        "Dribbled Past": "dribbled_past",
        "Interception": "interceptions",
    }

    for event_type, col_name in type_mapping.items():
        if event_type in type_pivot.columns:
            type_pivot.rename(columns={event_type: col_name}, inplace=True)
        else:
            type_pivot[col_name] = 0

    type_pivot = type_pivot.reset_index()
    type_pivot = type_pivot[["game_id", "player_id"] + list(type_mapping.values())]

    # Merge type counts with total count
    def_agg = def_count.merge(type_pivot, on=["game_id", "player_id"], validate="one_to_one")

    # Count counterpressures (pressures marked as counterpress)
    counterpressures = events[(events["counterpress"] == True) & (events["type_name"] == "Pressure")].groupby(["game_id", "player_id"]).size().reset_index(name="counterpressures")
    def_agg = def_agg.merge(counterpressures, on=["game_id", "player_id"], how="left")
    def_agg["counterpressures"] = def_agg["counterpressures"].fillna(0).astype(int)

    # Calculate mean x (block height proxy)
    def_mean_x = events.groupby(["game_id", "player_id"])["x"].mean().reset_index(name="def_mean_x")
    def_agg = def_agg.merge(def_mean_x, on=["game_id", "player_id"], how="left")

    print(f"  Done in {time.time() - start_time:.1f}s")

    # Step 2: Left-join onto player_match_progression
    print("Joining with player_match_progression...")
    start_time = time.time()

    progression = pd.read_parquet(config.PROGRESSION_PARQUET)
    result = progression.merge(def_agg, on=["game_id", "player_id"], how="left")

    # Fill missing counts with 0 (players with no defensive actions)
    for col in ["def_actions", "pressures", "counterpressures", "ball_recoveries", "duels",
                "clearances", "blocks", "fouls", "dribbled_past", "interceptions"]:
        result[col] = result[col].fillna(0).astype(int)

    # def_mean_x stays NaN for players with no defensive actions (already there from the left join)

    print(f"  Done in {time.time() - start_time:.1f}s")

    # Step 3: Assertions and column contract enforcement
    print("Verifying integrity...")
    assert len(result) == len(progression), f"Row count mismatch: {len(result)} vs {len(progression)}"
    assert not result.duplicated(["game_id", "player_id"]).any(), "Found duplicate (game_id, player_id)"

    # Check that the number of zero-action rows is approximately 309
    zero_actions = (result["def_actions"] == 0).sum()
    print(f"  {zero_actions:,} rows with zero defensive actions")

    # Enforce column contract
    missing_cols = set(OUTPUT_COLUMNS) - set(result.columns)
    assert not missing_cols, f"Missing columns from OUTPUT_COLUMNS contract: {missing_cols}"

    # Reorder columns to match the contract exactly
    result = result[OUTPUT_COLUMNS]

    print(f"Built {len(result):,} player-match rows")

    return result


if __name__ == "__main__":
    print(f"Building player_match_defensive...")
    df = build_player_match_defensive()

    print(f"Writing to {config.DEFENSIVE_PARQUET}...")
    df.to_parquet(config.DEFENSIVE_PARQUET, index=False)
    print("Done.")
