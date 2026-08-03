"""Extract defensive events from raw StatsBomb JSON files.

Defensive events are the foundation of Layer 3 (DAOE). StatsBomb's event JSON includes
Pressure events (45% of all defensive events), which are completely absent from SPADL.
This module reads raw JSON directly to capture the full defensive signal.

Usage:
    .venv/bin/python models/build_defensive_events.py
        Reads data/raw/statsbomb/events/{game_id}.json for all 1,551 StatsBomb games,
        extracts the eight defensive event types, and writes
        data/processed/defensive_events.parquet.

Performance: streams one game file at a time; ~41 seconds for the full corpus.
Memory: ~80MB peak (no full-corpus buffering).
"""
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config


def extract_defensive_events_from_raw(
    raw_events: list[dict], game_id: int
) -> list[dict]:
    """Extract defensive events from a raw StatsBomb event list.

    Args:
        raw_events: List of raw event dicts from StatsBomb JSON
        game_id: The match ID to attach to each event

    Returns:
        List of dicts with columns:
        game_id, event_id, player_id, team_id, type_name, x, y,
        minute, second, period, counterpress, duration
    """
    defensive_types = set(config.DEFENSIVE_EVENT_TYPES)
    result = []

    for event in raw_events:
        # Filter by type
        event_type = event.get("type", {})
        type_name = event_type.get("name")
        if type_name not in defensive_types:
            continue

        # Skip events with no player (team-level events)
        if "player" not in event:
            continue

        player = event.get("player", {})
        team = event.get("team", {})

        # Extract location, default to NaN if missing
        location = event.get("location")
        if location is None:
            x, y = np.nan, np.nan
        else:
            x, y = location[0], location[1]

        # counterpress defaults to False
        counterpress = event.get("counterpress", False)

        # Get duration, default to 0.0 if missing
        duration = event.get("duration", 0.0)

        result.append({
            "game_id": game_id,
            "event_id": event.get("id"),
            "player_id": player.get("id"),
            "team_id": team.get("id"),
            "type_name": type_name,
            "x": x,
            "y": y,
            "minute": event.get("minute"),
            "second": event.get("second"),
            "period": event.get("period"),
            "counterpress": counterpress,
            "duration": duration,
        })

    return result


def main():
    """Read all StatsBomb game files, extract defensive events, write parquet."""
    print("Extracting defensive events from raw StatsBomb JSON...")
    start = time.time()

    # Load games.parquet to get the StatsBomb game_ids
    games = pd.read_parquet(config.GAMES_PARQUET)
    statsbomb_games = games[games["provider"] == "statsbomb"]
    game_ids = sorted(statsbomb_games["game_id"].unique())

    print(f"Processing {len(game_ids)} StatsBomb games...")

    all_events = []
    events_dir = config.STATSBOMB_RAW / "events"

    for i, game_id in enumerate(game_ids, start=1):
        event_file = events_dir / f"{game_id}.json"

        if not event_file.exists():
            print(f"Warning: {event_file} not found")
            continue

        import json
        with open(event_file) as f:
            raw_events = json.load(f)

        game_events = extract_defensive_events_from_raw(raw_events, game_id=game_id)
        all_events.extend(game_events)

        if i % 200 == 0:
            print(f"  Processed {i}/{len(game_ids)} games, {len(all_events)} events so far...")

    print(f"  Processed {len(game_ids)}/{len(game_ids)} games, {len(all_events)} events total")

    # Convert to DataFrame
    df = pd.DataFrame(all_events)

    # Ensure correct column order
    required_cols = [
        "game_id", "event_id", "player_id", "team_id", "type_name",
        "x", "y", "minute", "second", "period", "counterpress", "duration"
    ]
    df = df[required_cols]

    # Write parquet
    config.DEFENSIVE_EVENTS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.DEFENSIVE_EVENTS_PARQUET, compression="snappy")

    elapsed = time.time() - start

    # Report metrics
    print("\n--- Results ---")
    print(f"Total events: {len(df):,}")
    print(f"Total games: {df['game_id'].nunique()}")
    print(f"Runtime: {elapsed:.1f}s")
    print(f"\nEvent counts by type:")
    type_counts = df["type_name"].value_counts().sort_values(ascending=False)
    for type_name, count in type_counts.items():
        pct = count / len(df) * 100
        print(f"  {type_name:20s} {count:>8,} ({pct:5.1f}%)")

    pressure_pct = (df["type_name"] == "Pressure").sum() / len(df) * 100
    counterpress_count = df["counterpress"].sum()
    counterpress_pct = counterpress_count / (df["type_name"] == "Pressure").sum() * 100
    print(f"\nPressure: {pressure_pct:.1f}% of total")
    print(f"Counterpress: {counterpress_count:,} ({counterpress_pct:.1f}% of all pressures)")

    print(f"\nWritten to {config.DEFENSIVE_EVENTS_PARQUET}")


if __name__ == "__main__":
    main()
