"""Player-season DAOE: the published metric.

Scores every StatsBomb player-match with the trained DAOE expectation model,
aggregates to player-season with ``oe_core.season_over_expected``, bootstraps
a fixed-seed 90% CI (``oe_core.bootstrap_ci``), and ranks players within
position group and within competition.

**Qualification filter.** ``config.DAOE_MIN_MINUTES`` (900) is applied here,
not left to downstream consumers: a season DAOE built from a handful of
appearances is noise, and CLAUDE.md's own hazard notes flag 900 minutes as
the stability threshold. The written parquet contains exactly the qualifying
players meeting this threshold.

**Position instability.** Roughly half of StatsBomb's 2,513 players carry more
than one ``position_group`` across their matches (substitutes appearing in
different slots, genuinely versatile players). The season grain needs exactly
one label per player, so it takes the group with the most total minutes, not
the modal match count -- a player's 10 starts at CB should outweigh 2 late-
substitute cameos at W.

**Within-competition percentiles.** Since rankings publish per league (RANKING_TARGETS),
the output includes both position-group percentiles and within-competition percentiles,
because a pooled percentile is distorted by a per-league effect that the model's
``competition_name`` feature reduced but did not eliminate entirely.

Usage:
    .venv/bin/python models/build_daoe.py 2>&1 | tee logs/build_daoe.log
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
from models import oe_core, train_daoe  # noqa: E402

TARGET = train_daoe.TARGET_COLUMN  # "def_actions"

# Fixed bootstrap seed -- 1,000 player-match resamples per player, fixed seed.
# One constant, reused for every player, not derived per-player.
BOOTSTRAP_SEED = 42

OUTPUT_COLUMNS: list[str] = [
    # competition_name/season_name are part of the KEY (SEASON_KEYS), not
    # decoration. competition_name was already emitted here for
    # percentile_competition; season_name is new and makes the grain explicit.
    "provider", "player_id", "competition_name", "season_name", "player_name",
    "position_group", "matches", "minutes",
    "def_actions_sum",
    "expected_sum", "daoe", "daoe_per90", "ci_lower", "ci_upper",
    "percentile", "percentile_competition",
]


# --- scoring ------------------------------------------------------------------

def load_booster() -> lgb.Booster:
    """The trained DAOE booster."""
    return lgb.Booster(model_file=str(train_daoe.MODEL_PATHS["primary"]))


def _predict(rows: pd.DataFrame, booster: lgb.Booster) -> np.ndarray:
    """Design-matrix + predict, mirroring build_paoe.py's pattern."""
    design = train_daoe.build_design_matrix(rows, "primary")
    return booster.predict(design.to_numpy(dtype=np.float32))


def add_scores(rows: pd.DataFrame, booster: lgb.Booster) -> pd.DataFrame:
    """Score every StatsBomb player-match with the primary model.

    Computes `expected` and `daoe = def_actions - expected`.
    """
    rows = rows.copy()
    rows["expected"] = _predict(rows, booster)
    rows["daoe"] = rows[TARGET] - rows["expected"]
    return rows


# --- season aggregation -------------------------------------------------------

# One row = one player in one competition-season. See
# models/build_paoe.SEASON_KEYS for why player_id alone is not the grain.
SEASON_KEYS = ("player_id", "competition_name", "season_name")


def _dominant_by_minutes(rows: pd.DataFrame, group_col: str) -> pd.Series:
    """Per player_id, the group_col value with the most total minutes.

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


def aggregate_season(scored: pd.DataFrame) -> pd.DataFrame:
    """Player-season aggregation: sum over matches, compute DAOE."""
    season = oe_core.season_over_expected(
        scored, TARGET, "expected", group_cols=SEASON_KEYS
    ).rename(columns={
        "actual_sum": "def_actions_sum",
        "expected_sum": "expected_sum",
        "over_expected": "daoe",
        "match_count": "matches",
        "minutes_sum": "minutes",
    })

    keyed = season.set_index(list(SEASON_KEYS)).index
    season["position_group"] = _dominant_by_minutes(scored, "position_group").reindex(keyed).to_numpy()
    # competition_name used to be attributed by minutes dominance. It is now part
    # of the key, so there is nothing left to attribute.
    season["player_name"] = _mode_by_player(scored, "player_name").reindex(keyed).to_numpy()
    season["provider"] = "statsbomb"
    return season


def add_bootstrap_ci(season: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """90% CI on the primary metric (daoe), 1,000 resamples, fixed seed."""
    wanted = set(map(tuple, season[list(SEASON_KEYS)].to_numpy()))
    subset = matches[[k in wanted for k in map(tuple, matches[list(SEASON_KEYS)].to_numpy())]]
    records = []
    for keys, group in subset.groupby(list(SEASON_KEYS)):
        lower, upper = oe_core.bootstrap_ci(
            group, TARGET, "expected",
            n_resamples=config.DAOE_BOOTSTRAP_RESAMPLES,
            ci_level=config.DAOE_CI_LEVEL,
            seed=BOOTSTRAP_SEED,
        )
        records.append(dict(zip(SEASON_KEYS, keys), ci_lower=lower, ci_upper=upper))
    ci = pd.DataFrame.from_records(records)
    return season.merge(ci, on=list(SEASON_KEYS), how="left", validate="one_to_one")


def _per90(value: pd.Series, minutes: pd.Series) -> np.ndarray:
    """Per-90 rate, guarded against the zero-minutes hazard.

    CLAUDE.md: 4 StatsBomb player-match rows legitimately have minutes==0;
    at season grain a qualifying player's minutes_sum is always >= 900, but
    the guard costs nothing and this function has no way to know that from
    its own signature.
    """
    return np.where(minutes > 0, value / minutes * 90.0, np.nan)


def qualifying(season: pd.DataFrame) -> pd.DataFrame:
    return season[season["minutes"] >= config.DAOE_MIN_MINUTES].copy()


def add_percentiles(season: pd.DataFrame) -> pd.DataFrame:
    """Position-group and within-competition percentiles."""
    season = season.copy()
    season["percentile"] = oe_core.position_group_percentiles(season, "daoe", "position_group")
    season["percentile_competition"] = oe_core.position_group_percentiles(season, "daoe", "competition_name")
    return season


def finalize(season: pd.DataFrame) -> pd.DataFrame:
    """Per-90 rates and percentiles, then select and order output columns."""
    season = season.copy()

    # Per-90 before percentiles (percentiles use the absolute daoe, not per-90)
    season["daoe_per90"] = _per90(season["daoe"], season["minutes"])

    season = add_percentiles(season)

    for column in OUTPUT_COLUMNS:
        assert column in season.columns, f"missing output column {column!r}"
    return season[OUTPUT_COLUMNS]


def main() -> None:
    started = time.perf_counter()

    print("Loading player_match_defensive.parquet...", flush=True)
    matches = pd.read_parquet(config.DEFENSIVE_PARQUET)
    player_names = pd.read_parquet(
        config.PLAYER_BASE_PARQUET, columns=["game_id", "player_id", "player_name"]
    )
    matches = matches.merge(
        player_names, on=["game_id", "player_id"], how="left", validate="one_to_one"
    )
    print(f"  {len(matches):,} rows, {matches['player_id'].nunique():,} players")

    booster = load_booster()

    print("Scoring with the primary model...", flush=True)
    scored = add_scores(matches, booster)

    print("Aggregating to player-season...", flush=True)
    season_full = aggregate_season(scored)
    print(f"  {len(season_full):,} players total, "
          f"{(season_full['minutes'] >= config.DAOE_MIN_MINUTES).sum():,} qualifying (>= "
          f"{config.DAOE_MIN_MINUTES} min)")

    season_qualifying = qualifying(season_full)

    print(f"Bootstrapping {config.DAOE_BOOTSTRAP_RESAMPLES}-resample "
          f"{config.DAOE_CI_LEVEL:.0%} CIs "
          f"(seed={BOOTSTRAP_SEED}, {len(season_qualifying):,} players)...", flush=True)
    bootstrap_started = time.perf_counter()
    season_qualifying = add_bootstrap_ci(season_qualifying, scored)
    print(f"  done in {time.perf_counter() - bootstrap_started:.1f}s")

    print("Computing per-90 rates and percentiles...", flush=True)
    season = finalize(season_qualifying)

    print("Verifying no inf/NaN leaked into required columns...", flush=True)
    always_finite = ["matches", "minutes", "def_actions_sum"]
    assert np.isfinite(season[always_finite].to_numpy(dtype=np.float64)).all()
    required = [
        "expected_sum", "daoe", "daoe_per90", "ci_lower", "ci_upper",
        "percentile", "percentile_competition",
    ]
    assert np.isfinite(season[required].to_numpy(dtype=np.float64)).all()
    assert (season["percentile"].between(0, 100)).all()
    assert (season["percentile_competition"].between(0, 100)).all()
    assert not season.duplicated(list(SEASON_KEYS)).any()

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    season.to_parquet(config.DAOE_SEASON_PARQUET, index=False)

    print(f"\nwrote {len(season):,} rows to {config.DAOE_SEASON_PARQUET}")
    print(f"done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
