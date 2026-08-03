"""Shared helpers for Phase 4 Task 5, used by both `tests/test_daoe.py` and
`tests/test_paoe.py`:

- `per_competition_bias` (5e): per-competition mean of a published per-90
  over-expected metric, and the cross-league spread in units of that
  metric's own pooled standard deviation.
- `player_season_weighted_average` + `cluster_bucket_bias_report` (5d, fix
  round 2): residual bias by position_group x team-style bucket, with a
  cluster-aware (per-PLAYER, not per-match) standard error and a
  season-level (not match-level) bucket assignment. See
  `cluster_bucket_bias_report`'s docstring for the two-part fix.

Deliberately NOT added to `models/oe_core.py`. The Phase 4 plan's global
constraints say to reuse that module unchanged -- it is production code,
already shared and already tested (`tests/test_oe_core.py`) between the two
layers' aggregation paths, and these functions are test-only: nothing in
`models/` calls them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def per_competition_bias(per90: pd.Series, competition_name: pd.Series) -> dict:
    """Per-competition mean of `per90`, and the cross-league spread of those
    means in units of `per90`'s own pooled standard deviation.

    An absolute spread bound cannot be shared between PAOE and DAOE -- their
    per-90 metrics sit on very different scales (DAOE's std is roughly an
    order of magnitude larger than PAOE's) -- so the comparison is always
    made scale-free, in pooled-std units, before applying one shared floor.

    Args:
        per90: published per-90 over-expected metric, one row per qualifying
            player (e.g. `daoe_per90`, `paoe_per90`).
        competition_name: aligned to `per90` by position (same length, same
            order) -- each player's competition label.

    Returns:
        dict with:
        - table: DataFrame(competition_name, mean, std, n), sorted by name.
        - pooled_std: std of `per90` across ALL qualifying players (not a
          per-league std).
        - spread: max(mean) - min(mean) across competitions.
        - spread_sd: spread / pooled_std.
    """
    if len(per90) != len(competition_name):
        raise ValueError(
            f"per90 (len {len(per90)}) and competition_name (len {len(competition_name)}) "
            "must be the same length"
        )

    frame = pd.DataFrame({
        "competition_name": np.asarray(competition_name),
        "per90": np.asarray(per90, dtype=np.float64),
    })
    table = (
        frame.groupby("competition_name", observed=True)["per90"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
        .sort_values("competition_name")
        .reset_index(drop=True)
    )
    pooled_std = float(frame["per90"].std())
    spread = float(table["mean"].max() - table["mean"].min())
    spread_sd = spread / pooled_std if pooled_std else float("nan")
    return {"table": table, "pooled_std": pooled_std, "spread": spread, "spread_sd": spread_sd}


def player_season_weighted_average(
    matches: pd.DataFrame, value_col: str, weight_col: str = "minutes"
) -> pd.Series:
    """Each player's minutes-weighted average of `value_col` across every
    row in `matches` -- e.g. a player's own SEASON-average
    `own_possession_share`, needed to assign a player to a season-level
    bucket rather than diluting them across whichever match-level buckets
    their individual games happened to land in (see
    `cluster_bucket_bias_report`'s docstring for why that dilution matters).

    Weights are clipped to a minimum of 1 minute so a legitimate zero-minute
    row (CLAUDE.md hazard) contributes no weight rather than a division
    error, without discarding the row's information for players who have
    other, real minutes elsewhere.

    Returns a Series indexed by `player_id`.
    """
    weights = matches[weight_col].clip(lower=1)
    weighted_value = matches[value_col] * weights
    numerator = weighted_value.groupby(matches["player_id"]).sum()
    denominator = weights.groupby(matches["player_id"]).sum()
    return numerator / denominator


def cluster_bucket_bias_report(
    season: pd.DataFrame,
    metric_col: str,
    group_cols: list[str],
    minutes_col: str = "minutes",
) -> dict:
    """Cluster-aware bucket bias: standard error uses the number of PLAYERS
    in a bucket, not the number of player-matches, and the bucket itself is
    assigned at the season level.

    **Fix round 2** (Phase 4 Task 5 coordinator review, superseding fix
    round 1's `bucket_bias_report`, now removed). Fix round 1 computed SE
    from ROW count (player-matches) using a match-level bucket assignment.
    Two compounding problems: (1) player-matches are not independent draws
    -- the same player contributes many correlated rows, so dividing by
    `sqrt(n_rows)` overstates the effective sample size; (2) a match-level
    `style_tercile` (cut on that SPECIFIC match's `own_possession_share`)
    dilutes a player's true role/context across whichever games they
    happened to play -- a winger who mostly plays for a high-possession team
    but has a handful of low-possession away matches gets split across
    multiple buckets, averaging away exactly the player-level signal the
    test is trying to detect. Both are fixed together: this function
    operates on an already player-SEASON-aggregated frame (one row per
    QUALIFYING player, with a season-level bucket assignment already
    computed by the caller -- e.g. via `player_season_weighted_average` on
    `own_possession_share`, not a match-level cut), computes each bucket's
    mean as a minutes-weighted mean OVER PLAYERS, and sets
    `se = pooled_std / sqrt(n_players)`.

    Shared between `tests/test_daoe.py` and `tests/test_paoe.py`.

    Args:
        season: one row per qualifying player, with `metric_col`,
            `minutes_col`, and every column in `group_cols` (the season-level
            bucket assignment) already present.
        metric_col: the published per-90 over-expected metric (e.g.
            `paoe_per90`, `daoe_per90`) -- already actual-expected, needs no
            further per-90 conversion here.
        group_cols: bucketing columns (e.g. `["position_group", "style_tercile"]`).
        minutes_col: minutes column, used only as the weight for each
            bucket's minutes-weighted mean.

    Returns:
        dict with:
        - table: DataFrame(*group_cols, players, oe90, se, n_se)
        - pooled_std: std of `metric_col` across ALL qualifying players (the
          same population the buckets are drawn from)
    """
    pooled_std = float(season[metric_col].std())

    def _bucket_stats(group: pd.DataFrame) -> pd.Series:
        n_players = len(group)
        oe90 = float(np.average(group[metric_col], weights=group[minutes_col]))
        se = pooled_std / np.sqrt(n_players) if n_players > 0 else float("nan")
        n_se = oe90 / se if se else float("nan")
        return pd.Series({"players": n_players, "oe90": oe90, "se": se, "n_se": n_se})

    table = (
        season.groupby(group_cols, observed=True)
        .apply(_bucket_stats, include_groups=False)
        .reset_index()
        .sort_values(group_cols)
        .reset_index(drop=True)
    )
    table["players"] = table["players"].astype(int)
    return {"table": table, "pooled_std": pooled_std}
