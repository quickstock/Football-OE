"""Over-expected machinery: season aggregation, bootstrap confidence intervals, percentiles.

Shared metric-agnostic layer for PAOE (Layer 2) and DAOE (Phase 4). One bootstrap
implementation, one aggregation path, tested once.

Design:
- `season_over_expected` sums actuals and expecteds within grouping columns (e.g., player_id).
- `bootstrap_ci` resamples player-match rows to estimate uncertainty.
- `position_group_percentiles` ranks within position group, not globally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def season_over_expected(
    rows: pd.DataFrame,
    actual_col: str,
    expected_col: str,
    group_cols: tuple[str, ...] = ("player_id",),
) -> pd.DataFrame:
    """Aggregate per-match rows to season totals.

    Args:
        rows: DataFrame with actual, expected, and grouping columns. Must include
              a "minutes" column for per-90 scaling (caller's responsibility).
        actual_col: Name of the actual value column.
        expected_col: Name of the expected value column.
        group_cols: Tuple of column names to group by (default: ("player_id",)).

    Returns:
        DataFrame with one row per group, containing:
        - All group columns
        - actual_sum: sum of actual values
        - expected_sum: sum of expected values
        - over_expected: actual_sum - expected_sum
        - match_count: number of rows in the group
        - minutes_sum: sum of minutes

    Raises:
        ValueError: if "minutes" column is missing.
    """
    if "minutes" not in rows.columns:
        raise ValueError(
            'season_over_expected requires a "minutes" column; '
            "caller must handle per-90 scaling and zero-minute guards"
        )

    # Single groupby call: aggregate actual, expected, minutes; count rows
    # observed=True: do not emit phantom rows for unobserved categories
    result = rows.groupby(list(group_cols), as_index=False, observed=True).agg({
        actual_col: "sum",
        expected_col: "sum",
        "minutes": "sum",
    })

    # Rename aggregated columns
    result = result.rename(columns={
        actual_col: "actual_sum",
        expected_col: "expected_sum",
        "minutes": "minutes_sum",
    })

    # Compute over_expected
    result["over_expected"] = result["actual_sum"] - result["expected_sum"]

    # Add match_count in one pass using size
    # observed=True: consistent with agg above, prevents phantom rows
    match_counts = rows.groupby(list(group_cols), as_index=False, observed=True).size()
    match_counts = match_counts.rename(columns={"size": "match_count"})
    result = result.merge(match_counts, on=list(group_cols), how="left")

    return result


def bootstrap_ci(
    rows: pd.DataFrame,
    actual_col: str,
    expected_col: str,
    n_resamples: int,
    ci_level: float,
    seed: int,
) -> tuple[float, float]:
    """Bootstrap confidence interval for season over-expected.

    Resamples player-matches (not actions) with replacement n_resamples times,
    computes the season total for each resample, and returns the lower and upper
    bounds of a two-sided confidence interval.

    Args:
        rows: DataFrame with actual and expected columns (one row per player-match).
        actual_col: Name of the actual value column.
        expected_col: Name of the expected value column.
        n_resamples: Number of bootstrap resamples (must be > 0).
        ci_level: Confidence level in (0, 1), e.g., 0.90 for 90% CI.
        seed: Random seed for reproducibility.

    Returns:
        Tuple (lower_bound, upper_bound) of the CI.

    Raises:
        ValueError: if rows is empty, n_resamples <= 0, or ci_level not in (0, 1).
    """
    # Preconditions
    if len(rows) == 0:
        raise ValueError("bootstrap_ci requires non-empty rows")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}")
    if not (0 < ci_level < 1):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    rng = np.random.default_rng(seed)

    # Compute residuals for each row
    residuals = rows[actual_col].values - rows[expected_col].values

    # Bootstrap: resample player-matches with replacement
    n_matches = len(rows)
    resampled_totals = []

    for _ in range(n_resamples):
        indices = rng.choice(n_matches, size=n_matches, replace=True)
        resampled_total = residuals[indices].sum()
        resampled_totals.append(resampled_total)

    resampled_totals = np.array(resampled_totals)

    # Two-sided CI: compute lower and upper percentiles
    # At ci_level, alpha = 1 - ci_level
    # Lower percentile = (alpha/2)*100, Upper percentile = (1 - alpha/2)*100
    # E.g., ci_level=0.90 gives alpha=0.10, percentiles 5 and 95
    alpha = 1.0 - ci_level
    lower_percentile = alpha / 2 * 100
    upper_percentile = (1.0 - alpha / 2) * 100

    lower = np.percentile(resampled_totals, lower_percentile)
    upper = np.percentile(resampled_totals, upper_percentile)

    return float(lower), float(upper)


def position_group_percentiles(
    season: pd.DataFrame,
    value_col: str,
    group_col: str = "position_group",
) -> pd.Series:
    """Compute percentile ranks within position group.

    Each position group is ranked independently from 0 to 100, so the top
    player in each position reaches 100. Percentiles use rank(pct=True)*100,
    which floors at 100/n for each group and propagates NaN as NaN.

    Args:
        season: DataFrame with value_col and group_col.
        value_col: Name of the column to rank on.
        group_col: Name of the grouping column (default: "position_group").

    Returns:
        Series aligned to season.index (preserving all row indices, including
        duplicates) with percentile rank (0-100) as values. Assignable back:
        season["percentile"] = position_group_percentiles(season, "oe", "position_group").
    """
    # Compute percentile rank within each group using transform
    # This preserves the original index alignment
    result = season.groupby(group_col, observed=True)[value_col].transform(
        lambda x: x.rank(pct=True, method="average") * 100
    )

    result.name = "percentile_rank"

    return result
