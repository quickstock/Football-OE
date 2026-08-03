"""Over-expected machinery: aggregation, bootstrap CIs, percentiles.

Metric-agnostic shared layer for PAOE (Layer 2) and DAOE (Phase 4).
All tests run on synthetic data; no artifacts required.
"""
import numpy as np
import pandas as pd
import pytest

from models import oe_core


def test_season_over_expected_sums_differences():
    """Player whose actual exceeds expected by 0.1 in each of 10 matches has season OE of 1.0."""
    rows = pd.DataFrame({
        "player_id": [1] * 10,
        "actual": [0.1] * 10,
        "expected": [0.0] * 10,
        "minutes": [90.0] * 10,
    })
    result = oe_core.season_over_expected(rows, "actual", "expected", group_cols=("player_id",))
    assert len(result) == 1
    assert result.iloc[0]["over_expected"] == pytest.approx(1.0)


def test_season_over_expected_returns_summed_columns():
    """Output includes summed actual, expected, difference, match count, and minutes."""
    rows = pd.DataFrame({
        "player_id": [1, 1, 2, 2],
        "actual": [0.5, 0.3, 0.2, 0.1],
        "expected": [0.4, 0.2, 0.3, 0.1],
        "minutes": [90.0, 45.0, 80.0, 90.0],
    })
    result = oe_core.season_over_expected(rows, "actual", "expected", group_cols=("player_id",))

    # Check shape and columns
    assert len(result) == 2
    required_cols = {"actual_sum", "expected_sum", "over_expected", "match_count", "minutes_sum"}
    assert required_cols.issubset(result.columns)

    # Check player 1
    p1 = result[result["player_id"] == 1].iloc[0]
    assert p1["actual_sum"] == pytest.approx(0.8)
    assert p1["expected_sum"] == pytest.approx(0.6)
    assert p1["over_expected"] == pytest.approx(0.2)
    assert p1["match_count"] == 2
    assert p1["minutes_sum"] == pytest.approx(135.0)


def test_season_over_expected_raises_without_minutes_column():
    """Fail fast if minutes column is missing."""
    rows = pd.DataFrame({
        "player_id": [1, 1],
        "actual": [0.5, 0.3],
        "expected": [0.4, 0.2],
    })
    with pytest.raises(ValueError, match="requires a \"minutes\" column"):
        oe_core.season_over_expected(rows, "actual", "expected", group_cols=("player_id",))


def test_season_over_expected_no_phantom_rows_for_unobserved_categories():
    """With categorical group column, no phantom rows for unobserved categories.

    observed=True prevents pandas from emitting rows for unobserved categories,
    which would have match_count=0 and minutes_sum=0.0 (zero denominator hazard).
    """
    # Create a categorical group column with unobserved categories
    rows = pd.DataFrame({
        "position": pd.Categorical(["CM", "CM"], categories=["CM", "CB", "ST"]),
        "actual": [0.5, 0.3],
        "expected": [0.4, 0.2],
        "minutes": [90.0, 45.0],
    })

    result = oe_core.season_over_expected(
        rows, "actual", "expected", group_cols=("position",)
    )

    # Should have exactly 1 row (for "CM"), not 3 (CM, CB, ST)
    assert len(result) == 1
    assert result.iloc[0]["position"] == "CM"
    # Verify no phantom rows with zero minutes
    assert (result["minutes_sum"] > 0).all()


def test_bootstrap_ci_preconditions():
    """Validate preconditions: empty rows, invalid n_resamples, invalid ci_level."""
    rows_valid = pd.DataFrame({
        "player_id": [1],
        "actual": [0.5],
        "expected": [0.0],
    })

    # Empty rows
    empty_rows = pd.DataFrame({"actual": [], "expected": []})
    with pytest.raises(ValueError, match="non-empty rows"):
        oe_core.bootstrap_ci(empty_rows, "actual", "expected", 100, 0.90, 42)

    # n_resamples <= 0
    with pytest.raises(ValueError, match="n_resamples must be > 0"):
        oe_core.bootstrap_ci(rows_valid, "actual", "expected", 0, 0.90, 42)

    # ci_level not in (0, 1)
    with pytest.raises(ValueError, match="ci_level must be in"):
        oe_core.bootstrap_ci(rows_valid, "actual", "expected", 100, 0.0, 42)

    with pytest.raises(ValueError, match="ci_level must be in"):
        oe_core.bootstrap_ci(rows_valid, "actual", "expected", 100, 1.0, 42)


def test_bootstrap_ci_contains_point_estimate():
    """The CI's lower and upper bounds should bracket the point estimate."""
    rows = pd.DataFrame({
        "player_id": [1, 1, 1, 1, 1],
        "actual": [0.2, 0.3, 0.25, 0.28, 0.22],
        "expected": [0.1, 0.1, 0.1, 0.1, 0.1],
    })
    point_est = (rows["actual"].sum() - rows["expected"].sum())
    lower, upper = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    assert lower <= point_est <= upper


def test_bootstrap_ci_percentile_calculation():
    """CI percentile logic must compute (alpha/2, 1-alpha/2) percentiles, not wrong variants.

    Single-row case: residual=5 always gives CI=(5, 5).
    This catches mutations like alpha/2→alpha (giving 10th/90th percentiles instead of 5th/95th),
    or using min/max instead of percentiles.
    """
    rows = pd.DataFrame({
        "player_id": [1],
        "actual": [5.0],
        "expected": [0.0],
    })
    # With one row, every resample draws [5.0], so sum is always 5.0
    # Any percentile of [5.0, 5.0, ...] is 5.0
    lower, upper = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=100, ci_level=0.90, seed=42
    )
    assert lower == pytest.approx(5.0)
    assert upper == pytest.approx(5.0)

    # Multi-row case with continuous distribution: verify the CI width is sensitive to percentile choice.
    # Residuals uniformly distributed around 0 to 10 (10 rows).
    # With ci_level=0.50, alpha=0.50, lower_pctl=25, upper_pctl=75.
    # Changing to alpha (50th, 50th) would give degenerate CI.
    rows2 = pd.DataFrame({
        "player_id": [1] * 10,
        "actual": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        "expected": [0.0] * 10,
    })
    lower2, upper2 = oe_core.bootstrap_ci(
        rows2, "actual", "expected", n_resamples=5000, ci_level=0.50, seed=42
    )
    # With ci_level=0.50, we get 25th and 75th percentiles of the resampled sums.
    # The width should be large (not degenerate like alpha/2→alpha would give: 50th percentile).
    width = upper2 - lower2
    assert width > 5.0, f"CI width {width} should be large for 50% CI with variance; if alpha/2→alpha, width would be ~0"
    # Point estimate is sum(0..9) = 45
    assert lower2 < 45.0 < upper2


def test_bootstrap_ci_zero_variance_gives_narrow_interval():
    """Player with identical residual across matches gets narrow CI."""
    rows = pd.DataFrame({
        "player_id": [1, 1, 1, 1, 1],
        "actual": [0.2, 0.2, 0.2, 0.2, 0.2],
        "expected": [0.1, 0.1, 0.1, 0.1, 0.1],
    })
    lower, upper = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    # Width should be very small (ideally 0, but floating point may add tiny noise)
    width = upper - lower
    assert width < 0.01


def test_bootstrap_ci_wider_spread_gives_wider_interval():
    """Wider spread of residuals monotonically increases CI width."""
    # Low variance case
    rows_low = pd.DataFrame({
        "player_id": [1, 1, 1, 1, 1],
        "actual": [0.10, 0.11, 0.09, 0.10, 0.11],
        "expected": [0.0] * 5,
    })
    lower_low, upper_low = oe_core.bootstrap_ci(
        rows_low, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    width_low = upper_low - lower_low

    # High variance case
    rows_high = pd.DataFrame({
        "player_id": [1, 1, 1, 1, 1],
        "actual": [0.0, 0.5, -0.3, 0.4, -0.1],
        "expected": [0.0] * 5,
    })
    lower_high, upper_high = oe_core.bootstrap_ci(
        rows_high, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    width_high = upper_high - lower_high

    # Higher variance must produce wider interval
    assert width_high > width_low


def test_bootstrap_ci_reproducible_for_fixed_seed():
    """Fixed seed reproduces the same CI."""
    rows = pd.DataFrame({
        "player_id": [1, 1, 1, 1, 1],
        "actual": [0.2, 0.3, 0.25, 0.28, 0.22],
        "expected": [0.1, 0.1, 0.1, 0.1, 0.1],
    })
    lower1, upper1 = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    lower2, upper2 = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    assert lower1 == lower2
    assert upper1 == upper2


def test_bootstrap_ci_differs_for_different_seed():
    """Different seed should produce different CI (with high-variance data)."""
    rows = pd.DataFrame({
        "player_id": [1] * 10,
        "actual": [0.0, 0.5, -0.3, 0.4, -0.1, 0.2, 0.3, 0.1, -0.2, 0.6],
        "expected": [0.0] * 10,
    })
    lower1, upper1 = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=1000, ci_level=0.90, seed=42
    )
    lower2, upper2 = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=1000, ci_level=0.90, seed=99
    )
    # With high variance and large sample, different seeds should give different results
    assert (lower1 != lower2) or (upper1 != upper2)


def test_ci_bounds_are_the_expected_percentiles_not_the_extremes():
    """Pins the actual percentile arithmetic. Replaces directional bound test.

    A loose width bound like 'width > 5.0' is satisfied by:
    - Correct percentiles (e.g., 25th/75th)
    - Incorrect min/max (gives 0/20 instead of 10/20)
    - Incorrect alpha instead of alpha/2 (gives degenerate interval)

    With two matches whose residuals are [0, 10], resampled sums are [0, 10, 20].
    At ci_level=0.50, the 25th and 75th percentiles are exactly 10.0 and 20.0.
    Min/max would incorrectly give (0.0, 20.0); alpha mutation would give (10.0, 10.0).
    """
    rows = pd.DataFrame({
        "player_id": [1, 1],
        "actual": [0.0, 10.0],
        "expected": [0.0, 0.0],
    })

    # With seed=1, ci_level=0.50, we get exactly (10.0, 20.0)
    lower, upper = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=10000, ci_level=0.50, seed=1
    )

    # Exact assertion catches all three mutations:
    # - min/max → (0.0, 20.0) fails
    # - alpha/2→alpha → (10.0, 10.0) fails
    # - 0.0/100.0 (explicit min/max) → (0.0, 20.0) fails
    assert (lower, upper) == pytest.approx((10.0, 20.0))


def test_position_group_percentiles_computed_within_group():
    """Top CM and top CB each reach ~100 on separate scales."""
    season = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "position_group": ["CM", "CM", "CM", "CM", "CB", "CB", "CB", "CB"],
        "over_expected": [0.5, 1.0, 0.2, 0.7, 0.8, 0.3, 0.6, 0.1],
    })
    result = oe_core.position_group_percentiles(
        season, value_col="over_expected", group_col="position_group"
    )

    # Check that result is a Series aligned to season.index
    assert isinstance(result, pd.Series)
    assert result.name == "percentile_rank"
    assert len(result) == 8
    # Aligned to season.index, so no NaN when assigned back
    assert not result.isna().any()

    # Top CM (row index 1, value 1.0) should rank at 100
    assert result.iloc[1] == pytest.approx(100.0)

    # Top CB (row index 4, value 0.8) should rank at 100
    assert result.iloc[4] == pytest.approx(100.0)

    # Lowest in each group should rank near 0
    assert result.iloc[2] < 30  # lowest CM (0.2)
    assert result.iloc[7] < 30  # lowest CB (0.1)


def test_position_group_percentiles_assignable_to_frame():
    """Result must align to season.index, allowing assignment without NaN."""
    season = pd.DataFrame({
        "player_id": [1, 2, 3],
        "position_group": ["CM", "CM", "CB"],
        "over_expected": [0.5, 1.0, 0.8],
    })
    result = oe_core.position_group_percentiles(
        season, value_col="over_expected", group_col="position_group"
    )

    # Assign back to the frame — should not produce NaN
    season["percentile"] = result
    assert not season["percentile"].isna().any()


def test_position_group_percentiles_with_duplicated_index():
    """Handles duplicated indices (e.g., same player in multiple competitions)."""
    # Simulate a DataFrame with duplicated index (player appears in multiple competitions)
    season = pd.DataFrame({
        "player_id": [1, 1, 2],
        "competition": ["PL", "La Liga", "PL"],
        "position_group": ["CM", "CM", "CB"],
        "over_expected": [0.5, 0.6, 0.8],
    })
    season.index = [0, 0, 1]  # Duplicate index at 0

    result = oe_core.position_group_percentiles(
        season, value_col="over_expected", group_col="position_group"
    )

    # Should not raise; result aligns to season.index (including duplicates)
    assert len(result) == 3
    season["percentile"] = result
    # If this doesn't raise, the fix is correct
    assert len(season) == 3


def test_single_match_player_produces_degenerate_but_defined_interval():
    """A player with one match should produce a defined (if degenerate) CI."""
    rows = pd.DataFrame({
        "player_id": [1],
        "actual": [0.5],
        "expected": [0.3],
    })
    lower, upper = oe_core.bootstrap_ci(
        rows, "actual", "expected", n_resamples=500, ci_level=0.90, seed=42
    )
    # With one match, resampling always returns the same single row,
    # so the CI should be degenerate (lower == upper ≈ 0.2)
    assert isinstance(lower, (float, np.floating))
    assert isinstance(upper, (float, np.floating))
    assert lower == pytest.approx(0.2)  # 0.5 - 0.3
    assert upper == pytest.approx(0.2)
