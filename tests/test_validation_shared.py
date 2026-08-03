"""Unit tests for `tests/validation_shared`'s shared helpers, on synthetic
data only -- no artifacts required.

`per_competition_bias` is the one function `tests/test_daoe.py` and
`tests/test_paoe.py` both call for Task 5e. `player_season_weighted_average`
and `cluster_bucket_bias_report` are the ones both call for the
residual-bias-by-bucket check (fix round 2: cluster-aware, per-PLAYER
standard errors and a season-level bucket assignment, superseding fix round
1's row-level `bucket_bias_report`, now removed). Both layers' arithmetic is
pinned here independently of either layer's real numbers.
"""
import numpy as np
import pandas as pd
import pytest

from tests.validation_shared import (
    cluster_bucket_bias_report,
    per_competition_bias,
    player_season_weighted_average,
)


def test_spread_sd_is_zero_when_all_competitions_share_the_same_mean():
    per90 = pd.Series([1.0, 2.0, 3.0, 4.0] * 3)
    competition = pd.Series(["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"])
    report = per_competition_bias(per90, competition)
    assert report["spread"] == pytest.approx(0.0)
    assert report["spread_sd"] == pytest.approx(0.0)
    assert set(report["table"]["competition_name"]) == {"A", "B", "C"}
    assert (report["table"]["n"] == 4).all()


def test_spread_sd_matches_hand_computed_value():
    # Two leagues, no within-league variance, so pooled_std is driven purely
    # by the between-league gap: A=[0,0,0,0] mean 0, B=[10,10,10,10] mean 10.
    # Pooled values [0,0,0,0,10,10,10,10] -> pooled std (ddof=1) = sqrt(sum((x-5)^2)/7)
    per90 = pd.Series([0.0] * 4 + [10.0] * 4)
    competition = pd.Series(["A"] * 4 + ["B"] * 4)
    report = per_competition_bias(per90, competition)
    expected_pooled_std = float(per90.std())  # pandas default ddof=1, same as the helper
    assert report["pooled_std"] == pytest.approx(expected_pooled_std)
    assert report["spread"] == pytest.approx(10.0)
    assert report["spread_sd"] == pytest.approx(10.0 / expected_pooled_std)


def test_raises_on_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        per_competition_bias(pd.Series([1.0, 2.0]), pd.Series(["A"]))


def test_table_columns_and_sort_order():
    per90 = pd.Series([1.0, 2.0, 3.0])
    competition = pd.Series(["Serie A", "Bundesliga", "La Liga"])
    report = per_competition_bias(per90, competition)
    assert list(report["table"]["competition_name"]) == ["Bundesliga", "La Liga", "Serie A"]
    assert set(report["table"].columns) == {"competition_name", "mean", "std", "n"}


def test_n_column_reflects_group_sizes_not_total_rows():
    per90 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    competition = pd.Series(["A", "A", "B", "B", "B"])
    report = per_competition_bias(per90, competition)
    table = report["table"].set_index("competition_name")
    assert int(table.loc["A", "n"]) == 2
    assert int(table.loc["B", "n"]) == 3


# --- player_season_weighted_average --------------------------------------------

def test_player_season_weighted_average_is_minutes_weighted():
    """Player 1: two rows, value 0 (90 min) and value 10 (10 min) -> weighted
    average = (0*90 + 10*10) / (90+10) = 1.0, NOT the unweighted mean of 5.0."""
    matches = pd.DataFrame({
        "player_id": [1, 1],
        "value": [0.0, 10.0],
        "minutes": [90.0, 10.0],
    })
    result = player_season_weighted_average(matches, "value", "minutes")
    assert result.loc[1] == pytest.approx(1.0)
    assert result.loc[1] != pytest.approx(5.0)


def test_player_season_weighted_average_clips_zero_minutes_rather_than_dividing_by_zero():
    """A player whose only rows have zero minutes must not raise or produce
    inf/NaN -- weights are clipped to a minimum of 1 (CLAUDE.md's zero-minutes
    hazard)."""
    matches = pd.DataFrame({
        "player_id": [1, 1],
        "value": [2.0, 4.0],
        "minutes": [0.0, 0.0],
    })
    result = player_season_weighted_average(matches, "value", "minutes")
    assert np.isfinite(result.loc[1])


def test_player_season_weighted_average_one_row_per_player():
    matches = pd.DataFrame({
        "player_id": [1, 2, 3],
        "value": [1.0, 2.0, 3.0],
        "minutes": [90.0, 90.0, 90.0],
    })
    result = player_season_weighted_average(matches, "value", "minutes")
    assert len(result) == 3
    assert result.loc[2] == pytest.approx(2.0)


# --- cluster_bucket_bias_report --------------------------------------------------

def test_cluster_bucket_bias_report_se_uses_n_players_not_n_rows():
    """The whole point of fix round 2: SE must shrink with the PLAYER count
    of a bucket, not any row/match count -- here each row already IS one
    player-season, so this pins the formula directly: se = pooled_std /
    sqrt(n_players). 4 players, season metric 0,2,4,6 -> pooled std
    (ddof=1) = sqrt(20/3) = 2.5820; one bucket with all 4 players -> se =
    2.5820/sqrt(4)."""
    season = pd.DataFrame({
        "player_id": [1, 2, 3, 4],
        "metric": [0.0, 2.0, 4.0, 6.0],
        "minutes": [900.0, 900.0, 900.0, 900.0],
        "group": ["A", "A", "A", "A"],
    })
    report = cluster_bucket_bias_report(season, "metric", ["group"])
    row = report["table"].iloc[0]
    expected_pooled_std = float(pd.Series([0.0, 2.0, 4.0, 6.0]).std())
    assert report["pooled_std"] == pytest.approx(expected_pooled_std)
    assert int(row["players"]) == 4
    expected_se = expected_pooled_std / np.sqrt(4)
    assert row["se"] == pytest.approx(expected_se)
    assert row["n_se"] == pytest.approx(row["oe90"] / expected_se)


def test_cluster_bucket_bias_report_oe90_is_minutes_weighted_across_players():
    """oe90 must be a minutes-weighted mean over players, not an unweighted
    one: player A (10 min, metric 100 -- huge rate from a tiny sample) must
    not dominate player B (900 min, metric 0)."""
    season = pd.DataFrame({
        "player_id": [1, 2],
        "metric": [100.0, 0.0],
        "minutes": [10.0, 900.0],
        "group": ["A", "A"],
    })
    report = cluster_bucket_bias_report(season, "metric", ["group"])
    oe90 = report["table"].iloc[0]["oe90"]
    expected = (100.0 * 10.0 + 0.0 * 900.0) / (10.0 + 900.0)
    assert oe90 == pytest.approx(expected)
    assert oe90 < 50.0  # nowhere near the unweighted mean of 50.0


def test_cluster_bucket_bias_report_more_players_gives_smaller_se_same_oe90():
    """Self-calibrating: within one call (shared pooled_std across all 6
    players), a bucket with more PLAYERS gets a smaller SE and larger
    |n_se| for the same oe90 -- players alternate metric 0/2 (oe90=1.0
    regardless of how many pairs are included, nonzero pooled_std)."""
    season = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5, 6],
        "metric": [0.0, 2.0, 0.0, 2.0, 0.0, 2.0],
        "minutes": [900.0] * 6,
        "group": ["small", "small", "large", "large", "large", "large"],
    })
    report = cluster_bucket_bias_report(season, "metric", ["group"])
    table = report["table"].set_index("group")
    assert table.loc["large", "oe90"] == pytest.approx(table.loc["small", "oe90"])
    assert table.loc["large", "se"] < table.loc["small", "se"]
    assert table.loc["large", "n_se"] > table.loc["small", "n_se"]


def test_cluster_bucket_bias_report_grouping_by_multiple_columns():
    season = pd.DataFrame({
        "player_id": [1, 2, 3, 4],
        "metric": [1.0, 2.0, 3.0, 4.0],
        "minutes": [900.0, 900.0, 900.0, 900.0],
        "position_group": ["CM", "CM", "CB", "CB"],
        "tercile": ["low", "high", "low", "high"],
    })
    report = cluster_bucket_bias_report(season, "metric", ["position_group", "tercile"])
    table = report["table"]
    assert len(table) == 4
    assert set(table.columns) >= {"position_group", "tercile", "players", "oe90", "se", "n_se"}
    assert (table["players"] == 1).all()  # one row = one player per bucket here


def test_cluster_bucket_bias_report_matches_hand_computed_two_bucket_example():
    """End-to-end sanity check against a fully hand-computed example: 6
    players split 4/2 across two buckets, distinct metrics per bucket."""
    season = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5, 6],
        "metric": [1.0, 3.0, 5.0, 7.0, 10.0, 20.0],
        "minutes": [900.0] * 6,
        "group": ["A", "A", "A", "A", "B", "B"],
    })
    report = cluster_bucket_bias_report(season, "metric", ["group"])
    pooled_std = float(pd.Series([1.0, 3.0, 5.0, 7.0, 10.0, 20.0]).std())
    table = report["table"].set_index("group")
    assert report["pooled_std"] == pytest.approx(pooled_std)
    assert table.loc["A", "oe90"] == pytest.approx(4.0)  # equal minutes -> plain mean
    assert table.loc["A", "se"] == pytest.approx(pooled_std / np.sqrt(4))
    assert table.loc["B", "oe90"] == pytest.approx(15.0)
    assert table.loc["B", "se"] == pytest.approx(pooled_std / np.sqrt(2))
