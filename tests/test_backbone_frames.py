"""Frame-orientation contract tests.

The stored SPADL parquet is in the ACTING-TEAM frame; socceraction's VAEP
feature transformers need the FIXED home-team frame. A silent swap inverts every
positional feature while still looking plausible, so these tests pin the
semantics against both synthetic fixtures and real data.
"""
import numpy as np
import pandas as pd
import pytest

from data import config
from models import backbone_frames as bf

FIELD_LENGTH = 105.0
FIELD_WIDTH = 68.0

HOME, AWAY = 10, 20

requires_spadl = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="needs data/processed/spadl_actions.parquet (run `make data`)",
)


def _synthetic(frame: str) -> pd.DataFrame:
    """Two shots per side. In the acting frame both attack +x; in the fixed
    frame the away team attacks -x."""
    rows = [
        (HOME, "shot", 100.0, 34.0), (HOME, "shot", 95.0, 30.0),
        (HOME, "pass", 50.0, 20.0), (HOME, "pass", 60.0, 40.0),
        (HOME, "shot", 98.0, 36.0), (HOME, "shot", 92.0, 33.0),
        (HOME, "shot", 90.0, 31.0),
    ]
    away_x = [100.0, 95.0, 98.0, 92.0, 90.0]
    for x in away_x:
        rows.append((AWAY, "shot", x if frame == "acting" else FIELD_LENGTH - x, 34.0))
    df = pd.DataFrame(rows, columns=["team_id", "type_name", "start_x", "start_y"])
    df["end_x"] = df["start_x"]
    df["end_y"] = df["start_y"]
    df["action_id"] = np.arange(len(df))
    df["period_id"] = 1
    return df


def test_mirror_away_team_is_an_involution():
    df = _synthetic("acting")
    once = bf.mirror_away_team(df, HOME)
    twice = bf.mirror_away_team(once, HOME)
    for col in ("start_x", "start_y", "end_x", "end_y"):
        np.testing.assert_allclose(twice[col].to_numpy(), df[col].to_numpy())


def test_mirror_away_team_leaves_home_rows_untouched():
    df = _synthetic("acting")
    out = bf.mirror_away_team(df, HOME)
    home = df["team_id"] == HOME
    for col in ("start_x", "start_y", "end_x", "end_y"):
        np.testing.assert_allclose(out.loc[home, col].to_numpy(),
                                   df.loc[home, col].to_numpy())


def test_mirror_away_team_mirrors_end_coordinates_too():
    """Guards a partial-mirror bug that only flips the start of each action."""
    df = _synthetic("acting")
    out = bf.mirror_away_team(df, HOME)
    away = df["team_id"] == AWAY
    np.testing.assert_allclose(out.loc[away, "end_x"].to_numpy(),
                               FIELD_LENGTH - df.loc[away, "end_x"].to_numpy())
    np.testing.assert_allclose(out.loc[away, "end_y"].to_numpy(),
                               FIELD_WIDTH - df.loc[away, "end_y"].to_numpy())


def test_mirror_away_team_does_not_mutate_its_input():
    df = _synthetic("acting")
    before = df["start_x"].copy()
    bf.mirror_away_team(df, HOME)
    np.testing.assert_allclose(df["start_x"].to_numpy(), before.to_numpy())


def test_detect_frame_distinguishes_the_two_frames():
    assert bf.detect_frame(_synthetic("acting"), HOME) == "acting"
    assert bf.detect_frame(_synthetic("fixed"), HOME) == "fixed"


def test_detect_frame_returns_unknown_without_enough_shots():
    df = _synthetic("acting").head(3)
    assert bf.detect_frame(df, HOME) == "unknown"


@requires_spadl
def test_stored_parquet_is_in_the_acting_team_frame():
    """F1: build_spadl.py already applied play_left_to_right."""
    games = bf.load_games(provider="statsbomb").head(8)
    verdicts = []
    for _, g in games.iterrows():
        acts = bf.load_game_actions(int(g.game_id))
        verdicts.append(bf.detect_frame(acts, int(g.home_team_id)))
    assert "fixed" not in verdicts, verdicts
    assert verdicts.count("acting") >= 5, verdicts


@requires_spadl
def test_to_fixed_frame_puts_away_shots_in_their_own_half():
    games = bf.load_games(provider="statsbomb").head(8)
    for _, g in games.iterrows():
        acts = bf.load_game_actions(int(g.game_id))
        fixed = bf.to_fixed_frame(acts, int(g.home_team_id))
        assert bf.detect_frame(fixed, int(g.home_team_id)) in ("fixed", "unknown")


@requires_spadl
def test_mirror_matches_socceraction_exactly():
    """We own the transform; this pins it to upstream semantics."""
    import socceraction.spadl as spadl

    games = bf.load_games(provider="statsbomb").head(3)
    for _, g in games.iterrows():
        acts = bf.load_game_actions(int(g.game_id))
        ours = bf.mirror_away_team(acts, int(g.home_team_id))
        theirs = spadl.play_left_to_right(acts, int(g.home_team_id))
        for col in ("start_x", "start_y", "end_x", "end_y"):
            np.testing.assert_allclose(ours[col].to_numpy(), theirs[col].to_numpy())


@requires_spadl
def test_load_game_actions_is_sorted_by_action_id_on_a_clean_rangeindex():
    """F12/F13: labels and formula use positional ops, so this is load-bearing."""
    gid = int(bf.load_games(provider="statsbomb").iloc[0].game_id)
    acts = bf.load_game_actions(gid)
    assert isinstance(acts.index, pd.RangeIndex)
    assert acts.index[0] == 0 and acts.index[-1] == len(acts) - 1
    assert acts["action_id"].is_monotonic_increasing
    assert acts["action_id"].is_unique
    assert acts["period_id"].is_monotonic_increasing


@requires_spadl
def test_iter_games_covers_every_game_of_a_provider_exactly_once():
    seen = [meta.game_id for meta, _ in bf.iter_games(provider="wyscout",
                                                      columns=["game_id", "action_id"])]
    expected = bf.load_games(provider="wyscout")["game_id"].tolist()
    assert sorted(seen) == sorted(expected)
    assert len(seen) == len(set(seen))
