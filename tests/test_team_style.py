"""Unit tests for the pure per-team-match style functions in models/build_team_style.py.

All tests here run against a tiny synthetic action frame (make_actions below) so the
maths is verifiable by hand -- no parquet I/O, no network, and fast regardless of how
big the real spadl_actions.parquet grows.
"""
import pytest
import pandas as pd
import numpy as np
from models import build_team_style as bts


def make_actions():
    """8 actions: team 1 has 3 passes (1 in final third), team 2 has 3 passes (0 final third),
    team 1 has 2 tackles at x=30 and x=50."""
    rows = [
        (1, "pass", 10.0), (1, "pass", 50.0), (1, "pass", 80.0),
        (2, "pass", 20.0), (2, "pass", 40.0), (2, "pass", 60.0),
        (1, "tackle", 30.0), (1, "tackle", 50.0),
    ]
    return pd.DataFrame(
        [{"game_id": 1, "team_id": t, "type_name": ty, "start_x": x, "start_y": 34.0}
         for t, ty, x in rows]
    )


def test_possession_share_counts_passes_and_dribbles():
    a = make_actions()
    assert bts.possession_share(a, 1) == pytest.approx(3 / 6)
    assert bts.possession_share(a, 2) == pytest.approx(3 / 6)


def test_field_tilt_uses_final_third_passes_only():
    a = make_actions()
    # team 1 has the only final-third pass (x=80 > 70)
    assert bts.field_tilt(a, 1) == pytest.approx(1.0)
    assert bts.field_tilt(a, 2) == pytest.approx(0.0)


def test_block_height_is_mean_x_of_defensive_actions():
    a = make_actions()
    assert bts.block_height(a, 1) == pytest.approx(40.0)


def test_block_height_is_nan_without_defensive_actions():
    a = make_actions()
    assert np.isnan(bts.block_height(a, 2))


def test_ppda_is_nan_when_no_defensive_actions_in_zone():
    a = make_actions()
    assert np.isnan(bts.ppda(a, 2, 1))


# --- PPDA zone-math regression tests ----------------------------------------
# The test above is too weak on its own: team 2 has zero defensive actions of
# ANY kind in make_actions(), so it can't tell the zone filter (start_x > 42)
# apart from DEFENSIVE_TYPES simply matching nothing -- it never forces the
# start_x comparison to matter. The tests below pin a concrete finite value,
# force the zone filter (not an empty type match) to be the reason for NaN,
# and lock down strictness at both x=42 and x=63 -- the two constants are
# deliberately different (42 = 105-63, the same physical zone read from each
# side's own attacking frame; see the module docstring) and swapping or
# loosening either is the single easiest regression to introduce here.

def _ppda_actions(rows):
    return pd.DataFrame(
        [{"game_id": 1, "team_id": t, "type_name": ty, "start_x": x, "start_y": 34.0}
         for t, ty, x in rows]
    )


def test_ppda_pins_a_specific_finite_value():
    """Hand-computed: team 1 pressing, team 2 in possession.

    Team 1 defensive actions with start_x > 42 (team's own zone):
    tackle@50 and interception@80 qualify (2). foul@20 is a defensive type
    but sits outside the zone and must NOT be counted. pass@90 is not a
    defensive type at all.
    Team 2 passes with start_x < 63 (opponent's own zone): x=10, 30, 60
    qualify (3). pass@70 is a pass but outside the zone and must NOT be
    counted. tackle@90 is a defensive type, not a pass, and must NOT be
    counted as an opponent pass.
    Expected ppda = 3 qualifying opponent passes / 2 qualifying team
    defensive actions = 1.5.
    """
    a = _ppda_actions([
        (1, "tackle", 50.0),
        (1, "interception", 80.0),
        (1, "foul", 20.0),
        (1, "pass", 90.0),
        (2, "pass", 10.0),
        (2, "pass", 30.0),
        (2, "pass", 60.0),
        (2, "pass", 70.0),
        (2, "tackle", 90.0),
    ])
    assert bts.ppda(a, team_id=1, opponent_id=2) == pytest.approx(1.5)


def test_ppda_is_nan_when_defensive_actions_exist_outside_zone():
    """Team 1 has three real defensive actions (tackle, interception,
    clearance -- proving DEFENSIVE_TYPES does match), but every one sits at
    or below x=42, i.e. outside the qualifying zone, so the zone filter --
    not an empty type match -- is what must drive the denominator to zero.
    Team 2 has passes inside their own zone (a nonzero would-be numerator),
    so NaN can only be explained by the team's own zone filter, not by there
    being no rows anywhere in the fixture.
    """
    a = _ppda_actions([
        (1, "tackle", 10.0),
        (1, "interception", 40.0),
        (1, "clearance", 0.0),
        (2, "pass", 20.0),
        (2, "pass", 50.0),
    ])
    assert np.isnan(bts.ppda(a, team_id=1, opponent_id=2))


def test_ppda_boundary_team_action_at_exactly_42_is_excluded():
    """start_x > 42 is strict: a team defensive action sitting exactly at
    x=42.0 -- the team's ONLY defensive action -- must not enter the
    qualifying zone. If the comparison were >= instead of >, denom would be
    1 and ppda would be finite (2.0, given the two opponent passes below);
    strict > correctly zeroes the denominator, so the result must be NaN.
    """
    a = _ppda_actions([
        (1, "tackle", 42.0),
        (2, "pass", 10.0),
        (2, "pass", 30.0),
    ])
    assert np.isnan(bts.ppda(a, team_id=1, opponent_id=2))


def test_ppda_boundary_opponent_pass_at_exactly_63_is_excluded():
    """start_x < 63 is strict: an opponent pass sitting exactly at x=63.0 --
    the opponent's ONLY pass -- must not enter their build-up zone. The team
    has one qualifying defensive action (denom=1), so the result is a
    determinate finite number rather than NaN: strict < excludes the
    boundary pass, leaving zero qualifying opponent passes, so
    ppda = 0/1 = 0.0 -- not the 1.0 you'd get if the boundary pass were
    wrongly included by a <= comparison.
    """
    a = _ppda_actions([
        (1, "tackle", 50.0),
        (2, "pass", 63.0),
    ])
    assert bts.ppda(a, team_id=1, opponent_id=2) == pytest.approx(0.0)


def test_shares_sum_to_one_across_the_two_teams():
    a = make_actions()
    assert bts.possession_share(a, 1) + bts.possession_share(a, 2) == pytest.approx(1.0)


# --- team_id provider-collision guard ---------------------------------------
# team_id has no cross-provider crosswalk (Task 5 finding). _check_team_id_
# provider_collisions is the structural guard main() runs against games.parquet
# before building anything -- mirrors build_spadl.py's game_id collision check.

def test_check_team_id_provider_collisions_raises_on_collision():
    games = pd.DataFrame(
        [
            {"home_team_id": 1, "away_team_id": 2, "provider": "statsbomb"},
            {"home_team_id": 2, "away_team_id": 3, "provider": "wyscout"},  # team_id 2 collides
        ]
    )
    with pytest.raises(ValueError, match="team_id"):
        bts._check_team_id_provider_collisions(games)


def test_check_team_id_provider_collisions_passes_when_disjoint():
    games = pd.DataFrame(
        [
            {"home_team_id": 1, "away_team_id": 2, "provider": "statsbomb"},
            {"home_team_id": 3, "away_team_id": 4, "provider": "wyscout"},
        ]
    )
    bts._check_team_id_provider_collisions(games)  # must not raise


# --- build-output regression tests ------------------------------------------
# Not in the brief's Step 1-6 list, but team_style.parquet is a produced artifact
# that Task 7 and later phases consume directly (same rationale Task 5 used for
# adding games.parquet tests beyond its brief). Skipped if the parquet hasn't
# been built yet, so the suite stays green on a fresh clone before `make data`.
from data import config  # noqa: E402

REQUIRED_TEAM_STYLE_COLUMNS = {
    "game_id", "team_id", "opponent_team_id", "competition_name", "season_name",
    "possession_share", "field_tilt", "ppda", "block_height",
    "passes", "final_third_passes", "def_actions",
}

pytestmark_built = pytest.mark.skipif(
    not config.TEAM_STYLE_PARQUET.exists(),
    reason="team_style parquet not built yet (run: .venv/bin/python models/build_team_style.py)",
)


@pytest.fixture(scope="module")
def team_style():
    return pd.read_parquet(config.TEAM_STYLE_PARQUET)


@pytest.fixture(scope="module")
def games():
    return pd.read_parquet(config.GAMES_PARQUET)


@pytestmark_built
def test_built_schema_has_required_columns(team_style):
    assert REQUIRED_TEAM_STYLE_COLUMNS.issubset(set(team_style.columns))


@pytestmark_built
def test_built_row_count_is_two_per_game(team_style, games):
    assert len(team_style) == 2 * games["game_id"].nunique()


@pytestmark_built
def test_built_no_duplicate_team_game_rows(team_style):
    assert not team_style.duplicated(subset=["game_id", "team_id"]).any()


@pytestmark_built
def test_built_possession_share_and_field_tilt_sum_to_one_per_game(team_style):
    # Each is a share of a quantity split between exactly two teams, so the two
    # rows for a game must sum to 1.0 -- a real invariant, not just a fixture check.
    poss_sums = team_style.groupby("game_id")["possession_share"].sum()
    tilt_sums = team_style.groupby("game_id")["field_tilt"].sum()
    assert poss_sums.sub(1.0).abs().lt(1e-9).all()
    assert tilt_sums.sub(1.0).abs().lt(1e-9).all()


@pytestmark_built
def test_built_share_columns_are_bounded_unit_interval(team_style):
    assert team_style["possession_share"].between(0, 1).all()
    assert team_style["field_tilt"].between(0, 1).all()


@pytestmark_built
def test_built_block_height_is_within_pitch_bounds(team_style):
    finite = team_style["block_height"].dropna()
    assert len(finite) > 0
    assert finite.between(0, 105).all()
