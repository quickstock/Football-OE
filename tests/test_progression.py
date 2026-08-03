"""Progression definitions, tested on hand-built fixtures.

These definitions are the whole basis of Layer 2, so they are executable rather
than prose: if the definition changes, these tests change with it deliberately.
"""
import numpy as np
import pandas as pd
import pytest

from models import progression


def _actions(rows) -> pd.DataFrame:
    """rows: (type_name, result_name, start_x, end_x, start_y, end_y)."""
    return pd.DataFrame(
        rows, columns=["type_name", "result_name", "start_x", "end_x", "start_y", "end_y"]
    )


def test_field_dimensions_match_socceraction_config():
    """Verify FIELD_LENGTH and FIELD_WIDTH as module literals equal socceraction."""
    from socceraction.spadl import config as spadlconfig

    assert progression.FIELD_LENGTH == spadlconfig.field_length
    assert progression.FIELD_WIDTH == spadlconfig.field_width


def test_pitch_geometry_constants_match_the_real_dimensions():
    """These constants are only loosely bracketed by the behavioural fixtures
    above: FINAL_THIRD_X anywhere in (60, 75] and PENALTY_AREA_X anywhere in
    (80, 95] would pass them, while shifting box entries by -37%. Pin the values.

    A pitch is 105 x 68 m; the final third begins at two thirds of the length;
    a penalty area is 16.5 m deep and 40.32 m wide, centred on the goal.
    """
    assert progression.FINAL_THIRD_X == pytest.approx(70.0)
    assert progression.PENALTY_AREA_X == pytest.approx(88.5)
    assert progression.PENALTY_AREA_Y_MIN == pytest.approx(13.84)
    assert progression.PENALTY_AREA_Y_MAX == pytest.approx(54.16)
    # 40.32 m wide and centred on the pitch's midline
    assert (progression.PENALTY_AREA_Y_MAX - progression.PENALTY_AREA_Y_MIN) == pytest.approx(40.32)
    assert (progression.PENALTY_AREA_Y_MAX + progression.PENALTY_AREA_Y_MIN) / 2 == pytest.approx(34.0)
    assert progression.MIN_FORWARD_METRES == pytest.approx(5.0)


def test_forward_pass_beyond_the_threshold_is_progressive():
    actions = _actions([("pass", "success", 40.0, 60.0, 34.0, 34.0)])
    assert progression.is_progressive(actions).tolist() == [True]


def test_forward_pass_below_the_threshold_is_not():
    actions = _actions([("pass", "success", 40.0, 44.0, 34.0, 34.0)])
    assert progression.is_progressive(actions).tolist() == [False]


def test_backward_and_square_passes_are_not_progressive():
    actions = _actions([
        ("pass", "success", 60.0, 40.0, 34.0, 34.0),
        ("pass", "success", 60.0, 60.0, 20.0, 48.0),
    ])
    assert progression.is_progressive(actions).tolist() == [False, False]


def test_failed_actions_are_never_progressive():
    """A pass that does not arrive progressed nothing."""
    actions = _actions([("pass", "fail", 40.0, 70.0, 34.0, 34.0)])
    assert progression.is_progressive(actions).tolist() == [False]


def test_dribbles_and_crosses_count_but_shots_do_not():
    actions = _actions([
        ("dribble", "success", 40.0, 60.0, 34.0, 34.0),
        ("cross", "success", 60.0, 90.0, 5.0, 34.0),
        ("shot", "success", 90.0, 105.0, 34.0, 34.0),
        ("clearance", "success", 10.0, 60.0, 34.0, 34.0),
    ])
    assert progression.is_progressive(actions).tolist() == [True, True, False, False]


def test_threshold_is_exclusive_at_exactly_five_metres():
    actions = _actions([
        ("pass", "success", 40.0, 45.0, 34.0, 34.0),
        ("pass", "success", 40.0, 45.001, 34.0, 34.0),
    ])
    assert progression.is_progressive(actions).tolist() == [False, True]


def test_reaches_final_third_requires_crossing_the_line():
    """Starting in the final third and staying there is not 'reaching' it."""
    actions = _actions([
        ("pass", "success", 60.0, 75.0, 34.0, 34.0),
        ("pass", "success", 75.0, 85.0, 34.0, 34.0),
        ("pass", "success", 40.0, 60.0, 34.0, 34.0),
    ])
    assert progression.reaches_final_third(actions).tolist() == [True, False, False]


def test_enters_penalty_area_requires_crossing_into_it():
    actions = _actions([
        ("pass", "success", 80.0, 95.0, 34.0, 34.0),
        ("pass", "success", 95.0, 100.0, 34.0, 34.0),
        ("pass", "success", 80.0, 95.0, 5.0, 5.0),
    ])
    assert progression.enters_penalty_area(actions).tolist() == [True, False, False]


def test_progression_value_is_zero_for_non_progressive_actions():
    actions = _actions([
        ("pass", "success", 40.0, 60.0, 34.0, 34.0),
        ("pass", "success", 60.0, 40.0, 34.0, 34.0),
    ])
    actions["vaep_value"] = [0.05, 0.09]
    np.testing.assert_allclose(
        progression.progression_value(actions).to_numpy(), [0.05, 0.0]
    )


def test_progression_value_preserves_negative_values():
    """A progressive action can lose value; PAOE must not clip that away."""
    actions = _actions([("pass", "success", 40.0, 60.0, 34.0, 34.0)])
    actions["vaep_value"] = [-0.02]
    np.testing.assert_allclose(progression.progression_value(actions).to_numpy(), [-0.02])


def test_progression_value_accepts_an_alternative_value_column():
    actions = _actions([("pass", "success", 40.0, 60.0, 34.0, 34.0)])
    actions["xt_value"] = [0.011]
    np.testing.assert_allclose(
        progression.progression_value(actions, value_column="xt_value").to_numpy(), [0.011]
    )
