"""What counts as ball progression, expressed as code rather than prose.

Layer 2 measures progression against expectation, so the definition of
"progression" is load-bearing and belongs in one tested place.

**Primary, value-based:** the possession-value gain of successful forward passes,
crosses and dribbles. This is the headline measure — it weights a line-breaking
pass into the box above a square ball in midfield, which a count cannot.

**Secondary, count-based:** conventional definitions (into the final third, into
the penalty area) reported alongside for comparability with public metrics, never
instead of the value measure.

Three deliberate choices worth knowing:

* **Failed actions never count.** A pass that does not arrive progressed nothing.
  The backbone already charges the turnover through `vaep_value`; counting the
  attempt as progression too would double-count intent as achievement.
* **Negative values are preserved.** A completed forward pass can still reduce
  the team's scoring probability, and clipping that to zero would make PAOE
  reward volume over judgement.
* **Take-ons are excluded.** SPADL records take-ons as coinciding with the dribble
  that carries the ball, so counting both would double-count one carry; empirically
  all 29,767 successful take-ons have zero x-gain, so the exclusion changes no
  count today.

Coordinates are in the acting-team frame (every action attacks +x), so "forward"
is unambiguously increasing `start_x` → `end_x`. See `models/backbone_frames.py`.
"""
from __future__ import annotations

import pandas as pd

FIELD_LENGTH: float = 105.0
FIELD_WIDTH: float = 68.0

PROGRESSIVE_TYPES: tuple[str, ...] = ("pass", "cross", "dribble")
MIN_FORWARD_METRES: float = 5.0
FINAL_THIRD_X: float = FIELD_LENGTH * 2 / 3          # 70.0
PENALTY_AREA_X: float = FIELD_LENGTH - 16.5          # 88.5
PENALTY_AREA_Y_MIN: float = (FIELD_WIDTH - 40.32) / 2  # 13.84
PENALTY_AREA_Y_MAX: float = FIELD_WIDTH - PENALTY_AREA_Y_MIN


def _completed_move(actions: pd.DataFrame) -> pd.Series:
    return actions["type_name"].isin(PROGRESSIVE_TYPES) & (
        actions["result_name"] == "success"
    )


def is_progressive(actions: pd.DataFrame) -> pd.Series:
    """Successful pass/cross/dribble gaining more than `MIN_FORWARD_METRES` in x."""
    gain = actions["end_x"] - actions["start_x"]
    return _completed_move(actions) & (gain > MIN_FORWARD_METRES)


def reaches_final_third(actions: pd.DataFrame) -> pd.Series:
    """Completed move that *crosses into* the final third from outside it."""
    return (
        _completed_move(actions)
        & (actions["start_x"] < FINAL_THIRD_X)
        & (actions["end_x"] >= FINAL_THIRD_X)
    )


def enters_penalty_area(actions: pd.DataFrame) -> pd.Series:
    """Completed move that *crosses into* the opposition penalty area."""
    inside_before = (
        (actions["start_x"] >= PENALTY_AREA_X)
        & actions["start_y"].between(PENALTY_AREA_Y_MIN, PENALTY_AREA_Y_MAX)
    )
    inside_after = (
        (actions["end_x"] >= PENALTY_AREA_X)
        & actions["end_y"].between(PENALTY_AREA_Y_MIN, PENALTY_AREA_Y_MAX)
    )
    return _completed_move(actions) & ~inside_before & inside_after


def progression_value(
    actions: pd.DataFrame, value_column: str = "vaep_value"
) -> pd.Series:
    """The action's possession value where progressive, 0 elsewhere."""
    return actions[value_column].where(is_progressive(actions), 0.0)
