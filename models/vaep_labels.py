"""VAEP labels: did the team in possession score / concede within the next N actions?

This mirrors `socceraction.vaep.labels` exactly, with one deliberate fix.

**The fix.** Upstream detects own goals as
`type_name.str.contains("shot") & result_id == owngoal`. Both of our providers
encode own goals as **`bad_touch` + `owngoal`** (134 StatsBomb, 168 Wyscout), so
that branch is dead code on this corpus and 134 of 4,093 StatsBomb goals — 3.3%,
and exactly the gap between our PL 15/16 shot-goal total of 988 and the real
1,026 — never get labelled. We detect own goals by `result_name == "owngoal"` on
any action type. `tests/test_vaep_features.py` proves our implementation is
identical to upstream on data containing no own goals, so the only divergence is
the documented one.

**Contract.** Call per game, on actions sorted by `action_id` with a clean
`RangeIndex` (see `backbone_frames.load_game_actions`). The shift-based
implementation is positional; a multi-game frame leaks labels across boundaries.
"""
from __future__ import annotations

import pandas as pd

GOAL_TYPES = ("shot", "shot_freekick", "shot_penalty")


def _goal_flags(actions: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(goal, owngoal) boolean masks, aligned to `actions`."""
    goal = actions["type_name"].isin(GOAL_TYPES) & (actions["result_name"] == "success")
    owngoal = actions["result_name"] == "owngoal"
    return goal.rename("goal"), owngoal.rename("owngoal")


def _shifted(column: pd.Series, offset: int) -> pd.Series:
    """`column` shifted `offset` rows earlier, with the tail held at the last value.

    Matches upstream's boundary handling, which pads the final `offset` rows with
    the game's last observed value rather than NaN.
    """
    out = column.shift(-offset)
    if offset:
        out.iloc[-offset:] = column.iloc[-1]
    return out


def _label(actions: pd.DataFrame, nr_actions: int, *, conceding: bool) -> pd.Series:
    if not isinstance(actions.index, pd.RangeIndex) or actions.index[0] != 0:
        raise ValueError(
            "labels require a single game on a clean RangeIndex; "
            "use backbone_frames.load_game_actions()"
        )
    if actions["game_id"].nunique() != 1:
        raise ValueError(
            "labels must be computed one game at a time — a multi-game frame leaks "
            "labels across the boundary via the positional shift. Use "
            "backbone_frames.load_game_actions()."
        )
    goal, owngoal = _goal_flags(actions)
    team = actions["team_id"]

    # A conceding label starts from "an own goal by me", a scoring label from "a
    # goal by me"; both then walk the horizon looking for the mirrored event.
    result = owngoal.copy() if conceding else goal.copy()
    for offset in range(1, nr_actions):
        same_team = _shifted(team, offset) == team
        future_goal = _shifted(goal, offset)
        future_owngoal = _shifted(owngoal, offset)
        if conceding:
            result = result | (future_goal & ~same_team) | (future_owngoal & same_team)
        else:
            result = result | (future_goal & same_team) | (future_owngoal & ~same_team)
    name = "concedes" if conceding else "scores"
    return result.astype(bool).rename(name)


def scores(actions: pd.DataFrame, nr_actions: int = 10) -> pd.Series:
    """True where the team possessing the ball scores within `nr_actions`."""
    return _label(actions, nr_actions, conceding=False)


def concedes(actions: pd.DataFrame, nr_actions: int = 10) -> pd.Series:
    """True where the team possessing the ball concedes within `nr_actions`."""
    return _label(actions, nr_actions, conceding=True)
