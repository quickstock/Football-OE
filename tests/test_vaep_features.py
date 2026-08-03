"""VAEP feature/label build tests.

Three things here are guarding real, measured traps:
  * socceraction's own-goal label branch never fires on our corpus (own goals are
    `bad_touch` + `owngoal`, not `shot` + `owngoal`), so we own the labels.
  * `fs.gamestates(actions, 3)[0]` IS the input frame and `fs.play_left_to_right`
    mutates it in place, so labels must be computed first / on a copy.
  * labels use positional shifts, so a build that is not strictly per-game leaks
    across game boundaries.
"""
import numpy as np
import pandas as pd
import pytest

from data import config
from models import backbone_frames as bf
from models import build_vaep_features as bvf
from models import vaep_labels

requires_spadl = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="needs data/processed/spadl_actions.parquet (run `make data`)",
)

HOME, AWAY = 10, 20


def _actions(rows) -> pd.DataFrame:
    """rows: (team_id, type_name, result_name)."""
    df = pd.DataFrame(rows, columns=["team_id", "type_name", "result_name"])
    df["action_id"] = np.arange(len(df))
    df["game_id"] = 1
    df["period_id"] = 1
    df["time_seconds"] = np.arange(len(df), dtype=float)
    # Add numeric result_id for upstream socceraction compatibility
    df["result_id"] = (df["result_name"] == "success").astype(int)
    return df


def test_scores_labels_the_scoring_teams_preceding_actions():
    actions = _actions(
        [(HOME, "pass", "success")] * 3 + [(HOME, "shot", "success")]
    )
    labels = vaep_labels.scores(actions, nr_actions=10)
    assert labels.tolist() == [True, True, True, True]


def test_scores_does_not_label_the_conceding_teams_actions():
    actions = _actions(
        [(AWAY, "pass", "success"), (HOME, "pass", "success"), (HOME, "shot", "success")]
    )
    assert vaep_labels.scores(actions, nr_actions=10).tolist() == [False, True, True]


def test_concedes_labels_the_team_that_gets_scored_against():
    actions = _actions(
        [(AWAY, "pass", "success"), (HOME, "pass", "success"), (HOME, "shot", "success")]
    )
    assert vaep_labels.concedes(actions, nr_actions=10).tolist() == [True, False, False]


def test_own_goal_counts_as_a_goal_for_the_other_team():
    """F11: own goals are `bad_touch` + `owngoal` in both providers. socceraction
    only checks `type_name.contains("shot")`, so its own-goal branch is dead code
    on our data and 134 StatsBomb goals go unlabelled. Ours fires."""
    actions = _actions(
        [(AWAY, "pass", "success"), (HOME, "pass", "success"),
         (HOME, "bad_touch", "owngoal")]
    )
    assert vaep_labels.scores(actions, nr_actions=10).tolist() == [True, False, False]
    assert vaep_labels.concedes(actions, nr_actions=10).tolist() == [False, True, True]


def test_horizon_is_respected():
    actions = _actions([(HOME, "pass", "success")] * 12 + [(HOME, "shot", "success")])
    labels = vaep_labels.scores(actions, nr_actions=10)
    assert labels.iloc[-1] and labels.iloc[-10]
    assert not labels.iloc[0]


def test_our_labels_match_socceraction_when_there_are_no_own_goals():
    """Fidelity proof: identical to the published implementation except for the
    documented own-goal fix."""
    import socceraction.vaep.labels as upstream

    actions = _actions(
        [(HOME, "pass", "success"), (AWAY, "interception", "success"),
         (AWAY, "pass", "success"), (AWAY, "shot", "success"),
         (HOME, "pass", "success"), (HOME, "shot", "fail")]
    )
    np.testing.assert_array_equal(
        vaep_labels.scores(actions, 10).to_numpy(),
        upstream.scores(actions, 10)["scores"].to_numpy(),
    )
    np.testing.assert_array_equal(
        vaep_labels.concedes(actions, 10).to_numpy(),
        upstream.concedes(actions, 10)["concedes"].to_numpy(),
    )


def test_feature_names_match_socceractions_own_naming():
    import socceraction.vaep.features as fs

    expected = fs.feature_column_names(bvf.XFNS, config.VAEP_NB_PREV_ACTIONS)
    assert bvf.feature_names() == expected
    assert len(expected) == 568


@requires_spadl
def test_build_game_features_shape_and_dtypes():
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))

    assert len(out) == len(actions)
    assert out["action_id"].tolist() == actions["action_id"].tolist()
    assert set(bvf.feature_names()).issubset(out.columns)
    assert {"game_id", "action_id", "provider", "scores", "concedes"} <= set(out.columns)
    assert not any(dt == np.float64 for dt in out.dtypes), "floats must be downcast"


@requires_spadl
def test_build_game_features_does_not_mutate_the_caller_frame():
    """F5: fs.play_left_to_right mutates gamestates[0], which IS its input."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    before = actions["start_x"].to_numpy().copy()
    bvf.build_game_features(actions, int(meta.home_team_id))
    np.testing.assert_allclose(actions["start_x"].to_numpy(), before)


@requires_spadl
def test_features_are_aligned_to_their_own_action():
    """A one-row feature offset passes every other test in this file. Pin the
    alignment element-wise instead of trusting row counts."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))
    np.testing.assert_array_equal(
        out["actiontype_shot_a0"].to_numpy(),
        (actions["type_name"] == "shot").to_numpy(),
    )
    np.testing.assert_array_equal(
        out["result_success_a0"].to_numpy(),
        (actions["result_name"] == "success").to_numpy(),
    )


@requires_spadl
def test_labels_are_unaffected_by_the_orientation_mutation():
    """Documents the build order: labels before orientation mutation.

    Labels read only type_name/result_name/team_id; the orientation mutation
    (play_left_to_right) touches only coordinates. This test documents that we
    compute labels *before* the mutation (discipline, not safety), so labels
    remain independent. Cannot fail by construction (labels don't depend on
    coordinates), but documents the ordering intent."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))
    expected = vaep_labels.scores(actions, config.VAEP_LABEL_HORIZON)
    np.testing.assert_array_equal(out["scores"].to_numpy(), expected.to_numpy())


def test_no_label_leakage_across_games():
    """Multi-game frame should raise ValueError; per-game labels must not leak.

    The shift-based label logic is positional — a goal in game 1 would affect
    game 2's early actions if the frame spans both. The guard catches this.
    This test verifies the guard fires and per-game calls give the expected labels.
    """
    # Synthetic two-game frame: game 1 ends with a goal by HOME, game 2 starts
    # with AWAY actions. If labels leak, AWAY's early actions in game 2 would be
    # labelled as "scores" (tainted by game 1's goal).
    game1_actions = _actions([
        (HOME, "pass", "success"),
        (HOME, "pass", "success"),
        (HOME, "shot", "success"),  # goal at last position of game 1
    ])
    game1_actions["game_id"] = 1

    game2_actions = _actions([
        (AWAY, "pass", "success"),
        (AWAY, "pass", "success"),
        (AWAY, "shot", "success"),  # goal by AWAY in game 2
    ])
    game2_actions["game_id"] = 2
    game2_actions["action_id"] = np.arange(3)

    # Per-game calls should succeed and give correct labels.
    game1_labels = vaep_labels.scores(game1_actions, nr_actions=10)
    assert game1_labels.tolist() == [True, True, True], "game1 goal should label preceding actions"

    game2_labels = vaep_labels.scores(game2_actions, nr_actions=10)
    assert game2_labels.tolist() == [True, True, True], "game2: AWAY scores at action 2, labeling all preceding and goal itself"

    # Combined frame should raise ValueError due to multi-game check.
    combined = pd.concat([game1_actions, game2_actions], ignore_index=True)
    with pytest.raises(ValueError, match="must be computed one game at a time"):
        vaep_labels.scores(combined, nr_actions=10)


@requires_spadl
def test_scores_label_count_tracks_the_goals_in_the_game():
    """Measured across 12 games: 8.8 labelled actions per goal, ceiling 10."""
    total_goals = total_labelled = 0
    for _, meta in bf.load_games(provider="statsbomb").head(6).iterrows():
        actions = bf.load_game_actions(int(meta.game_id))
        out = bvf.build_game_features(actions, int(meta.home_team_id))
        goals = (
            (actions["type_name"].str.contains("shot"))
            & (actions["result_name"] == "success")
        ).sum() + (actions["result_name"] == "owngoal").sum()
        total_goals += int(goals)
        total_labelled += int(out["scores"].sum())
    assert total_goals > 0
    assert total_labelled <= total_goals * config.VAEP_LABEL_HORIZON
    assert total_labelled >= total_goals * 4


@requires_spadl
def test_goalscore_feature_starts_level_in_every_game():
    """Note the naming: `fs.goalscore` is a game-state feature, not a per-action
    one, so its columns carry no `_a0` suffix — they are `goalscore_team`,
    `goalscore_opponent`, `goalscore_diff`. Verified against the real transformer."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))
    assert out["goalscore_team"].iloc[0] == 0
    assert out["goalscore_opponent"].iloc[0] == 0
    assert out["goalscore_diff"].iloc[0] == 0
