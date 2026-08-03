"""Per-action value store tests."""
import numpy as np
import pandas as pd
import pytest

from data import config

requires_values = pytest.mark.skipif(
    not config.ACTION_VALUES_PARQUET.exists(),
    reason="needs data/processed/action_values.parquet (run `python models/score_actions.py`)",
)


@pytest.fixture(scope="module")
def values():
    return pd.read_parquet(config.ACTION_VALUES_PARQUET)


@requires_values
def test_covers_every_action_exactly_once(values):
    """One value row per SPADL action, no more and no fewer.

    Checked AGAINST the action store rather than against a remembered count.
    The literal 5,570,633 here was a snapshot of the pre-expansion corpus, so
    it broke the moment the corpus changed while saying nothing about whether
    scoring had actually covered it.
    """
    import pandas as pd

    from data import config

    actions = pd.read_parquet(
        config.SPADL_PARQUET, columns=["provider", "game_id", "action_id"]
    )
    assert len(values) == len(actions), (
        f"{len(values):,} scored rows vs {len(actions):,} actions in the store"
    )
    assert not values.duplicated(["provider", "game_id", "action_id"]).any()
    assert values.groupby("provider").size().to_dict() == (
        actions.groupby("provider").size().to_dict()
    )


@requires_values
def test_vaep_value_is_the_sum_of_its_components(values):
    sample = values.sample(200_000, random_state=0)
    np.testing.assert_allclose(
        sample["vaep_value"].to_numpy(),
        (sample["offensive_value"] + sample["defensive_value"]).to_numpy(),
        atol=1e-5,
    )


@requires_values
def test_probabilities_are_probabilities(values):
    for column in ("p_scores", "p_concedes"):
        assert values[column].between(0, 1).all()
        assert values[column].notna().all()


@requires_values
def test_vaep_columns_are_finite_everywhere(values):
    for column in ["offensive_value", "defensive_value", "vaep_value"]:
        assert np.isfinite(values[column]).all(), column


@requires_values
def test_xt_is_populated_exactly_for_successful_move_actions(values):
    """xT only values ball progression that retains possession; everything else
    is NaN by design, and downstream code must not treat that as a bug."""
    move = values["type_name"].isin(["pass", "cross", "dribble"])
    successful = values["result_name"] == "success"
    assert values.loc[move & successful, "xt_value"].notna().all()
    assert values.loc[~(move & successful), "xt_value"].isna().all()


@requires_values
def test_goals_are_the_most_valuable_actions(values):
    """Sanity on the value scale: a scored goal should be worth far more than the
    average action, in both providers."""
    for provider, group in values.groupby("provider"):
        goals = group["type_name"].str.contains("shot") & (group["result_name"] == "success")
        assert group.loc[goals, "vaep_value"].mean() > 10 * group["vaep_value"].mean()
        assert group.loc[goals, "offensive_value"].mean() > 0.5


@requires_values
def test_per_game_value_totals_are_on_the_scale_of_goals(values):
    """Summed over a match, VAEP telescopes toward the goals actually scored -
    each goal contributes about 1.0 of scoring probability across the actions
    that built it. StatsBomb averages 2.55 goals/game, so a per-game total in
    single digits is the expected scale.

    Deliberately a wide band: this catches sign errors and runaway values, not
    modelling nuance. Print the distribution before touching the bound.
    """
    per_game = values.groupby(["provider", "game_id"])["vaep_value"].sum()
    print(f"\nper-game VAEP totals:\n{per_game.describe()}")
    assert np.isfinite(per_game).all()
    assert 0 < per_game.median() < 10, per_game.describe()
