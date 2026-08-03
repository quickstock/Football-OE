"""Player-match progression table tests."""
import numpy as np
import pandas as pd
import pytest

from data import config
from models import build_progression

requires_inputs = pytest.mark.skipif(
    not (config.ACTION_VALUES_PARQUET.exists() and config.PLAYER_BASE_PARQUET.exists() and config.SPADL_PARQUET.exists()),
    reason="needs action_values + player_match_base + spadl_actions (run `make data && make backbone`)",
)
requires_output = pytest.mark.skipif(
    not config.PROGRESSION_PARQUET.exists(),
    reason="needs player_match_progression.parquet (run `python models/build_progression.py`)",
)


def test_zone_index_covers_the_pitch_exactly_once():
    """12 zones, every pitch point in exactly one, corners included."""
    # Dense grid to ensure all zone combinations are covered
    xs = np.linspace(0.0, 104.999, 20)
    ys = np.linspace(0.0, 67.999, 15)
    grid = pd.DataFrame(
        [(x, y) for x in xs for y in ys], columns=["start_x", "start_y"]
    )
    zones = build_progression.zone_index(grid)
    assert zones.min() >= 0
    assert zones.max() <= config.ZONE_X_BANDS * config.ZONE_Y_LANES - 1
    assert zones.notna().all()
    # Assert all 12 zones are represented in the partition
    assert set(zones.unique()) == set(range(config.ZONE_X_BANDS * config.ZONE_Y_LANES))


def test_zone_index_is_stable_at_the_far_touchline_and_goal_line():
    """Exact boundary values must not spill into a 13th zone."""
    edge = pd.DataFrame({"start_x": [105.0], "start_y": [68.0]})
    assert int(build_progression.zone_index(edge).iloc[0]) == (
        config.ZONE_X_BANDS * config.ZONE_Y_LANES - 1
    )


@requires_output
def test_one_row_per_player_match_matching_the_player_base():
    """P8: 43,044 player-match rows, of which 139 have no actions at all."""
    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    base = pd.read_parquet(config.PLAYER_BASE_PARQUET)
    assert len(out) == len(base)
    assert not out.duplicated(["game_id", "player_id"]).any()
    merged = out.merge(base[["game_id", "player_id"]], on=["game_id", "player_id"])
    assert len(merged) == len(base)


@requires_output
def test_players_with_no_actions_are_zero_not_null():
    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    idle = out[out["touches"] == 0]
    assert len(idle) > 0, "expected some player-matches with no actions"
    for column in ["prog_value", "prog_count", "final_third_count", "box_entry_count"]:
        assert (idle[column] == 0).all(), column
    zone_columns = [c for c in out.columns if c.startswith("zone_")]
    assert out[zone_columns].notna().all().all()
    assert out[["state_leading", "state_level", "state_trailing"]].notna().all().all()


@requires_output
def test_share_columns_sum_to_one_where_the_player_acted():
    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    active = out[out["touches"] > 0]
    zone_columns = sorted(c for c in out.columns if c.startswith("zone_"))
    np.testing.assert_allclose(active[zone_columns].sum(axis=1).to_numpy(), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        active[["state_leading", "state_level", "state_trailing"]].sum(axis=1).to_numpy(),
        1.0, atol=1e-6,
    )


@requires_output
def test_progression_value_matches_a_direct_recompute_for_sampled_games():
    """The aggregate must equal the definition applied to raw actions."""
    from models import progression

    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    game_ids = sorted(out["game_id"].unique())[:3]
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["game_id", "action_id", "player_id", "type_name", "result_name", "vaep_value"],
        filters=[("game_id", "in", game_ids)],
    )
    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "start_y", "end_x", "end_y"],
        filters=[("game_id", "in", game_ids)],
    )
    joined = actions.merge(spadl, on=["game_id", "action_id"], validate="one_to_one")
    joined["pv"] = progression.progression_value(joined)
    expected = joined.groupby(["game_id", "player_id"])["pv"].sum()
    got = out[out["game_id"].isin(game_ids)].set_index(["game_id", "player_id"])["prog_value"]
    shared = expected.index.intersection(got.index)
    assert len(shared) > 50
    np.testing.assert_allclose(
        got.loc[shared].to_numpy(), expected.loc[shared].to_numpy(), atol=1e-5
    )


@requires_output
def test_opponent_style_is_the_other_team_not_the_same_team():
    """A self-join bug here would make every opponent feature a duplicate of the
    team's own, and the model would look fine while learning nothing."""
    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    sample = out.dropna(subset=["own_possession_share", "opp_possession_share"]).head(20000)
    assert (sample["team_id"] != sample["opponent_team_id"]).all()
    # possession shares of the two sides of one match sum to ~1
    np.testing.assert_allclose(
        (sample["own_possession_share"] + sample["opp_possession_share"]).to_numpy(),
        1.0, atol=0.02,
    )


@requires_inputs
def test_progression_definition_still_selects_the_measured_corpus_share():
    """Pins the corpus-level consequence of the definition, which the fixture
    tests in tests/test_progression.py cannot see.

    Pinned as a SHARE and a type MIX, not as absolute counts. Every downstream
    threshold in this phase was derived against this selection, so a definition
    change that moves it must be a deliberate, visible decision -- but the
    counts themselves scale with the corpus and say nothing about the
    definition.

    Measured 2026-07-30 on 3,106,541 StatsBomb actions: 714,951 progressive
    (23.0144%), mix pass 63.95% / dribble 35.53% / cross 0.51%.
    Re-measured 2026-08-02 on 3,882,595 (the men's pool, +25% actions across six
    tournaments and the ISL): 891,592 progressive (22.9638%), mix 64.13% /
    35.35% / 0.52%. The definition selects the same slice of a materially
    different corpus, which is the result this test exists to protect.
    """
    from models import progression

    actions = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["provider", "type_name", "result_name", "start_x", "end_x"],
        filters=[("provider", "==", "statsbomb")],
    )
    flags = progression.is_progressive(actions)
    n = int(flags.sum())
    by_type = actions.loc[flags, "type_name"].value_counts().to_dict()
    print(f"\nprogressive actions: {n:,} of {len(actions):,} ({n/len(actions):.4%})")
    print(f"by type: {by_type}")
    share = n / len(actions)
    assert abs(share - 0.2301) < 0.005, f"progressive share {share:.4%} moved"
    mix = {k: v / n for k, v in by_type.items()}
    assert set(mix) == {"pass", "dribble", "cross"}, mix
    for kind, reference in (("pass", 0.6395), ("dribble", 0.3553), ("cross", 0.0051)):
        assert abs(mix[kind] - reference) < 0.01, f"{kind} mix {mix[kind]:.4%} moved"


@requires_output
def test_position_group_progression_ordering_matches_football(capsys):
    """P3: measured means per 90 — W .2218 > CM .1900 > CF .1483 > FB .1444 >
    CB .0950 > GK .0618. Assert the ordering that matters, not the exact values."""
    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    played = out[out["minutes"] > 0].copy()
    played["p90"] = played["prog_value"] / played["minutes"] * 90
    means = played.groupby("position_group")["p90"].mean()
    print(f"\nprogression per 90 by position group:\n{means.round(4).to_string()}")
    assert means["W"] > means["CB"] > means["GK"]
    assert means["CM"] > means["CB"]


@requires_output
def test_output_has_exactly_the_specified_columns():
    """A missing column would otherwise pass every other test in this file: the
    share-sum check still sums to 1 over the surviving shares, and the row-count
    check is unaffected. Task 5 selects features by name from this contract.

    Enforces the 40-column contract exposed as build_progression.OUTPUT_COLUMNS."""
    out = pd.read_parquet(config.PROGRESSION_PARQUET)
    assert list(out.columns) == build_progression.OUTPUT_COLUMNS
    assert len(out.columns) == 40
