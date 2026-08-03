"""DAOE expectation model tests: the guards that make DAOE possible to trust,
then metric floors on the trained artifacts.

Mirrors `tests/test_paoe_model.py`'s two-group structure: guards that need no
data (they are the whole point of this file -- they stop a player-identity
feature, a leaked target component, or an ungrouped fold from ever reaching
the model silently), then artifact floors set from the values actually
measured in `models/artifacts/daoe_metrics.json`
(`.venv/bin/python models/train_daoe.py`).

**Residual-mean floor is scale-free, not absolute (fix round 1).** An earlier
version of this file kept the Task 3 brief's literal `|residual mean| < 0.005`
by widening it to an unexamined absolute `0.05`. That was still an absolute
count-unit threshold, and DAOE's target (`def_actions`, mean 24.43, std
14.4691) is ~193x PAOE's (`prog_value`, mean 0.1267, std 0.1225) -- an
absolute bound tuned for one scale is either vacuous or impossible for the
other. The correct fix, applied here and mirrored in
`tests/test_paoe_model.py`, is to divide the pooled OOF residual mean by the
target's own standard deviation before comparing to a floor. In those units
the two layers are effectively identical -- DAOE's primary feature set
measures |residual mean| / target_std = 0.014356 / 14.4691 = 0.000992, PAOE
measures 0.000958 -- both against the same 0.005 floor, both with roughly 5x
headroom. See `test_out_of_fold_residual_mean_is_negligible_relative_to_target_scale`
below.
"""
import json

import numpy as np
import pandas as pd
import pytest

from data import config
from models import train_daoe

requires_defensive = pytest.mark.skipif(
    not config.DEFENSIVE_PARQUET.exists(),
    reason="needs data/processed/player_match_defensive.parquet (run `python models/build_defensive.py`)",
)
requires_metrics = pytest.mark.skipif(
    not config.DAOE_METRICS_JSON.exists(),
    reason="needs models/artifacts/daoe_metrics.json (run `python models/train_daoe.py`)",
)
requires_feature_names = pytest.mark.skipif(
    not config.DAOE_FEATURE_NAMES_JSON.exists(),
    reason="needs models/artifacts/daoe_feature_names.json (run `python models/train_daoe.py`)",
)
requires_booster = pytest.mark.skipif(
    not config.DAOE_MODEL.exists(),
    reason="needs the LightGBM booster (gitignored; run `python models/train_daoe.py`)",
)

ALL_FEATURE_SETS = ("primary", "no_competition")
ALL_FEATURE_LISTS = {
    "primary": train_daoe.PRIMARY_FEATURES,
    "no_competition": train_daoe.NO_COMPETITION_FEATURES,
}


# --- the guards: no data required, always run --------------------------------

def test_no_feature_is_derived_from_the_target():
    """`def_actions` is exactly the sum of the eight defensive-event type
    counts (`pressures` + `ball_recoveries` + `duels` + `clearances` +
    `blocks` + `fouls` + `dribbled_past` + `interceptions`);
    `counterpressures` is a subset of `pressures`; `def_mean_x` is computed
    from the same events. Any of these reaching the model would let it
    partially reconstruct its own target."""
    banned = {
        "def_actions", "pressures", "counterpressures", "ball_recoveries", "duels",
        "clearances", "blocks", "fouls", "dribbled_past", "interceptions", "def_mean_x",
    }
    assert banned == train_daoe.BANNED_TARGET_FEATURES
    for name, features in ALL_FEATURE_LISTS.items():
        assert not (set(features) & banned), name


def test_no_feature_encodes_player_identity():
    banned = {"player_id", "player_name", "team_id", "opponent_team_id", "game_id"}
    assert banned == train_daoe.BANNED_IDENTITY_FEATURES
    for name, features in ALL_FEATURE_LISTS.items():
        assert not (set(features) & banned), name


def test_touches_and_zone_shares_are_excluded_as_bad_controls():
    """Mirrors PAOE's published PRIMARY metric: touches and the 12 starting-
    zone shares are excluded not because they are target components, but
    because they are partly *caused by* the player's own quality (the
    bad-control problem Phase 3 measured and rejected) -- a different reason
    from the target-component guard above, so kept in its own constant and
    its own test."""
    assert train_daoe.EXCLUDED_BAD_CONTROLS == {"touches"} | set(train_daoe.ZONE_FEATURES)
    assert len(train_daoe.ZONE_FEATURES) == 12
    for name, features in ALL_FEATURE_LISTS.items():
        assert not (set(features) & train_daoe.EXCLUDED_BAD_CONTROLS), name


def test_group_folds_never_split_a_player():
    """Ungrouped folds leak a player's own tendency into their own baseline.
    Group sizes must be UNEQUAL -- with equal groups a plain ungrouped
    `KFold` produces whole-group folds and this test would pass even with
    the grouping removed (confirmed by hand on this exact construction:
    swapping `GroupKFold` for `KFold` in `group_folds` turns this test red
    on these unequal sizes, while leaving it untouched leaves every fold
    clean)."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), rng.integers(3, 40, 60))
    seen_val_rows = []
    for train_idx, val_idx in train_daoe.group_folds(groups, n_splits=5):
        assert not set(groups[train_idx]) & set(groups[val_idx])
        seen_val_rows.append(val_idx)
    covered = np.concatenate(seen_val_rows)
    assert sorted(covered.tolist()) == list(range(len(groups)))


def test_no_competition_is_primary_minus_competition_name():
    assert set(train_daoe.NO_COMPETITION_FEATURES) < set(train_daoe.PRIMARY_FEATURES)
    assert set(train_daoe.PRIMARY_FEATURES) - set(train_daoe.NO_COMPETITION_FEATURES) == {
        "competition_name"
    }


def test_position_vocab_matches_build_player_base():
    """Guards against the 24-position / 6-group vocabulary in this module
    silently drifting from the single source of truth in build_player_base.py
    (same reasoning as train_paoe.py's own cross-check)."""
    from models.build_player_base import POSITION_GROUPS

    assert train_daoe.POSITION_GROUP_MAP == POSITION_GROUPS
    assert set(train_daoe.POSITION_GROUP_VALUES) == set(POSITION_GROUPS.values())
    assert set(train_daoe.PRIMARY_POSITION_VALUES) == set(POSITION_GROUPS.keys())


def test_competition_vocab_matches_backbone_pool():
    """Guards against COMPETITION_VALUES drifting from config.STATSBOMB_TARGETS,
    the single source of truth for what this corpus covers."""
    expected = {target.competition_name for target in config.STATSBOMB_TARGETS}
    assert set(train_daoe.COMPETITION_VALUES) == expected
    # Derived from the config, not asserted as a literal: the count was 5 on the
    # Big-5-plus-Bundesliga corpus and is 9 now (11 competition-seasons, but the
    # World Cup and the Euros each appear twice). Hard-coding it just breaks on
    # every corpus change without checking anything the set equality above
    # doesn't already cover.
    assert len(train_daoe.COMPETITION_VALUES) == len(expected)


def _sample_frame(n: int = 20, *, drop_category: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    groups = list(train_daoe.POSITION_GROUP_VALUES)
    positions = list(train_daoe.PRIMARY_POSITION_VALUES)
    competitions = list(train_daoe.COMPETITION_VALUES)
    if drop_category is not None:
        positions = [p for p in positions if p != drop_category]
    return pd.DataFrame(
        {
            "position_group": rng.choice(groups, size=n),
            "primary_position": rng.choice(positions, size=n),
            "competition_name": rng.choice(competitions, size=n),
            "own_possession_share": rng.uniform(0.3, 0.7, n),
            "own_field_tilt": rng.uniform(0.3, 0.7, n),
            "own_ppda": rng.uniform(5, 20, n),
            "own_block_height": rng.uniform(30, 60, n),
            "opp_possession_share": rng.uniform(0.3, 0.7, n),
            "opp_field_tilt": rng.uniform(0.3, 0.7, n),
            "opp_ppda": rng.uniform(5, 20, n),
            "opp_block_height": rng.uniform(30, 60, n),
            "is_home": rng.choice([True, False], n),
            "is_starter": rng.choice([True, False], n),
            "state_leading": rng.uniform(0, 1, n),
            "state_level": rng.uniform(0, 1, n),
            "state_trailing": rng.uniform(0, 1, n),
            "minutes": rng.integers(0, 96, n),
        }
    )


@pytest.mark.parametrize("feature_set", ALL_FEATURE_SETS)
def test_build_design_matrix_columns_match_declared_feature_set(feature_set):
    frame = _sample_frame()
    design = train_daoe.build_design_matrix(frame, feature_set)
    assert len(design) == len(frame)
    expected_width = 0
    for feature in train_daoe.FEATURE_SETS[feature_set]:
        expected_width += len(train_daoe.CATEGORY_VOCAB.get(feature, [feature]))
    assert design.shape[1] == expected_width


def test_build_design_matrix_column_order_is_identical_for_a_frame_missing_a_position():
    """The one-hot column-order trap this whole function exists to avoid: a
    frame missing a category must still produce the same column layout as a
    frame that has it, or a booster trained on one would silently misalign
    scoring the other."""
    full = _sample_frame(n=30)
    missing_one_position = full.copy()
    dropped_category = train_daoe.PRIMARY_POSITION_VALUES[0]
    missing_one_position["primary_position"] = missing_one_position["primary_position"].replace(
        dropped_category, train_daoe.PRIMARY_POSITION_VALUES[1]
    )
    assert dropped_category not in missing_one_position["primary_position"].unique()

    design_full = train_daoe.build_design_matrix(full, "primary")
    design_missing = train_daoe.build_design_matrix(missing_one_position, "primary")

    assert design_full.columns.tolist() == design_missing.columns.tolist()

    missing_col = train_daoe._one_hot_name("primary_position", dropped_category)
    assert missing_col in design_missing.columns
    assert (design_missing[missing_col] == 0.0).all()


def test_build_design_matrix_column_order_is_identical_for_a_frame_missing_a_competition():
    """Same trap, for the new `competition_name` feature specifically: a
    frame that happens not to contain one of the five leagues (plausible for
    a small scoring batch) must still produce the full column layout."""
    full = _sample_frame(n=30)
    dropped_competition = train_daoe.COMPETITION_VALUES[0]
    missing = full.copy()
    missing["competition_name"] = missing["competition_name"].replace(
        dropped_competition, train_daoe.COMPETITION_VALUES[1]
    )
    assert dropped_competition not in missing["competition_name"].unique()

    design_full = train_daoe.build_design_matrix(full, "primary")
    design_missing = train_daoe.build_design_matrix(missing, "primary")
    assert design_full.columns.tolist() == design_missing.columns.tolist()

    missing_col = train_daoe._one_hot_name("competition_name", dropped_competition)
    assert missing_col in design_missing.columns
    assert (design_missing[missing_col] == 0.0).all()


def test_build_design_matrix_rejects_an_unknown_feature_set():
    with pytest.raises(ValueError):
        train_daoe.build_design_matrix(_sample_frame(), "nonexistent")


def test_build_design_matrix_raises_on_a_category_outside_the_vocabulary():
    frame = _sample_frame()
    frame.loc[0, "position_group"] = "GOALKEEPER_TYPO"
    with pytest.raises(ValueError, match="position_group"):
        train_daoe.build_design_matrix(frame, "primary")


def test_build_design_matrix_raises_on_an_unknown_competition_name():
    """The D8-fix-specific version of the same guard: a competition outside
    the trained Big-5 vocabulary (e.g. a cup competition, or a future season
    with a promoted/relegated naming quirk) must raise, not silently
    zero-fill the entire league block."""
    frame = _sample_frame()
    frame.loc[0, "competition_name"] = "Champions League"
    with pytest.raises(ValueError, match="competition_name"):
        train_daoe.build_design_matrix(frame, "primary")


def _sample_frame_with_banned_columns(n: int = 10) -> pd.DataFrame:
    """A frame that ALSO carries every banned column, so the design-matrix
    tests below prove the expansion path drops them, not merely that the
    raw feature LISTS don't name them."""
    frame = _sample_frame(n)
    frame["def_actions"] = 20
    frame["pressures"] = 10
    frame["counterpressures"] = 2
    frame["ball_recoveries"] = 3
    frame["duels"] = 2
    frame["clearances"] = 1
    frame["blocks"] = 1
    frame["fouls"] = 1
    frame["dribbled_past"] = 1
    frame["interceptions"] = 1
    frame["def_mean_x"] = 50.0
    frame["touches"] = 40
    for i in range(12):
        frame[f"zone_{i:02d}"] = 0.1
    frame["player_id"] = 1
    frame["player_name"] = "x"
    frame["team_id"] = 1
    frame["opponent_team_id"] = 2
    frame["game_id"] = 1
    return frame


@pytest.mark.parametrize("feature_set", ALL_FEATURE_SETS)
def test_build_design_matrix_never_emits_a_banned_column(feature_set):
    frame = _sample_frame_with_banned_columns()
    design = train_daoe.build_design_matrix(frame, feature_set)
    banned = (
        train_daoe.BANNED_TARGET_FEATURES
        | train_daoe.BANNED_IDENTITY_FEATURES
        | train_daoe.EXCLUDED_BAD_CONTROLS
    )
    assert not (set(design.columns) & banned)


# --- artifact-dependent floors ------------------------------------------------
# Floors set below the values actually measured from
# models/artifacts/daoe_metrics.json (`.venv/bin/python models/train_daoe.py`):
# no_competition OOF R^2 0.6807, primary OOF R^2 0.6823 -- both close to the
# Phase 4 probe's D7 reference (~0.68 without the competition feature).
# Deliberately loose, matching PAOE's stated philosophy: later refits must
# keep passing.

@requires_metrics
def test_metrics_artifact_records_both_feature_sets_and_folds():
    metrics = json.loads(config.DAOE_METRICS_JSON.read_text())
    for feature_set in ALL_FEATURE_SETS:
        assert feature_set in metrics
        assert len(metrics[feature_set]["folds"]) == config.DAOE_CV_SPLITS
        assert metrics[feature_set]["n_rows"] > 40_000


@requires_metrics
def test_primary_out_of_fold_r2_beats_the_floor():
    oof = json.loads(config.DAOE_METRICS_JSON.read_text())["primary"]["out_of_fold"]
    assert oof["r2"] > 0.50, oof


@requires_metrics
def test_no_competition_out_of_fold_r2_beats_the_floor():
    """The D8 ablation (ships nothing, kept only for the before/after
    comparison) should be roughly as strong as `primary` -- D7 measured the
    conditioning choice barely moves DAOE at all."""
    oof = json.loads(config.DAOE_METRICS_JSON.read_text())["no_competition"]["out_of_fold"]
    assert oof["r2"] > 0.50, oof


@requires_metrics
@requires_defensive
def test_out_of_fold_residual_mean_is_negligible_relative_to_target_scale():
    """Scale-free by construction (fix round 1). An absolute tolerance
    cannot be shared across layers: DAOE's target mean is 24.43 against
    PAOE's 0.1267, a ~193x difference, so the same absolute bound is either
    vacuous for one or impossible for the other -- exactly what happened
    when this file previously widened the Task 3 brief's literal 0.005 to an
    unexamined absolute 0.05. Normalised by the target's own standard
    deviation, the two layers are near-identical: DAOE's `primary` measures
    0.000992, PAOE measures 0.000958 (see `tests/test_paoe_model.py`) -- so
    one shared floor (0.005, the brief's original number, now correctly
    applied to a ratio instead of a raw count) works for both."""
    df = pd.read_parquet(config.DEFENSIVE_PARQUET, columns=[train_daoe.TARGET_COLUMN])
    target_std = float(df[train_daoe.TARGET_COLUMN].std())
    metrics = json.loads(config.DAOE_METRICS_JSON.read_text())
    for feature_set in ALL_FEATURE_SETS:
        residual_mean = metrics[feature_set]["out_of_fold"]["residual_mean"]
        ratio = abs(residual_mean) / target_std
        assert ratio < 0.005, (feature_set, residual_mean, target_std, ratio)


@requires_metrics
def test_per_competition_spread_shrinks_after_adding_competition_name():
    """The central purpose of this task (D8's fix). Measured: spread (in
    pooled-std units of the per-90 OOF residual) goes from 0.2409
    (no_competition) to 0.0553 (primary) -- a >4x reduction. If a future
    refit reverses this, that is exactly the stop condition the Task 3
    brief calls out: the cross-league difference would not be a simple
    offset, and cross-league DAOE comparison would need to be treated as
    unsupported rather than fixed."""
    metrics = json.loads(config.DAOE_METRICS_JSON.read_text())
    before = metrics["no_competition"]["per_competition_residual_per90"]
    after = metrics["primary"]["per_competition_residual_per90"]
    assert set(before["means"].keys()) == set(train_daoe.COMPETITION_VALUES)
    assert set(after["means"].keys()) == set(train_daoe.COMPETITION_VALUES)
    assert after["spread_sd"] < before["spread_sd"], (before, after)
    # Loose floor, well above the measured 0.0553, so a later refit keeps passing.
    assert after["spread_sd"] < 0.5, after


@requires_booster
@requires_feature_names
def test_booster_loads_and_reports_the_expected_feature_count():
    import lightgbm as lgb

    feature_names = json.loads(config.DAOE_FEATURE_NAMES_JSON.read_text())
    booster = lgb.Booster(model_file=str(config.DAOE_MODEL))
    assert booster.num_feature() == len(feature_names)


@requires_feature_names
def test_feature_names_column_order_matches_build_design_matrix():
    """The saved column list is what models/build_daoe.py reindexes new
    frames onto -- it must be the literal output of build_design_matrix, not
    a re-derivation that could silently diverge from it."""
    feature_names = json.loads(config.DAOE_FEATURE_NAMES_JSON.read_text())
    frame = _sample_frame()
    design = train_daoe.build_design_matrix(frame, "primary")
    assert design.columns.tolist() == feature_names


@requires_defensive
def test_defensive_parquet_has_the_target_and_banned_columns_present():
    """The banned-feature guards above only protect against a real
    temptation if the source table actually carries these columns -- checks
    the target column exists, is numeric, and every banned column is
    genuinely present in `player_match_defensive.parquet`."""
    df = pd.read_parquet(config.DEFENSIVE_PARQUET, columns=None)
    assert train_daoe.TARGET_COLUMN in df.columns
    assert train_daoe.BANNED_TARGET_FEATURES <= set(df.columns)
    assert train_daoe.EXCLUDED_BAD_CONTROLS <= set(df.columns)


@requires_defensive
def test_target_distribution_matches_the_phase4_probe():
    """Cross-check against D4/the Task 3 brief's measured reference
    (mean 24.43, std 14.47, skew 0.36) -- catches a silent upstream change
    to player_match_defensive.parquet's target column.

    Scoped to Big-5 league football, which is what the reference was measured on.
    The men's pool added 429 matches of tournament and ISL football averaging
    18.6-20.4 defensive actions per player-match against the Big-5's ~24, so the
    whole-corpus mean is 23.23 -- diluted, not changed. Big-5 alone is 24.376,
    and the residual 0.05 from 24.43 is the Bundesliga games leaving the pool.
    Comparing the whole corpus to a Big-5 reference would report an extraction
    regression that has not happened.
    """
    df = pd.read_parquet(
        config.DEFENSIVE_PARQUET,
        columns=[train_daoe.TARGET_COLUMN, "competition_name"],
    )
    df = df[df["competition_name"].isin(config.BACKBONE_TRAIN_COMPETITIONS)]
    target = df[train_daoe.TARGET_COLUMN]
    assert target.mean() == pytest.approx(24.43, abs=0.15)
    assert target.std() == pytest.approx(14.47, abs=0.05)
    assert target.skew() == pytest.approx(0.36, abs=0.02)
