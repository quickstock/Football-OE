"""PAOE expectation model tests: the guards that make PAOE possible to trust,
then metric floors on the trained artifacts.

Two groups. The first group needs no data at all and is the whole point of
this file: it is what stops a player-identity feature, a leaked target
component, or an ungrouped fold from ever reaching the model silently. The
second group reads the trained artifacts (metrics JSON, feature-names JSON,
saved boosters) and asserts floors set below the measured reference values
from the pre-Task-5 prototype, recorded in
`.superpowers/sdd/2026-07-30-phase3-paoe/task-5-brief.md` and
`docs/superpowers/plans/2026-07-30-phase3-paoe.md`.
"""
import json

import numpy as np
import pandas as pd
import pytest

from data import config
from models import build_paoe, train_paoe

requires_progression = pytest.mark.skipif(
    not config.PROGRESSION_PARQUET.exists(),
    reason="needs data/processed/player_match_progression.parquet (run `python models/build_progression.py`)",
)
requires_metrics = pytest.mark.skipif(
    not config.PAOE_METRICS_JSON.exists(),
    reason="needs models/artifacts/paoe_metrics.json (run `python models/train_paoe.py`)",
)
requires_feature_names = pytest.mark.skipif(
    not config.PAOE_FEATURE_NAMES_JSON.exists(),
    reason="needs models/artifacts/paoe_feature_names.json (run `python models/train_paoe.py`)",
)
requires_boosters = pytest.mark.skipif(
    not (
        config.PAOE_MODEL_PRIMARY.exists()
        and config.PAOE_MODEL_OPPORTUNITY.exists()
        and config.PAOE_MODEL_CROSS_ERA.exists()
    ),
    reason="needs the LightGBM boosters (gitignored; run `python models/train_paoe.py`)",
)
requires_statsbomb_inputs = pytest.mark.skipif(
    not (config.PROGRESSION_PARQUET.exists() and config.PLAYER_BASE_PARQUET.exists()),
    reason="needs player_match_progression.parquet + player_match_base.parquet",
)
requires_wyscout_inputs = pytest.mark.skipif(
    not (
        config.ACTION_VALUES_PARQUET.exists()
        and config.SPADL_PARQUET.exists()
        and config.WYSCOUT_PLAYER_BASE_PARQUET.exists()
        and config.GAMES_PARQUET.exists()
        and config.TEAM_STYLE_PARQUET.exists()
        and (config.VAEP_FEATURES_DIR / "wyscout.parquet").exists()
    ),
    reason="needs action_values + spadl_actions + wyscout_player_match_base + games + "
    "team_style + vaep_features/wyscout.parquet",
)
requires_paoe_season = pytest.mark.skipif(
    not config.PAOE_SEASON_PARQUET.exists(),
    reason="needs data/processed/paoe_player_season.parquet (run `python models/build_paoe.py`)",
)

ALL_FEATURE_SETS = ("primary", "opportunity", "cross_era")
ALL_FEATURE_LISTS = {
    "primary": train_paoe.PRIMARY_FEATURES,
    "opportunity": train_paoe.OPPORTUNITY_FEATURES,
    "cross_era": train_paoe.CROSS_ERA_FEATURES,
}


# --- the guards: no data required, always run --------------------------------

def test_no_feature_is_derived_from_the_target():
    """The single most important guard in Layer 2. Progressive-action count
    correlates with the target at r=0.5174 (measured on the corpus), so
    including it -- or any other quantity computed from the progressive
    actions themselves -- would collapse PAOE into 'value per progressive
    action', a different metric."""
    banned = {
        "prog_value", "prog_count", "prog_value_xt",
        "final_third_count", "box_entry_count",
    }
    assert banned == train_paoe.BANNED_TARGET_FEATURES
    for name, features in ALL_FEATURE_LISTS.items():
        assert not (set(features) & banned), name


def test_no_feature_encodes_player_identity():
    banned = {"player_id", "player_name", "team_id", "opponent_team_id", "game_id"}
    assert banned == train_paoe.BANNED_IDENTITY_FEATURES
    for name, features in ALL_FEATURE_LISTS.items():
        assert not (set(features) & banned), name


def test_group_folds_never_split_a_player():
    """Ungrouped folds leak a player's own tendency into their own baseline.
    Group sizes must be UNEQUAL -- with equal groups a plain ungrouped
    `KFold` produces whole-group folds and this test would pass even with the
    grouping removed (confirmed by hand: swapping `GroupKFold` for `KFold` in
    `group_folds` turns this test red on these unequal sizes)."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), rng.integers(3, 40, 60))
    seen_val_rows = []
    for train_idx, val_idx in train_paoe.group_folds(groups, n_splits=5):
        assert not set(groups[train_idx]) & set(groups[val_idx])
        seen_val_rows.append(val_idx)
    covered = np.concatenate(seen_val_rows)
    assert sorted(covered.tolist()) == list(range(len(groups)))


def test_cross_era_excludes_primary_position_and_uses_coarse_role_not_position_group():
    """Fix round 1 (I1b): CROSS_ERA cannot use `position_group` at all, not
    just `primary_position` -- Wyscout's role_code vocabulary {GK,DF,MD,FW}
    shares no strings with StatsBomb's position_group {CB,CF,CM,FB,GK,W}
    except GK, so scoring Wyscout with a `position_group` feature would raise
    (or, before this fix, silently zero-fill) on every DF/MD/FW row.
    CROSS_ERA instead uses `coarse_role`, a 4-value vocabulary both providers
    can populate -- so it is no longer a strict subset of PRIMARY_FEATURES
    (coarse_role is a new, derived column).

    Phase 3 revisit: CROSS_ERA also excludes `competition_name`, added to
    PRIMARY/OPPORTUNITY but deliberately not here -- Wyscout 2017/18 is a
    different provider's competition set entirely, so a StatsBomb Big-5
    one-hot has no valid value to take on the corpus CROSS_ERA is scored
    against."""
    assert "primary_position" not in train_paoe.CROSS_ERA_FEATURES
    assert "position_group" not in train_paoe.CROSS_ERA_FEATURES
    assert "competition_name" not in train_paoe.CROSS_ERA_FEATURES
    assert "coarse_role" in train_paoe.CROSS_ERA_FEATURES
    assert "competition_name" in train_paoe.PRIMARY_FEATURES
    expected = (
        set(train_paoe.PRIMARY_FEATURES)
        - {"primary_position", "position_group", "competition_name"}
    ) | {"coarse_role"}
    assert set(train_paoe.CROSS_ERA_FEATURES) == expected


def test_coarse_role_map_covers_every_position_group_and_only_the_four_wyscout_codes():
    assert set(train_paoe.COARSE_ROLE_MAP.keys()) == set(train_paoe.POSITION_GROUP_VALUES)
    assert set(train_paoe.COARSE_ROLE_MAP.values()) == {"GK", "DF", "MD", "FW"}
    assert set(train_paoe.COARSE_ROLE_VALUES) == {"GK", "DF", "MD", "FW"}


def test_opportunity_is_a_strict_superset_of_primary():
    assert set(train_paoe.PRIMARY_FEATURES) < set(train_paoe.OPPORTUNITY_FEATURES)
    added = set(train_paoe.OPPORTUNITY_FEATURES) - set(train_paoe.PRIMARY_FEATURES)
    assert added == {"touches"} | set(train_paoe.ZONE_FEATURES)


def test_position_vocab_matches_build_player_base():
    """Guards against the 24-position / 6-group vocabulary in this module
    silently drifting from the single source of truth in build_player_base.py
    (same reasoning as models/progression.py's FIELD_LENGTH cross-check)."""
    from models.build_player_base import POSITION_GROUPS

    assert train_paoe.POSITION_GROUP_MAP == POSITION_GROUPS
    assert set(train_paoe.POSITION_GROUP_VALUES) == set(POSITION_GROUPS.values())
    assert set(train_paoe.PRIMARY_POSITION_VALUES) == set(POSITION_GROUPS.keys())


def _sample_frame(n: int = 20, *, drop_category: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    groups = list(train_paoe.POSITION_GROUP_VALUES)
    positions = list(train_paoe.PRIMARY_POSITION_VALUES)
    if drop_category is not None:
        positions = [p for p in positions if p != drop_category]
    return pd.DataFrame(
        {
            "position_group": rng.choice(groups, size=n),
            "primary_position": rng.choice(positions, size=n),
            "competition_name": rng.choice(list(train_paoe.COMPETITION_VALUES), size=n),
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
            "touches": rng.integers(0, 100, n),
            **{f"zone_{i:02d}": rng.uniform(0, 1, n) for i in range(12)},
        }
    )


@pytest.mark.parametrize("feature_set", ALL_FEATURE_SETS)
def test_build_design_matrix_columns_match_declared_feature_set(feature_set):
    frame = _sample_frame()
    design = train_paoe.build_design_matrix(frame, feature_set)
    assert len(design) == len(frame)
    # Every categorical expands to its full vocabulary width; every other
    # feature passes through as exactly one column.
    expected_width = 0
    for feature in train_paoe.FEATURE_SETS[feature_set]:
        expected_width += len(train_paoe.CATEGORY_VOCAB.get(feature, [feature]))
    assert design.shape[1] == expected_width


def test_build_design_matrix_column_order_is_identical_for_a_frame_missing_a_category():
    """The one-hot column-order trap this whole function exists to avoid:
    Task 6 scores Wyscout data, which has different categories present. If
    columns were built per-frame (e.g. via bare `pd.get_dummies`), a frame
    missing a category would silently misalign against the trained booster."""
    full = _sample_frame(n=30)
    missing_one_position = full.copy()
    dropped_category = train_paoe.PRIMARY_POSITION_VALUES[0]
    missing_one_position["primary_position"] = missing_one_position["primary_position"].replace(
        dropped_category, train_paoe.PRIMARY_POSITION_VALUES[1]
    )
    assert dropped_category not in missing_one_position["primary_position"].unique()

    design_full = train_paoe.build_design_matrix(full, "primary")
    design_missing = train_paoe.build_design_matrix(missing_one_position, "primary")

    assert design_full.columns.tolist() == design_missing.columns.tolist()

    missing_col = train_paoe._one_hot_name("primary_position", dropped_category)
    assert missing_col in design_missing.columns
    assert (design_missing[missing_col] == 0.0).all()


def test_build_design_matrix_rejects_an_unknown_feature_set():
    with pytest.raises(ValueError):
        train_paoe.build_design_matrix(_sample_frame(), "nonexistent")


def test_build_design_matrix_raises_on_a_category_outside_the_vocabulary():
    """Fix round 1 (I1a). Before this fix, a category outside CATEGORY_VOCAB
    silently produced an all-zero one-hot block instead of an error."""
    frame = _sample_frame()
    frame.loc[0, "position_group"] = "GOALKEEPER_TYPO"
    with pytest.raises(ValueError, match="position_group"):
        train_paoe.build_design_matrix(frame, "primary")


def test_build_design_matrix_raises_scoring_wyscout_shaped_position_group_against_primary():
    """Regression for the exact Task 6 blocker the review found: a frame
    carrying Wyscout's role_code values ('DF'/'MD'/'FW') in a `position_group`
    column, scored against PRIMARY (built from StatsBomb's position_group
    vocabulary {CB,CF,CM,FB,GK,W}), must raise rather than silently zero-fill
    every non-GK row's role block."""
    frame = _sample_frame()
    frame["position_group"] = "DF"
    with pytest.raises(ValueError, match="position_group"):
        train_paoe.build_design_matrix(frame, "primary")


def test_cross_era_design_matrix_derives_coarse_role_from_position_group():
    """Training time: player_match_progression.parquet has position_group,
    not coarse_role -- build_design_matrix must derive it via COARSE_ROLE_MAP."""
    frame = _sample_frame()
    design = train_paoe.build_design_matrix(frame, "cross_era")
    expected_width = sum(
        len(train_paoe.CATEGORY_VOCAB.get(f, [f])) for f in train_paoe.CROSS_ERA_FEATURES
    )
    assert design.shape[1] == expected_width
    assert any(col.startswith("coarse_role__") for col in design.columns)
    # Spot-check: every row whose position_group is GK/CB/FB/CM/W/CF lands in
    # exactly the coarse_role column COARSE_ROLE_MAP says it should.
    for position_group, coarse_role in train_paoe.COARSE_ROLE_MAP.items():
        subset = frame["position_group"] == position_group
        if not subset.any():
            continue
        column = train_paoe._one_hot_name("coarse_role", coarse_role)
        assert (design.loc[subset, column] == 1.0).all()


def test_cross_era_design_matrix_accepts_a_precomputed_coarse_role_column():
    """Task 6's Wyscout path: role_code renamed to coarse_role directly,
    with no position_group column present at all."""
    frame = _sample_frame().drop(columns=["position_group"])
    rng = np.random.default_rng(2)
    frame["coarse_role"] = rng.choice(list(train_paoe.COARSE_ROLE_VALUES), size=len(frame))
    design = train_paoe.build_design_matrix(frame, "cross_era")
    expected_width = sum(
        len(train_paoe.CATEGORY_VOCAB.get(f, [f])) for f in train_paoe.CROSS_ERA_FEATURES
    )
    assert design.shape[1] == expected_width


def test_coarse_role_series_raises_without_either_source_column():
    frame = _sample_frame().drop(columns=["position_group"])
    with pytest.raises(KeyError):
        train_paoe._coarse_role_series(frame)


def _sample_frame_with_banned_columns(n: int = 10) -> pd.DataFrame:
    """A frame that ALSO carries every banned column, so the design-matrix
    tests below prove the expansion path drops them, not merely that the
    raw feature LISTS don't name them (M2, fix round 1)."""
    frame = _sample_frame(n)
    frame["prog_value"] = 0.1
    frame["prog_value_xt"] = 0.05
    frame["prog_count"] = 3
    frame["final_third_count"] = 1
    frame["box_entry_count"] = 1
    frame["player_id"] = 1
    frame["player_name"] = "x"
    frame["team_id"] = 1
    frame["opponent_team_id"] = 2
    frame["game_id"] = 1
    return frame


@pytest.mark.parametrize("feature_set", ALL_FEATURE_SETS)
def test_build_design_matrix_never_emits_a_banned_column(feature_set):
    """M2 (fix round 1): the banned-feature guards above only check the raw
    FEATURE_SETS lists. This checks the actual expansion path -- the thing
    Task 6 consumes -- so a future change that starts reading a banned column
    inside build_design_matrix (even without adding it to a feature list)
    would still be caught."""
    frame = _sample_frame_with_banned_columns()
    design = train_paoe.build_design_matrix(frame, feature_set)
    banned = train_paoe.BANNED_TARGET_FEATURES | train_paoe.BANNED_IDENTITY_FEATURES
    assert not (set(design.columns) & banned)


# --- artifact-dependent floors ------------------------------------------------
# Floors set below the pre-Task-5 prototype's measured out-of-fold values
# (PRIMARY R^2 ~0.396, OPPORTUNITY R^2 ~0.538; residual mean +0.000189, always
# far under 0.005) per task-5-brief.md. Deliberately loose: later refits and
# the eventual Wyscout application must keep passing.

@requires_metrics
def test_metrics_artifact_records_all_three_feature_sets_and_folds():
    metrics = json.loads(config.PAOE_METRICS_JSON.read_text())
    for feature_set in ALL_FEATURE_SETS:
        assert feature_set in metrics
        assert len(metrics[feature_set]["folds"]) == config.PAOE_CV_SPLITS
        assert metrics[feature_set]["n_rows"] > 40_000


@requires_metrics
def test_primary_out_of_fold_r2_beats_the_floor():
    oof = json.loads(config.PAOE_METRICS_JSON.read_text())["primary"]["out_of_fold"]
    assert oof["r2"] > 0.25, oof


@requires_metrics
def test_opportunity_out_of_fold_r2_beats_the_floor():
    oof = json.loads(config.PAOE_METRICS_JSON.read_text())["opportunity"]["out_of_fold"]
    assert oof["r2"] > 0.40, oof


@requires_metrics
def test_cross_era_out_of_fold_r2_is_better_than_the_mean():
    """No prototype reference exists for this exact feature set (it is new in
    the Task 5 restructuring), so the floor is only "better than a model that
    always predicts the mean" -- a model this bad would be useless regardless
    of the missing reference point."""
    oof = json.loads(config.PAOE_METRICS_JSON.read_text())["cross_era"]["out_of_fold"]
    assert oof["r2"] > 0.20, oof


@requires_metrics
@requires_progression
def test_out_of_fold_residual_mean_is_negligible_relative_to_target_scale():
    """Scale-free by construction (DAOE fix round 1, applied back here so the
    two layers are judged identically). An absolute tolerance cannot be
    shared across layers: DAOE's target mean is 24.43 against PAOE's 0.1267,
    a ~193x difference, so a bound tuned for one scale is either vacuous or
    impossible for the other -- this file's previous flat `< 0.005` on the
    raw residual mean happened to be well-calibrated for PAOE only by
    coincidence of scale, not because it measures the right thing. Normalised
    by the target's own standard deviation, PAOE's `primary` measures
    0.001306 (Phase 3 revisit: up from 0.000958 pre-`competition_name`, still
    well clear of the floor) against DAOE's `primary` at 0.000992 (see
    `tests/test_daoe_model.py`) -- one shared 0.005 floor works for both, with
    roughly 3.8x headroom on PAOE's measured value."""
    df = pd.read_parquet(config.PROGRESSION_PARQUET, columns=[train_paoe.TARGET_COLUMN])
    target_std = float(df[train_paoe.TARGET_COLUMN].std())
    metrics = json.loads(config.PAOE_METRICS_JSON.read_text())
    for feature_set in ALL_FEATURE_SETS:
        residual_mean = metrics[feature_set]["out_of_fold"]["residual_mean"]
        ratio = abs(residual_mean) / target_std
        assert ratio < 0.005, (feature_set, residual_mean, target_std, ratio)


@requires_boosters
@requires_feature_names
def test_boosters_load_and_report_the_expected_feature_count():
    import lightgbm as lgb

    feature_names = json.loads(config.PAOE_FEATURE_NAMES_JSON.read_text())
    paths = {
        "primary": config.PAOE_MODEL_PRIMARY,
        "opportunity": config.PAOE_MODEL_OPPORTUNITY,
        "cross_era": config.PAOE_MODEL_CROSS_ERA,
    }
    for feature_set, path in paths.items():
        booster = lgb.Booster(model_file=str(path))
        assert booster.num_feature() == len(feature_names[feature_set]), feature_set


@requires_feature_names
def test_feature_names_column_order_matches_build_design_matrix():
    """The saved column list is what Task 6 reindexes new frames onto -- it
    must be the literal output of build_design_matrix, not a re-derivation
    that could silently diverge from it."""
    feature_names = json.loads(config.PAOE_FEATURE_NAMES_JSON.read_text())
    frame = _sample_frame()
    for feature_set in ALL_FEATURE_SETS:
        design = train_paoe.build_design_matrix(frame, feature_set)
        assert design.columns.tolist() == feature_names[feature_set], feature_set


@requires_progression
def test_progression_parquet_has_the_target_and_banned_columns_present():
    """M1 (fix round 1): renamed from
    test_target_is_not_reconstructable_from_a_perfectly_correlated_proxy,
    which didn't test that -- it only checks the target column exists, is
    numeric, and the banned columns are genuinely present in the source
    table (so the guards above are protecting against a real temptation, not
    a column that was never there to begin with)."""
    df = pd.read_parquet(config.PROGRESSION_PARQUET, columns=None)
    assert train_paoe.TARGET_COLUMN in df.columns
    assert train_paoe.BANNED_TARGET_FEATURES <= set(df.columns)


# --- Task 6: player-season PAOE (models/build_paoe.py) -----------------------
#
# `paoe_player_season.parquet` is the actual published metric. The fixtures
# below build it once per module (boosters + both providers' scored match
# frames) so the tests exercise the SAME functions `build_paoe.main()` calls,
# not a re-derivation of them.

# Floors, not a snapshot. The pre-expansion counts were exactly
# {"statsbomb": 1388, "wyscout": 1663}; both moved for real reasons -- StatsBomb
# gained rows because the grain is now per competition-season and the corpus has
# more of them, Wyscout lost two club-league games to the orientation
# quarantine. The invariants worth asserting are below; these only stop a
# collapsed or empty build from satisfying them.
MIN_QUALIFYING_COUNTS = {"statsbomb": 1300, "wyscout": 1600}


@pytest.fixture(scope="module")
def boosters():
    return build_paoe.load_boosters()


@pytest.fixture(scope="module")
def statsbomb_scored(boosters):
    df = pd.read_parquet(config.PROGRESSION_PARQUET)
    names = pd.read_parquet(
        config.PLAYER_BASE_PARQUET, columns=["game_id", "player_id", "player_name"]
    )
    df = df.merge(names, on=["game_id", "player_id"], how="left", validate="one_to_one")
    return build_paoe.add_statsbomb_scores(df, boosters)


@pytest.fixture(scope="module")
def wyscout_progression():
    return build_paoe.build_wyscout_progression()


@pytest.fixture(scope="module")
def wyscout_scored(wyscout_progression, boosters):
    return build_paoe.add_wyscout_scores(wyscout_progression, boosters)


@requires_wyscout_inputs
def test_penalty_exclusion_from_wyscout_progression_is_a_noop():
    """Phase 2 finding: vaep.formula debits Wyscout penalties ~half a goal via
    the fixed shot_penalty prior. progression.PROGRESSIVE_TYPES never
    includes shot_penalty, so this must already be a no-op for the
    progression target -- verified here on the real Wyscout action set
    (658 shot_penalty rows), not assumed from reading the type list."""
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["game_id", "action_id", "player_id", "type_name", "result_name", "vaep_value"],
        filters=[("provider", "==", "wyscout")],
    )
    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "start_y", "end_x", "end_y"],
        filters=[("provider", "==", "wyscout")],
    )
    actions = actions.merge(spadl, on=["game_id", "action_id"], validate="one_to_one")

    check = build_paoe.verify_penalty_exclusion_is_noop(actions)
    assert check["n_penalty_actions"] > 0, "expected some shot_penalty rows in the Wyscout corpus"
    assert check["is_noop"], check


@requires_boosters
@requires_wyscout_inputs
def test_wyscout_position_group_scored_against_primary_raises_for_a_genuine_vocabulary_mismatch(
    wyscout_progression,
):
    """The exact Task 6 blocker the Task 5 review found, reproduced on the
    real Wyscout frame (not `_sample_frame()`): position_group carries
    Wyscout's role_code values (DF/MD/FW, plus GK), none of which except GK
    belong to PRIMARY's StatsBomb-only vocabulary. Must raise -- and the
    message must name position_group, not some other, less meaningful
    failure (e.g. a bare KeyError for the primary_position column Wyscout
    doesn't have, which position_group's vocabulary check pre-empts because
    it is listed first in PRIMARY_FEATURES)."""
    assert set(wyscout_progression["position_group"].unique()) - {"GK"}
    message = build_paoe.assert_wyscout_primary_scoring_raises(wyscout_progression)
    assert "position_group" in message
    with pytest.raises(ValueError, match="position_group"):
        train_paoe.build_design_matrix(wyscout_progression, "primary")


@requires_boosters
@requires_wyscout_inputs
def test_wyscout_scores_cleanly_against_cross_era(wyscout_scored):
    assert "expected_cross_era" in wyscout_scored.columns
    assert "paoe_cross_era" in wyscout_scored.columns
    values = wyscout_scored[["expected_cross_era", "paoe_cross_era"]].to_numpy(dtype=np.float64)
    assert np.isfinite(values).all()


def test_per90_guards_the_zero_minutes_division():
    minutes = pd.Series([90.0, 0.0, 45.0])
    value = pd.Series([1.8, 5.0, 0.9])
    result = build_paoe._per90(value, minutes)
    assert result[0] == pytest.approx(1.8)
    assert np.isnan(result[1])
    assert result[2] == pytest.approx(1.8)


@requires_paoe_season
def test_paoe_season_row_count_equals_qualifying_players_no_duplicates():
    """One row per qualifying (provider, player, competition-season).

    Both providers present, no duplicates at the season grain, and every row
    clears the minutes bar.
    """
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    assert set(season["provider"].unique()) == {"statsbomb", "wyscout"}
    assert not season.duplicated(["provider", *build_paoe.SEASON_KEYS]).any()
    counts = season.groupby("provider").size().to_dict()
    for provider, floor in MIN_QUALIFYING_COUNTS.items():
        assert counts[provider] >= floor, f"{provider}: {counts[provider]} < {floor}"
    assert (season["minutes"] >= config.PAOE_MIN_MINUTES).all()


@requires_paoe_season
def test_ci_contains_the_point_estimate_for_every_statsbomb_player():
    """The single most important assertion for this task: the bootstrap CI
    must bracket the point estimate it is describing, for every qualifying
    StatsBomb player, with no exceptions."""
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    sb = season[season["provider"] == "statsbomb"]
    assert len(sb) > 0
    assert (sb["ci_lower"] <= sb["paoe"] + 1e-9).all()
    assert (sb["paoe"] <= sb["ci_upper"] + 1e-9).all()


@requires_paoe_season
def test_percentiles_lie_in_0_100_and_rank_within_position_group():
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    sb = season[season["provider"] == "statsbomb"]

    for column in ("percentile", "percentile_opportunity"):
        values = sb[column].dropna()
        assert len(values) == len(sb)
        assert values.between(0, 100).all()
        # Not defined for Wyscout (no PRIMARY/OPPORTUNITY score there).
        assert season.loc[season["provider"] == "wyscout", column].isna().all()

    assert season["percentile_cross_era"].between(0, 100).all()
    assert season["percentile_cross_era"].notna().all()

    # Within-group ranking: the top paoe in each StatsBomb position_group
    # reaches percentile 100 -- proves grouping isn't global.
    top_per_group = sb.loc[sb.groupby("position_group")["paoe"].idxmax()]
    assert np.allclose(top_per_group["percentile"].to_numpy(), 100.0, atol=1e-6)


@requires_paoe_season
@requires_boosters
@requires_statsbomb_inputs
def test_season_paoe_equals_the_sum_of_match_residuals(statsbomb_scored):
    """Recomputed independently from the raw scored match-level frame, not
    from season_over_expected's own internals, for a deterministic sample of
    qualifying StatsBomb players."""
    # Keyed on the season grain, not on player_id: a player can hold rows in two
    # competition-seasons (Doucoure cleared 900 minutes in both La Liga and
    # Ligue 1 in 2015/16), and summing ALL their matches against ONE of those
    # rows compares a league total to a career total.
    keys = list(build_paoe.SEASON_KEYS)
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    sb_season = season[season["provider"] == "statsbomb"].set_index(keys)

    sample = sb_season.index.to_frame(index=False).sort_values(keys).head(25)
    for row in sample.itertuples(index=False):
        key = tuple(row)
        matches = statsbomb_scored
        for column, value in zip(keys, key):
            matches = matches[matches[column] == value]
        expected_paoe = (matches["prog_value"] - matches["expected"]).sum()
        expected_cross_era = (matches["prog_value"] - matches["expected_cross_era"]).sum()
        assert sb_season.loc[key, "paoe"] == pytest.approx(expected_paoe, abs=1e-4)
        assert sb_season.loc[key, "paoe_cross_era"] == pytest.approx(
            expected_cross_era, abs=1e-4
        )


@requires_paoe_season
@requires_boosters
@requires_wyscout_inputs
def test_wyscout_season_paoe_cross_era_equals_the_sum_of_match_residuals(wyscout_scored):
    keys = list(build_paoe.SEASON_KEYS)
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    wy_season = season[season["provider"] == "wyscout"].set_index(keys)

    sample = wy_season.index.to_frame(index=False).sort_values(keys).head(25)
    for row in sample.itertuples(index=False):
        key = tuple(row)
        matches = wyscout_scored
        for column, value in zip(keys, key):
            matches = matches[matches[column] == value]
        expected_cross_era = (matches["prog_value"] - matches["expected_cross_era"]).sum()
        assert wy_season.loc[key, "paoe_cross_era"] == pytest.approx(
            expected_cross_era, abs=1e-4
        )


@requires_paoe_season
def test_no_inf_or_nan_in_required_numeric_columns():
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    always = ["matches", "minutes", "touches", "prog_value_sum",
              "expected_cross_era_sum", "paoe_cross_era", "paoe_cross_era_per90",
              "percentile_cross_era"]
    assert np.isfinite(season[always].to_numpy(dtype=np.float64)).all()

    sb = season[season["provider"] == "statsbomb"]
    sb_only = ["expected_primary_sum", "paoe", "paoe_per90", "ci_lower", "ci_upper", "percentile",
               "expected_opportunity_sum", "paoe_opportunity", "paoe_opportunity_per90",
               "percentile_opportunity"]
    assert np.isfinite(sb[sb_only].to_numpy(dtype=np.float64)).all()

    # By design, absent (NaN) for Wyscout -- not computed there, not zero-filled.
    wy = season[season["provider"] == "wyscout"]
    assert wy[sb_only].isna().all().all()


@requires_paoe_season
def test_primary_is_headline_and_opportunity_is_a_distinct_secondary_view():
    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    sb = season[season["provider"] == "statsbomb"]
    assert "paoe" in sb.columns and "paoe_opportunity" in sb.columns
    # The two models condition on different features (OPPORTUNITY adds touches
    # + zones) and are fit independently, so they should not be identical.
    assert not np.allclose(sb["paoe"], sb["paoe_opportunity"])
