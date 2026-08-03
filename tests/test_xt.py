"""xT grid tests: resampling correctness, then football sanity on the artifact."""
import json

import numpy as np
import pytest

from data import config
from models import train_xt

requires_grid = pytest.mark.skipif(
    not config.XT_GRID_JSON.exists(),
    reason="needs models/artifacts/xt_grid.json (run `python models/train_xt.py`)",
)
# Gated on XT_METRICS_JSON, not KARUN_XT_JSON: fix round 1 finding I2. If
# train_xt.py ran before fetch_reference.py, xt_metrics.json is written with
# "karun_reference": null; a later fetch would then satisfy a KARUN_XT_JSON
# guard while the stale metrics file still has no reference, and the test
# would die with TypeError instead of skipping.
requires_metrics = pytest.mark.skipif(
    not config.XT_METRICS_JSON.exists(),
    reason="needs models/artifacts/xt_metrics.json (run `python models/train_xt.py`)",
)


def test_resample_grid_is_identity_at_the_same_resolution():
    rng = np.random.default_rng(0)
    grid = rng.random((12, 16))
    np.testing.assert_allclose(train_xt.resample_grid(grid, 16, 12), grid, atol=1e-12)


def test_resample_grid_preserves_a_linear_x_ramp():
    """A grid linear in x must resample to a grid still linear in x, and must
    keep the direction of the ramp (this is what a y/x transposition breaks)."""
    l_from, w_from = 16, 12
    ramp = np.tile(np.linspace(0.0, 1.0, l_from), (w_from, 1))
    out = train_xt.resample_grid(ramp, l_to=12, w_to=8)
    assert out.shape == (8, 12)
    colmeans = out.mean(axis=0)
    assert np.all(np.diff(colmeans) > 0)
    np.testing.assert_allclose(out, np.tile(colmeans, (8, 1)), atol=1e-9)


def test_resample_grid_preserves_a_linear_y_ramp():
    """Row 0 is the highest y band; that ordering must survive resampling."""
    l_from, w_from = 16, 12
    ramp = np.tile(np.linspace(1.0, 0.0, w_from)[:, None], (1, l_from))
    out = train_xt.resample_grid(ramp, l_to=12, w_to=8)
    rowmeans = out.mean(axis=1)
    assert np.all(np.diff(rowmeans) < 0)


@requires_grid
def test_grid_artifact_has_the_expected_shape_and_metadata():
    payload = json.loads(config.XT_GRID_JSON.read_text())
    assert payload["l"] == config.XT_GRID_L
    assert payload["w"] == config.XT_GRID_W
    grid = np.array(payload["grid"])
    assert grid.shape == (config.XT_GRID_W, config.XT_GRID_L)
    assert payload["provider"] == config.BACKBONE_TRAIN_PROVIDER
    assert payload["n_move_actions"] > 2_000_000
    assert payload["socceraction_version"] == "1.5.3"


@requires_grid
def test_grid_increases_monotonically_toward_the_opponent_goal():
    """Measured on the full StatsBomb pool: strictly increasing across all 16
    x-bands, zero negative steps, Spearman vs x = 1.0000."""
    grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    colmeans = grid.mean(axis=0)
    assert np.all(np.diff(colmeans) > 0), colmeans


@requires_grid
def test_central_lanes_are_worth_more_than_wide_lanes():
    """Measured: centre rows 0.0361 vs wide rows 0.0094, a 3.8x ratio."""
    grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    centre = grid[[5, 6], :].mean()
    wide = grid[[0, 11], :].mean()
    assert centre / wide > 2.0, (centre, wide)


@requires_grid
def test_grid_values_are_probabilities_peaking_at_the_goalmouth():
    """Measured: min 0.00181, max 0.27481, peak in the final x band."""
    grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    assert grid.min() > 0.0
    assert grid.max() < 1.0
    assert int(np.argmax(grid.max(axis=0))) == config.XT_GRID_L - 1


@requires_grid
@requires_metrics
def test_grid_shape_matches_karun_singhs_public_reference():
    """Measured: Pearson 0.9955, Spearman 0.9932. Thresholds sit well below.

    Only the *shape* is validated (x-direction ramp, centre/wide contrast).
    Our mean level is 0.663x his, which is expected (different corpus, and
    his grid carries a higher floor) and is documented in
    docs/methodology-backbone.md rather than tuned away.

    This correlation can never catch a y-axis (vertical) flip of our grid:
    Karun's reference is exactly y-symmetric (max |k - flip(k)| == 0.0), so
    Pearson/Spearman against it are bit-identical for our grid and its
    mirror (fix round 1 finding I1). Orientation is instead pinned by
    `test_load_xt_model_preserves_grid_orientation_exactly` below.
    """
    metrics = json.loads(config.XT_METRICS_JSON.read_text())["karun_reference"]
    assert metrics is not None, (
        "karun_reference is null in xt_metrics.json -- train_xt.py ran "
        "before data/fetch_reference.py fetched the Karun grid. Run "
        "`python data/fetch_reference.py` then re-run `python models/train_xt.py`."
    )
    assert metrics["pearson"] > 0.95, metrics
    assert metrics["spearman"] > 0.95, metrics


@requires_grid
def test_load_xt_model_preserves_grid_orientation_exactly():
    """Guards against a vertical (y-axis) flip slipping into the load path.

    Fix round 1 finding I1: the Karun correlation test cannot detect a
    y-flipped grid because Karun's reference is exactly y-symmetric. This is
    the check that actually pins orientation on the artifact-load path.
    """
    stored = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    loaded = train_xt.load_xt_model().xT
    assert np.array_equal(loaded, stored)


@requires_grid
def test_rate_values_only_successful_move_actions():
    """xT rates ball progression that retains possession; everything else NaN."""
    from models import backbone_frames as bf

    if not config.SPADL_PARQUET.exists():
        pytest.skip("needs data/processed/spadl_actions.parquet")
    model = train_xt.load_xt_model()
    gid = int(bf.load_games(provider="statsbomb").iloc[0].game_id)
    actions = bf.load_game_actions(gid)
    rated = model.rate(actions, use_interpolation=False)

    assert len(rated) == len(actions)
    move = actions["type_name"].isin(["pass", "cross", "dribble"])
    successful = actions["result_name"] == "success"
    assert np.isfinite(rated[(move & successful).to_numpy()]).all()
    assert np.isnan(rated[actions["type_name"].eq("shot").to_numpy()]).all()


@requires_grid
def test_assert_acting_frame_raises_on_fixed_frame_input():
    """Proves the frame guard actually fires. Fix round 1 finding C1: the
    original guard paired the first game in *parquet row order* with the
    home_team_id of a different game (the lowest game_id after sorting),
    so `detect_frame` always saw a team mismatch and returned "unknown"
    unconditionally -- silently defeating the `if frame == FIXED_FRAME`
    check below it. This test builds genuinely fixed-frame data from a real
    game (via `bf.mirror_away_team`, the project's one coordinate
    transform) and confirms the corrected guard rejects it.
    """
    from models import backbone_frames as bf

    if not config.SPADL_PARQUET.exists():
        pytest.skip("needs data/processed/spadl_actions.parquet")

    games = bf.load_games(provider=config.BACKBONE_TRAIN_PROVIDER)
    for gid, home_id in zip(games["game_id"], games["home_team_id"]):
        sample = bf.load_game_actions(int(gid))
        if bf.detect_frame(sample, int(home_id)) == bf.ACTING_FRAME:
            break
    else:
        pytest.skip("no game in the corpus has enough shots per side to test with")

    fixed = bf.mirror_away_team(sample, int(home_id))
    assert bf.detect_frame(fixed, int(home_id)) == bf.FIXED_FRAME
    with pytest.raises(ValueError):
        train_xt.assert_acting_frame(fixed)


@requires_grid
def test_interpolator_path_is_documented_as_dead():
    """socceraction's interpolator() needs scipy.interp2d, removed in SciPy 1.14.
    If this ever starts passing, scipy was downgraded — investigate before using it.
    """
    model = train_xt.load_xt_model()
    with pytest.raises(NotImplementedError):
        model.interpolator()
