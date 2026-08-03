"""VAEP model tests: fold hygiene, then metric floors on the trained artifact."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from data import config
from models import train_vaep

requires_metrics = pytest.mark.skipif(
    not config.VAEP_METRICS_JSON.exists(),
    reason="needs models/artifacts/vaep_metrics.json (run `python models/train_vaep.py`)",
)
requires_features = pytest.mark.skipif(
    not (config.VAEP_FEATURES_DIR / "statsbomb.parquet").exists(),
    reason="needs data/processed/vaep_features/statsbomb.parquet",
)
requires_boosters = pytest.mark.skipif(
    not (config.VAEP_SCORES_MODEL.exists() and config.VAEP_CONCEDES_MODEL.exists()),
    reason="needs the LightGBM boosters (gitignored; run `python models/train_vaep.py`)",
)


def test_group_folds_never_split_a_match():
    """The whole point of GroupKFold here: actions inside a match are correlated,
    so a match appearing in both train and validation leaks.

    Group sizes must be UNEQUAL — with 50 equal groups of 20, a plain ungrouped
    KFold happens to produce whole-group folds and this test passes anyway.
    """
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), rng.integers(5, 40, 50))
    for train_idx, val_idx in train_vaep.group_folds(groups, n_splits=5):
        assert not set(groups[train_idx]) & set(groups[val_idx])
    covered = np.concatenate(
        [val for _, val in train_vaep.group_folds(groups, n_splits=5)]
    )
    assert sorted(covered.tolist()) == list(range(len(groups)))


def test_brier_skill_score_is_zero_for_a_base_rate_forecast():
    y = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    base = np.full_like(y, y.mean(), dtype=float)
    assert train_vaep.brier_skill_score(y, base) == pytest.approx(0.0, abs=1e-12)


def test_brier_skill_score_is_positive_for_a_better_forecast():
    y = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    good = np.where(y == 1, 0.9, 0.01)
    assert train_vaep.brier_skill_score(y, good) > 0.5


@requires_metrics
def test_metrics_artifact_records_both_targets_and_all_folds():
    metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
    for target in ("scores", "concedes"):
        assert target in metrics
        assert len(metrics[target]["folds"]) == config.VAEP_CV_SPLITS
        assert metrics[target]["n_rows"] > 3_000_000
        assert metrics[target]["positive_rate"] > 0


@requires_metrics
def test_models_beat_a_base_rate_forecast_on_held_out_matches():
    """The floor that must hold for the backbone to be usable at all: the models
    must carry information beyond the league base rate, out of fold."""
    metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
    for target in ("scores", "concedes"):
        oof = metrics[target]["out_of_fold"]
        assert oof["brier_skill_score"] > 0, (target, oof)
        assert oof["log_loss"] < oof["baseline_log_loss"], (target, oof)


@requires_metrics
def test_scores_model_discriminates_well_out_of_fold():
    """Literature anchor: published VAEP P(score) models reach ROC-AUC ~0.83-0.88.
    0.75 is a floor, not a target. Record the measured value in the methodology doc."""
    oof = json.loads(config.VAEP_METRICS_JSON.read_text())["scores"]["out_of_fold"]
    assert oof["roc_auc"] > 0.75, oof


@requires_metrics
def test_concedes_model_discriminates_better_than_chance():
    """Deliberately looser than `scores`: the measured concedes positive rate is
    0.233% versus 1.084%, so this model is intrinsically weaker. Documented, not
    tuned."""
    oof = json.loads(config.VAEP_METRICS_JSON.read_text())["concedes"]["out_of_fold"]
    assert oof["roc_auc"] > 0.65, oof


@requires_metrics
def test_predicted_probabilities_are_calibrated_not_just_ranked():
    """We consume these probabilities as quantities, so mean predicted must track
    the observed base rate closely. This is what forbids `is_unbalance`."""
    metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
    for target in ("scores", "concedes"):
        oof = metrics[target]["out_of_fold"]
        observed = metrics[target]["positive_rate"]
        assert abs(oof["mean_predicted"] - observed) / observed < 0.10, (target, oof)


@requires_features
def test_training_on_a_sample_stays_calibrated():
    """Enforces the no-reweighting rule rather than describing it: adding
    is_unbalance/scale_pos_weight to LGBM_PARAMS makes mean predicted diverge
    from the base rate and this test goes red. The JSON-based tests above
    cannot catch that, because they never retrain.

    Reads only the 40 sampled games via a pyarrow filter rather than the whole
    provider (3.1M rows) — the full-matrix load was the dominant driver of
    `make test`'s peak memory and runtime.
    """
    import lightgbm as lgb

    path = config.VAEP_FEATURES_DIR / f"{config.BACKBONE_TRAIN_PROVIDER}.parquet"
    games = pq.read_table(path, columns=["game_id"]).to_pandas()["game_id"]
    sample_games = np.sort(games.unique())[:40]
    table = pq.read_table(path, filters=[("game_id", "in", sample_games.tolist())])
    frame = table.to_pandas()

    names = json.loads(config.VAEP_FEATURE_NAMES_JSON.read_text())
    matrix = frame[names].to_numpy(dtype=np.float32)
    y = frame["scores"].to_numpy().astype(int)

    params = dict(train_vaep.LGBM_PARAMS, n_estimators=50)
    model = lgb.LGBMClassifier(**params)
    model.fit(matrix, y, feature_name=names)
    predicted = model.predict_proba(matrix)[:, 1]
    assert abs(predicted.mean() - y.mean()) / y.mean() < 0.25, (
        predicted.mean(), y.mean()
    )


@requires_boosters
def test_boosters_exist_and_load():
    import lightgbm as lgb

    for path in (config.VAEP_SCORES_MODEL, config.VAEP_CONCEDES_MODEL):
        assert path.exists(), path
        booster = lgb.Booster(model_file=str(path))
        assert booster.num_feature() == 568
