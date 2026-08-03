"""Train the two VAEP classifiers: P(score) and P(concede) within 10 actions.

Design decisions worth knowing before you change anything here:

* **`GroupKFold` by `game_id`.** Actions inside a match are correlated; ungrouped
  folds leak and inflate every metric.
* **No class reweighting.** `is_unbalance` / `scale_pos_weight` improve ranking
  and destroy calibration, and VAEP consumes the predicted probabilities as
  *quantities* (the value of an action is a difference of two probabilities).
  Calibration is therefore the metric that matters most; `test_predicted_
  probabilities_are_calibrated_not_just_ranked` pins it.
* **Sparse CSR input.** 515 of the 568 features are one-hot with ~2.5% density.
  Dense float32 would be 7 GB for 3.1M rows on an 18 GB machine; CSR is ~1.5 GB.
* **Native LightGBM text format** for the saved boosters, not pickle: it survives
  library upgrades, which matters for a project pinned to a dormant dependency.
* **Metrics are pooled out-of-fold**, not averaged per fold. Calibration measured
  on a single pooled OOF vector is the honest number.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import backbone_frames as bf  # noqa: E402

TARGETS = ("scores", "concedes")

LGBM_PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=1.0,
    n_estimators=3000,
    n_jobs=9,
    verbosity=-1,
    random_state=42,
)
EARLY_STOPPING_ROUNDS = 100


def group_folds(groups: np.ndarray, n_splits: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold splits over `groups`, yielding index arrays."""
    splitter = GroupKFold(n_splits=n_splits)
    dummy = np.zeros((len(groups), 1))
    yield from splitter.split(dummy, groups=groups)


def brier_skill_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 - Brier/Brier_baseline, where the baseline forecasts the base rate.

    Zero means "no better than predicting the league average"; negative means worse.
    """
    base = np.full(len(y_true), float(np.mean(y_true)))
    return 1.0 - brier_score_loss(y_true, y_pred) / brier_score_loss(y_true, base)


def load_training_matrix(
    provider: str,
    game_ids: set[int] | None = None,
) -> tuple[sparse.csr_matrix, pd.DataFrame, list[str]]:
    """Load one provider's features as CSR, plus keys/labels and feature names.

    `game_ids` restricts the rows to the pool the backbone is allowed to fit on
    (config.BACKBONE_TRAIN_POOL). Features are BUILT for the whole corpus so
    every action can be scored; only the fit is narrowed. Filtering happens on
    the row mask below, applied identically to meta and to the matrix, so the
    two can never fall out of alignment.
    """
    path = config.VAEP_FEATURES_DIR / f"{provider}.parquet"
    names = json.loads(config.VAEP_FEATURE_NAMES_JSON.read_text())
    meta_columns = ["game_id", "action_id", "scores", "concedes"]

    table = pq.read_table(path, columns=meta_columns)
    meta = table.to_pandas()
    del table

    keep = None
    if game_ids is not None:
        keep = meta["game_id"].astype(int).isin(game_ids).to_numpy()
        if not keep.any():
            raise ValueError(
                f"{provider}: none of the {len(game_ids):,} train-pool games are "
                f"present in {path.name}"
            )
        print(f"{provider}: fitting on {keep.sum():,} of {len(meta):,} rows "
              f"({meta.loc[keep, 'game_id'].nunique():,} of "
              f"{meta['game_id'].nunique():,} games)")
        meta = meta.loc[keep].reset_index(drop=True)

    blocks = []
    # Read in column blocks so the dense intermediate is never the full matrix.
    for start in range(0, len(names), 64):
        chunk = names[start : start + 64]
        frame = pq.read_table(path, columns=chunk).to_pandas()
        if frame.columns.tolist() != chunk:
            raise ValueError(f"column order drift while loading: {frame.columns.tolist()[:3]} != {chunk[:3]}")
        block = frame.to_numpy(dtype=np.float32)
        del frame
        if keep is not None:
            block = block[keep]
        blocks.append(sparse.csr_matrix(block))
        del block
    matrix = sparse.hstack(blocks, format="csr")
    del blocks
    if matrix.shape[0] != len(meta):
        raise ValueError(
            f"row misalignment after filtering: matrix {matrix.shape[0]} vs meta {len(meta)}"
        )
    # Include data, indices, and indptr arrays in size calculation.
    total_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    print(f"{provider}: X {matrix.shape} nnz {matrix.nnz:,} "
          f"({total_bytes / 1e9:.2f} GB), density {matrix.nnz / np.prod(matrix.shape):.3%}")
    return matrix, meta, names


def _fit_fold(
    matrix: sparse.csr_matrix,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    names: list[str],
) -> tuple[lgb.LGBMClassifier, np.ndarray]:
    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        matrix[train_idx],
        y[train_idx],
        eval_set=[(matrix[val_idx], y[val_idx])],
        eval_metric="binary_logloss",
        feature_name=names,
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(200),
        ],
    )
    return model, model.predict_proba(matrix[val_idx])[:, 1]


def _fold_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    base = np.full(len(y), float(np.mean(y)))
    return {
        "n": int(len(y)),
        "positive_rate": float(np.mean(y)),
        "log_loss": float(log_loss(y, pred, labels=[0, 1])),
        "baseline_log_loss": float(log_loss(y, base, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, pred)),
        "brier": float(brier_score_loss(y, pred)),
        "baseline_brier": float(brier_score_loss(y, base)),
        "brier_skill_score": float(brier_skill_score(y, pred)),
        "mean_predicted": float(np.mean(pred)),
    }


def train_target(
    matrix: sparse.csr_matrix, meta: pd.DataFrame, names: list[str], target: str
) -> dict:
    y = meta[target].to_numpy().astype(int)
    groups = meta["game_id"].to_numpy()
    print(f"\n=== {target}: {len(y):,} rows, positive rate {y.mean():.5f} ===")

    oof = np.full(len(y), np.nan)
    folds, best_iterations = [], []
    for number, (train_idx, val_idx) in enumerate(
        group_folds(groups, config.VAEP_CV_SPLITS), start=1
    ):
        started = time.perf_counter()
        model, pred = _fit_fold(matrix, y, train_idx, val_idx, names)
        oof[val_idx] = pred
        best_iterations.append(int(model.best_iteration_))
        fold = _fold_metrics(y[val_idx], pred)
        fold["fold"] = number
        fold["best_iteration"] = int(model.best_iteration_)
        fold["seconds"] = round(time.perf_counter() - started, 1)
        folds.append(fold)
        print(f"  fold {number}: logloss {fold['log_loss']:.5f} "
              f"auc {fold['roc_auc']:.4f} bss {fold['brier_skill_score']:.4f} "
              f"iters {fold['best_iteration']} ({fold['seconds']}s)", flush=True)

    assert np.isfinite(oof).all(), "some rows never landed in a validation fold"
    pooled = _fold_metrics(y, oof)
    observed, predicted = calibration_curve(y, oof, n_bins=20, strategy="quantile")
    pooled["reliability"] = {
        "observed": [float(v) for v in observed],
        "predicted": [float(v) for v in predicted],
    }
    print(f"  OOF: logloss {pooled['log_loss']:.5f} (baseline "
          f"{pooled['baseline_log_loss']:.5f}) auc {pooled['roc_auc']:.4f} "
          f"bss {pooled['brier_skill_score']:.4f}")

    # Final model on every training row, at the average early-stopped depth.
    n_estimators = int(round(float(np.mean(best_iterations))))
    print(f"  refitting on all rows with n_estimators={n_estimators}")
    final_params = dict(LGBM_PARAMS, n_estimators=n_estimators)
    final = lgb.LGBMClassifier(**final_params)
    final.fit(matrix, y, feature_name=names)
    destination = (
        config.VAEP_SCORES_MODEL if target == "scores" else config.VAEP_CONCEDES_MODEL
    )
    final.booster_.save_model(str(destination))
    print(f"  wrote {destination}")

    return {
        "n_rows": int(len(y)),
        "positive_rate": float(y.mean()),
        "params": {k: v for k, v in LGBM_PARAMS.items()},
        "final_n_estimators": n_estimators,
        "folds": folds,
        "out_of_fold": pooled,
    }


def save_reliability_plot(metrics: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, target in zip(axes, TARGETS):
        curve = metrics[target]["out_of_fold"]["reliability"]
        limit = max(curve["predicted"] + curve["observed"])
        axis.plot([0, limit], [0, limit], "--", color="grey", label="perfect")
        axis.plot(curve["predicted"], curve["observed"], "o-", label="out of fold")
        axis.set_title(
            f"{target}: AUC {metrics[target]['out_of_fold']['roc_auc']:.3f}, "
            f"BSS {metrics[target]['out_of_fold']['brier_skill_score']:.3f}"
        )
        axis.set_xlabel("mean predicted probability")
        axis.set_ylabel("observed frequency")
        axis.legend()
    fig.suptitle("VAEP reliability, out-of-fold (GroupKFold by match)")
    fig.tight_layout()
    fig.savefig(config.VAEP_RELIABILITY_PNG, dpi=150)
    plt.close(fig)
    print(f"wrote {config.VAEP_RELIABILITY_PNG}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=config.BACKBONE_TRAIN_PROVIDER)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--train-pool",
        choices=("fitted", "all"),
        default="fitted",
        help=(
            "'fitted' (default) restricts the fit to config.BACKBONE_TRAIN_POOL; "
            "'all' fits on every game of the provider. 'all' exists to measure "
            "whether holding the off-distribution matches out actually helps -- "
            "see `make backbone-compare`. It is not the shipping default."
        ),
    )
    args = parser.parse_args()

    game_ids = None
    if args.train_pool == "fitted" and args.provider == config.BACKBONE_TRAIN_PROVIDER:
        game_ids = bf.backbone_train_game_ids()

    matrix, meta, names = load_training_matrix(args.provider, game_ids)
    metrics = {
        "provider": args.provider,
        "train_pool": args.train_pool,
        "n_games": int(meta.game_id.nunique()),
    }
    for target in TARGETS:
        metrics[target] = train_target(matrix, meta, names, target)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    config.VAEP_METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"wrote {config.VAEP_METRICS_JSON}")
    if not args.no_plot:
        save_reliability_plot(metrics)


if __name__ == "__main__":
    main()
