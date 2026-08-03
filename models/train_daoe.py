"""Expectation model for DAOE: predicted defensive actions per player-match.

DAOE = actual defensive actions minus what this model expects, given role,
league and context alone. This file IS the metric's definition, so the same
three non-negotiables from `train_paoe.py` apply here, each guarded by a test:

* **No player identity.** Only role, league, context and volume ever reach
  the model. A player-identity feature would let the model learn the
  player's own defensive output and DAOE would collapse toward zero.
* **`GroupKFold` by `player_id`, not `game_id`.** A player in both the train
  and validation fold of a fold leaks their own tendency into their own
  out-of-fold baseline.
* **Never a component of the target.** `def_actions` is the sum of
  `pressures + ball_recoveries + duels + clearances + blocks + fouls +
  dribbled_past + interceptions` (`counterpressures` is a subset of
  `pressures`, and `def_mean_x` is computed FROM the same events), so
  including any of them would turn DAOE into "share of a category I already
  told the model about", not an independent expectation.

**Why `competition_name` is in and `touches`/zones are out.** The Phase 4
probe (D8, `docs/superpowers/plans/2026-07-30-phase4-daoe.md`) found a real
per-league bias with no league term in the model: mean DAOE/90 ran Bundesliga
+1.144, Ligue 1 +0.824, Serie A +0.258, Premier League -0.294, La Liga
-1.032 -- a 2.18 spread against a pooled std of ~5.2 (0.42 sd), which put
Serie A/Ligue 1 players atop a pooled leaderboard while the Premier League
list was clean. A player does not cause which league they play in, so
conditioning on `competition_name` is ordinary context, not a bad control --
the same reasoning that makes `own_possession_share` or `opp_ppda`
legitimate. `touches` and the 12 `zone_*` starting-zone shares are the
opposite case: Phase 3 (D7 in the Phase 4 plan) established that a player's
touch volume and starting-zone occupancy are partly *caused by* the
player's own quality, so conditioning on them subtracts the player's own
contribution from their own expectation -- the bad-control problem PAOE's
PRIMARY/OPPORTUNITY split exists to document. DAOE mirrors PAOE's published
(PRIMARY) feature set on this exact point: touches and zones stay out.

Two feature sets are trained, not because both ship, but because the D8 fix
needs a documented before/after:

* **`primary`** (headline, shipped) -- role, league, own/opponent team style,
  situation, minutes. This is the feature set `models/build_daoe.py` scores
  every player-match with; its booster is the only one saved to disk.
* **`no_competition`** (ablation only, not shipped) -- `primary` minus
  `competition_name`. Trained purely so the per-competition residual table
  can be reported before and after the D8 fix, per the Task 3 brief. Its
  booster is never saved -- only its out-of-fold metrics and per-competition
  residuals are recorded, in `models/artifacts/daoe_metrics.json`.

**The one-hot column-order trap.** As in `train_paoe.py`, `build_design_matrix`
expands categoricals (`position_group`, `primary_position`, `competition_name`)
against a FIXED vocabulary (`CATEGORY_VOCAB`) rather than `pd.get_dummies` on
the input frame, so two frames built from this function always have
identical columns in identical order, and a category outside the known
vocabulary raises `ValueError` naming the column rather than silently
zero-filling.

Design mirrors `train_paoe.py`: `GroupKFold`, early-stopped per-fold
booster, out-of-fold predictions pooled (not averaged) for the headline
metrics, then a final refit on every row at the mean best-iteration depth.
Saved in LightGBM's native text format.
"""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402

TARGET_COLUMN = "def_actions"
GROUP_COLUMN = "player_id"

# The target's own components -- def_actions is exactly the sum of the eight
# type counts, counterpressures is a subset of pressures, and def_mean_x is
# computed from the same events. None of these may ever reach the model.
BANNED_TARGET_FEATURES = frozenset(
    {
        "def_actions", "pressures", "counterpressures", "ball_recoveries", "duels",
        "clearances", "blocks", "fouls", "dribbled_past", "interceptions", "def_mean_x",
    }
)
BANNED_IDENTITY_FEATURES = frozenset(
    {"player_id", "player_name", "team_id", "opponent_team_id", "game_id"}
)

# Excluded to mirror PAOE's published PRIMARY metric -- see the bad-control
# discussion in the module docstring. Not target components; a separate
# reason for exclusion, so kept in a separate constant.
ZONE_FEATURES: list[str] = [
    f"zone_{i:02d}" for i in range(config.ZONE_X_BANDS * config.ZONE_Y_LANES)
]
EXCLUDED_BAD_CONTROLS: frozenset[str] = frozenset({"touches"}) | frozenset(ZONE_FEATURES)

# Mirrors models.build_player_base.POSITION_GROUPS exactly -- duplicated
# rather than imported so this module stays a light, independent leaf (same
# reasoning as train_paoe.py's own copy). tests/test_daoe_model.py
# cross-checks the two never drift apart.
POSITION_GROUP_MAP: dict[str, str] = {
    "Goalkeeper": "GK",
    "Right Center Back": "CB",
    "Left Center Back": "CB",
    "Center Back": "CB",
    "Right Back": "FB",
    "Left Back": "FB",
    "Right Wing Back": "FB",
    "Left Wing Back": "FB",
    "Right Defensive Midfield": "CM",
    "Left Defensive Midfield": "CM",
    "Center Defensive Midfield": "CM",
    "Right Center Midfield": "CM",
    "Left Center Midfield": "CM",
    "Center Midfield": "CM",
    "Right Attacking Midfield": "CM",
    "Left Attacking Midfield": "CM",
    "Center Attacking Midfield": "CM",
    "Right Wing": "W",
    "Left Wing": "W",
    "Right Midfield": "W",
    "Left Midfield": "W",
    "Right Center Forward": "CF",
    "Left Center Forward": "CF",
    "Center Forward": "CF",
    # StatsBomb position_id 25, which entered the corpus with the men's
    # tournaments. See models.build_player_base.POSITION_GROUPS for why it maps
    # to CF rather than CM.
    "Secondary Striker": "CF",
}
POSITION_GROUP_VALUES: tuple[str, ...] = tuple(sorted(set(POSITION_GROUP_MAP.values())))
PRIMARY_POSITION_VALUES: tuple[str, ...] = tuple(sorted(POSITION_GROUP_MAP.keys()))

# Every competition that can appear as a league-feature value, derived from
# config.STATSBOMB_TARGETS (what the corpus COVERS) rather than re-hardcoded --
# this is the D8 fix's vocabulary. Not config.BACKBONE_TRAIN_POOL, which is the
# narrower set the value backbone is fitted on.
COMPETITION_VALUES: tuple[str, ...] = tuple(
    sorted({target.competition_name for target in config.STATSBOMB_TARGETS})
)

# --- the two feature sets -----------------------------------------------------
PRIMARY_FEATURES: list[str] = [
    "position_group", "primary_position", "competition_name",
    "own_possession_share", "own_field_tilt", "own_ppda", "own_block_height",
    "opp_possession_share", "opp_field_tilt", "opp_ppda", "opp_block_height",
    "is_home", "is_starter", "state_leading", "state_level", "state_trailing",
    "minutes",
]

# The D8 ablation: PRIMARY minus competition_name. Never shipped -- see the
# module docstring.
NO_COMPETITION_FEATURES: list[str] = [f for f in PRIMARY_FEATURES if f != "competition_name"]

FEATURE_SETS: dict[str, list[str]] = {
    "primary": PRIMARY_FEATURES,
    "no_competition": NO_COMPETITION_FEATURES,
}

CATEGORY_VOCAB: dict[str, tuple[str, ...]] = {
    "position_group": POSITION_GROUP_VALUES,
    "primary_position": PRIMARY_POSITION_VALUES,
    "competition_name": COMPETITION_VALUES,
}

# Only `primary` ships: `no_competition` is ablation-only and its booster is
# never saved (see module docstring).
MODEL_PATHS: dict[str, Path] = {
    "primary": config.DAOE_MODEL,
}

LGBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_estimators=3000,
    n_jobs=-1,
    verbosity=-1,
    random_state=42,
)
EARLY_STOPPING_ROUNDS = 100


def group_folds(groups: np.ndarray, n_splits: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """`GroupKFold` splits over `groups`, yielding index arrays.

    Grouped by player: a player must never appear in both the train and
    validation half of any fold, or their own on-pitch tendency leaks into
    their own out-of-fold baseline.
    """
    splitter = GroupKFold(n_splits=n_splits)
    dummy = np.zeros((len(groups), 1))
    yield from splitter.split(dummy, groups=groups)


def _one_hot_name(feature: str, category: str) -> str:
    return f"{feature}__{category.replace(' ', '_')}"


def build_design_matrix(rows: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """One-hot-encode `rows` for `feature_set` onto a fixed column layout.

    Categorical features (`position_group`, `primary_position`,
    `competition_name`) are expanded against `CATEGORY_VOCAB` rather than
    `pd.get_dummies` on `rows` itself, so two frames built from this function
    always have identical `.columns` in identical order regardless of what
    each frame actually contains -- what lets `models/build_daoe.py` reindex
    a new frame onto the saved column list and score it correctly.

    A value outside the vocabulary entirely raises `ValueError` naming the
    column and the offending values, rather than silently encoding it as an
    all-zero block (the same guard `train_paoe.py` added in its Task 5
    review round 1, applied here from the start).
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"unknown feature_set {feature_set!r}, expected one of {sorted(FEATURE_SETS)}"
        )

    raw_features = FEATURE_SETS[feature_set]
    columns: list[str] = []
    data: dict[str, np.ndarray] = {}

    for feature in raw_features:
        if feature in CATEGORY_VOCAB:
            values = rows[feature]
            vocabulary = CATEGORY_VOCAB[feature]
            unknown_mask = ~values.isin(vocabulary)
            if unknown_mask.any():
                bad = sorted({str(v) for v in values[unknown_mask]})
                raise ValueError(
                    f"build_design_matrix: column {feature!r} has "
                    f"{int(unknown_mask.sum())} row(s) with values outside its "
                    f"known vocabulary {list(vocabulary)}: {bad}"
                )
            for category in vocabulary:
                column = _one_hot_name(feature, category)
                columns.append(column)
                data[column] = (values == category).to_numpy(dtype=np.float32)
        else:
            columns.append(feature)
            data[feature] = rows[feature].to_numpy(dtype=np.float32)

    return pd.DataFrame(data, index=rows.index, columns=columns)


def _fit_fold(
    X: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, names: list[str]
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(
        X.iloc[train_idx],
        y[train_idx],
        eval_set=[(X.iloc[val_idx], y[val_idx])],
        eval_metric="rmse",
        feature_name=names,
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(200),
        ],
    )
    return model, model.predict(X.iloc[val_idx])


def _fold_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    residual = y - pred
    return {
        "n": int(len(y)),
        "target_mean": float(np.mean(y)),
        "r2": float(r2_score(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
    }


def per_competition_residual_report(df: pd.DataFrame, residual: np.ndarray) -> dict:
    """Per-competition mean OOF residual, normalised to per-90, mirroring D8's
    reporting method (`docs/superpowers/plans/2026-07-30-phase4-daoe.md`).

    Guards the zero-minutes rows (CLAUDE.md hazard: 4 legitimate rows in this
    corpus) by excluding them from the per-90 normalisation rather than
    dividing by zero -- they contribute no defined per-90 rate either way.
    """
    minutes = df["minutes"].to_numpy(dtype=np.float64)
    per90 = np.where(minutes > 0, residual / minutes * 90.0, np.nan)

    frame = pd.DataFrame(
        {"competition_name": df["competition_name"].to_numpy(), "residual_per90": per90}
    )
    means = frame.groupby("competition_name")["residual_per90"].mean()
    pooled_std = float(frame["residual_per90"].std())
    spread = float(means.max() - means.min())
    spread_sd = spread / pooled_std if pooled_std else float("nan")
    return {
        "means": {str(k): float(v) for k, v in means.items()},
        "spread": spread,
        "pooled_std": pooled_std,
        "spread_sd": spread_sd,
    }


def train(feature_set: str) -> dict:
    """Train one feature set end to end: OOF metrics, per-competition residual
    report, and -- for `primary` only -- a final refit and saved booster.

    Returns a dict with per-fold and pooled out-of-fold metrics, the
    per-competition residual report, and (for `primary`) `feature_names` (the
    exact, ordered design-matrix columns consumed by `models/build_daoe.py`)
    plus gain-based feature importance.
    """
    print(f"\n=== training {feature_set} ===")
    df = pd.read_parquet(config.DEFENSIVE_PARQUET)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    groups = df[GROUP_COLUMN].to_numpy()

    X = build_design_matrix(df, feature_set)
    feature_names = list(X.columns)
    print(
        f"  {len(df):,} rows, {df[GROUP_COLUMN].nunique():,} players, "
        f"{len(feature_names)} features"
    )

    oof = np.full(len(y), np.nan)
    folds: list[dict] = []
    best_iterations: list[int] = []
    for number, (train_idx, val_idx) in enumerate(
        group_folds(groups, config.DAOE_CV_SPLITS), start=1
    ):
        started = time.perf_counter()
        model, pred = _fit_fold(X, y, train_idx, val_idx, feature_names)
        oof[val_idx] = pred
        best_iterations.append(int(model.best_iteration_))
        fold = _fold_metrics(y[val_idx], pred)
        fold["fold"] = number
        fold["best_iteration"] = int(model.best_iteration_)
        fold["seconds"] = round(time.perf_counter() - started, 1)
        folds.append(fold)
        print(
            f"  fold {number}: r2 {fold['r2']:.4f} mae {fold['mae']:.5f} "
            f"rmse {fold['rmse']:.5f} resid_mean {fold['residual_mean']:+.6f} "
            f"iters {fold['best_iteration']} ({fold['seconds']}s)",
            flush=True,
        )

    assert np.isfinite(oof).all(), "some rows never landed in a validation fold"
    pooled = _fold_metrics(y, oof)
    print(
        f"  OOF: r2 {pooled['r2']:.4f} mae {pooled['mae']:.5f} rmse {pooled['rmse']:.5f} "
        f"resid_mean {pooled['residual_mean']:+.6f}"
    )

    per_competition = per_competition_residual_report(df, y - oof)
    print(f"  per-competition residual/90 (pooled std {per_competition['pooled_std']:.4f}):")
    for competition, mean in sorted(per_competition["means"].items()):
        print(f"    {competition:<20} {mean:+.4f}")
    print(
        f"  spread {per_competition['spread']:.4f} "
        f"({per_competition['spread_sd']:.4f} sd)"
    )

    result: dict = {
        "feature_set": feature_set,
        "n_rows": int(len(y)),
        "n_players": int(df[GROUP_COLUMN].nunique()),
        "n_features": len(feature_names),
        "params": dict(LGBM_PARAMS),
        "best_iterations": best_iterations,
        "folds": folds,
        "out_of_fold": pooled,
        "per_competition_residual_per90": per_competition,
    }

    if feature_set in MODEL_PATHS:
        n_estimators = int(round(float(np.mean(best_iterations))))
        print(f"  refitting on all rows with n_estimators={n_estimators}")
        final_params = dict(LGBM_PARAMS, n_estimators=n_estimators)
        final = lgb.LGBMRegressor(**final_params)
        final.fit(X, y, feature_name=feature_names)
        destination = MODEL_PATHS[feature_set]
        final.booster_.save_model(str(destination))
        print(f"  wrote {destination}")

        gains = final.booster_.feature_importance(importance_type="gain")
        importance = sorted(
            zip(feature_names, (float(g) for g in gains)), key=lambda kv: kv[1], reverse=True
        )

        result["final_n_estimators"] = n_estimators
        result["feature_names"] = feature_names
        result["feature_importance_gain"] = [[name, gain] for name, gain in importance]

    return result


def main() -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict] = {}
    feature_names: list[str] | None = None

    # no_competition first (the "before" D8 baseline), primary second (the
    # shipped "after" fix) -- order matches the before/after report below.
    for feature_set in ("no_competition", "primary"):
        result = train(feature_set)
        if "feature_names" in result:
            feature_names = result.pop("feature_names")
        metrics[feature_set] = result

    config.DAOE_METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"\nwrote {config.DAOE_METRICS_JSON}")

    assert feature_names is not None
    config.DAOE_FEATURE_NAMES_JSON.write_text(json.dumps(feature_names, indent=2))
    print(f"wrote {config.DAOE_FEATURE_NAMES_JSON}")

    before = metrics["no_competition"]["per_competition_residual_per90"]
    after = metrics["primary"]["per_competition_residual_per90"]
    print("\n=== per-competition spread: before vs after competition_name ===")
    print(f"  before (no_competition): spread {before['spread']:.4f} ({before['spread_sd']:.4f} sd)")
    print(f"  after  (primary):        spread {after['spread']:.4f} ({after['spread_sd']:.4f} sd)")
    if after["spread_sd"] < before["spread_sd"]:
        print("  -> spread shrank after adding competition_name.")
    else:
        print(
            "  -> WARNING: spread did NOT shrink after adding competition_name. "
            "The cross-league difference may not be a simple offset."
        )

    before_r2 = metrics["no_competition"]["out_of_fold"]["r2"]
    after_r2 = metrics["primary"]["out_of_fold"]["r2"]
    print(f"\n  OOF R^2: no_competition {before_r2:.4f} -> primary {after_r2:.4f}")


if __name__ == "__main__":
    main()
