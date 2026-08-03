"""Expectation model for PAOE: predicted progression value per player-match.

PAOE = actual progression value minus what this model expects, given role and
context alone. This file IS the metric's definition, so three things here are
non-negotiable and each has a test that can fail:

* **No player identity.** Only role, context and volume ever reach the model.
  A player-identity feature would let the model learn the player's own output
  and PAOE would collapse toward zero for everyone.
* **`GroupKFold` by `player_id`, not `game_id`.** A player who appears in both
  the train and validation fold of a fold leaks their own tendency into their
  own out-of-fold baseline -- the exact leak DAOE and this metric exist to
  avoid.
* **Never a component of the target.** `prog_value`/`prog_value_xt`/
  `prog_count`/`final_third_count`/`box_entry_count` are all computed FROM the
  progressive actions the target sums, so including any of them would turn
  PAOE into "value per progressive action", a different (and circular) metric.

Three feature sets, not two -- Kevin's conditioning decision (see
`docs/superpowers/plans/2026-07-30-phase3-paoe.md` and the controller's
pre-Task-5 prototype in `.superpowers/sdd/2026-07-30-phase3-paoe/progress.md`):
conditioning on touch volume and starting-zone occupancy makes the model fit
better and the metric *worse*, monotonically, because both quantities are
partly *caused by* being a good progressor (the bad-control problem).

* **PRIMARY** (headline) -- role, league, own/opponent team style, situation,
  minutes. Prototype variant C: 44 features, out-of-fold R^2 ~0.396, split-half
  r ~0.708.
* **OPPORTUNITY** (secondary, per-touch efficiency view, always reported
  alongside PRIMARY and never instead) -- PRIMARY plus touches and the 12
  starting-zone shares. Prototype variant A: 57 features, R^2 ~0.538, split-half
  r ~0.552 -- better fit, worse (less stable, less face-valid) metric.
* **CROSS_ERA** -- PRIMARY minus `primary_position` AND `competition_name`,
  AND `position_group` replaced by `coarse_role`. Wyscout's `players.json`
  role taxonomy is four coarse codes (GK/DF/MD/FW), which share no strings at
  all with StatsBomb's `position_group` (CB/CF/CM/FB/GK/W) except GK -- so,
  unlike the Task 5 first draft assumed, `position_group` itself has no
  Wyscout equivalent either, not just `primary_position`. `coarse_role`
  (`COARSE_ROLE_MAP`, below) is the shared 4-value vocabulary both providers
  can populate. This is the model Task 6 applies to Wyscout for the cross-era
  check. `competition_name` is excluded for the same reason as
  `primary_position`, plus one more: CROSS_ERA scores Wyscout 2017/18, a
  season under a different provider's competition labels entirely, not a
  StatsBomb 2015/16 one -- adding StatsBomb's Big-5 one-hots here would break
  the shared vocabulary Task 6 already paid to establish, for a feature that
  cannot be scored on the corpus it exists to compare against.

**Phase 3 revisit (league feature).** PRIMARY (and therefore OPPORTUNITY, its
strict superset) originally had no `competition_name` feature. Phase 4's
retroactive test battery (Task 5, `tests/test_paoe.py`'s 5e) measured the
consequence directly: a per-competition residual spread of ~0.46 sd on the
published `paoe_per90` metric, close to the 0.5 sd floor DAOE's own
`competition_name` fix (D8, `train_daoe.py`) was already using to stay well
clear of. Mirroring that fix here -- `competition_name` one-hot, added to
PRIMARY and OPPORTUNITY only, never CROSS_ERA -- cuts the spread by roughly
39% with R^2 essentially unchanged and split-half stability *improving*
slightly, so there is no tradeoff on the standard metrics. It does **not**
move the winger over-prediction bias (`tests/test_paoe.py`'s
`test_residual_bias_within_sampling_noise_by_bucket`, `xfail(strict=True)`):
that bias is structural (also tested and unmoved against higher model
capacity and the excluded zone features) and stays recorded, not "fixed",
per `docs/methodology-paoe.md`.

**Fix round 1 (I1), 2026-07-30 review.** Two blockers found for Task 6, both
fixed here:

1. `build_design_matrix` used to encode a category outside `CATEGORY_VOCAB`
   as a silent all-zero one-hot block -- no error, no warning. Scoring
   Wyscout's `position_group`-shaped values (`DF`/`MD`/`FW`, none of which are
   StatsBomb `position_group` strings) against `CROSS_ERA`'s old
   `position_group` feature would have zero-filled every non-GK row's role
   block, a region the booster never saw in training, and produced a
   confident, silently wrong expectation for the entire cross-era number.
   `build_design_matrix` now raises `ValueError` naming the column and the
   offending values the moment it meets one.
2. Given (1), `CROSS_ERA`'s role feature had to change to something both
   providers can actually populate -- hence `coarse_role`.

**The one-hot column-order trap.** `build_design_matrix` expands categoricals
against a FIXED vocabulary (`CATEGORY_VOCAB`, the 6 position groups / 24
primary positions / 4 coarse roles observed in or derived from the StatsBomb
training corpus) rather than `pd.get_dummies` per input frame. A frame
missing a category -- or scoring a single row, or (Task 6) a different
provider's coding entirely -- reindexes onto the same columns with absent
categories filled 0, rather than silently producing a shifted or narrower
matrix that the booster would happily (and wrongly) score. A category
*outside* the vocabulary entirely (not merely absent from one frame) is a
different, more dangerous case and raises instead -- see fix round 1 above.

Design mirrors `train_vaep.py`: `GroupKFold`, early-stopped per-fold booster,
out-of-fold predictions pooled (not averaged) for the headline metrics, then a
final refit on every row at the mean best-iteration depth. Saved in LightGBM's
native text format, which survives library upgrades on a dependency pinned as
frozen (`socceraction==1.5.3`, see CLAUDE.md).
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

TARGET_COLUMN = "prog_value"
GROUP_COLUMN = "player_id"

# The single quantity this model may never see a component of. Kept here (not
# just in the test file) so it is visible right next to the feature lists it
# guards.
BANNED_TARGET_FEATURES = frozenset(
    {"prog_value", "prog_value_xt", "prog_count", "final_third_count", "box_entry_count"}
)
BANNED_IDENTITY_FEATURES = frozenset(
    {"player_id", "player_name", "team_id", "opponent_team_id", "game_id"}
)

# Mirrors models.build_player_base.POSITION_GROUPS exactly -- duplicated
# rather than imported so this module stays a light, independent leaf (same
# reasoning as models/progression.py's own literal FIELD_LENGTH/FIELD_WIDTH).
# tests/test_paoe_model.py cross-checks the two never drift apart.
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
# mirrors train_daoe.py's own COMPETITION_VALUES exactly (Phase 3 revisit).
# Note this is the scored set, not config.BACKBONE_TRAIN_POOL (the narrower set
# the value backbone is fitted on): a player can only carry a league feature for
# a competition that is actually in their rows.
COMPETITION_VALUES: tuple[str, ...] = tuple(
    sorted({target.competition_name for target in config.STATSBOMB_TARGETS})
)

# Fix round 1 (I1b): the shared coarse-role vocabulary CROSS_ERA uses instead
# of position_group. Derived empirically (2026-07-30 review) from the 733
# players with >=900 minutes in BOTH eras: CB->DF, CF->FW and GK->GK all
# agree 100%; CM->MD agrees 97.9%; FB->DF agrees 95.0%. **W is the noisy
# case**: StatsBomb's W splits 55.2% to Wyscout's MD and 42.5% to FW -- a
# genuine role-taxonomy disagreement, not a data error, so it is mapped to
# its plurality (MD) and Task 7 must report the cross-era correlation both
# overall and with W excluded.
COARSE_ROLE_MAP: dict[str, str] = {
    "GK": "GK",
    "CB": "DF",
    "FB": "DF",
    "CM": "MD",
    "W": "MD",
    "CF": "FW",
}
COARSE_ROLE_VALUES: tuple[str, ...] = tuple(sorted(set(COARSE_ROLE_MAP.values())))

ZONE_FEATURES: list[str] = [
    f"zone_{i:02d}" for i in range(config.ZONE_X_BANDS * config.ZONE_Y_LANES)
]

# --- the three feature sets --------------------------------------------------
# Phase 3 revisit: `competition_name` added here (PRIMARY, so OPPORTUNITY too,
# being PRIMARY's strict superset) -- see the module docstring's "Phase 3
# revisit" note. CROSS_ERA_FEATURES below explicitly excludes it again.
PRIMARY_FEATURES: list[str] = [
    "position_group", "primary_position", "competition_name",
    "own_possession_share", "own_field_tilt", "own_ppda", "own_block_height",
    "opp_possession_share", "opp_field_tilt", "opp_ppda", "opp_block_height",
    "is_home", "is_starter", "state_leading", "state_level", "state_trailing",
    "minutes",
]

OPPORTUNITY_FEATURES: list[str] = PRIMARY_FEATURES + ["touches"] + ZONE_FEATURES

# Fix round 1 (I1b): PRIMARY minus primary_position, AND position_group
# swapped for coarse_role (position_group itself does not transfer to
# Wyscout -- see COARSE_ROLE_MAP above). NOT a strict subset of
# PRIMARY_FEATURES any more, because coarse_role is a new, derived column;
# see test_cross_era_excludes_primary_position_and_uses_coarse_role.
#
# Phase 3 revisit: also excludes `competition_name`, deliberately -- CROSS_ERA
# is the one model scored against Wyscout 2017/18, a different provider's
# competition set entirely, so a StatsBomb Big-5 one-hot has no valid value to
# take there (see module docstring).
CROSS_ERA_FEATURES: list[str] = [
    "coarse_role" if f == "position_group" else f
    for f in PRIMARY_FEATURES
    if f not in ("primary_position", "competition_name")
]

FEATURE_SETS: dict[str, list[str]] = {
    "primary": PRIMARY_FEATURES,
    "opportunity": OPPORTUNITY_FEATURES,
    "cross_era": CROSS_ERA_FEATURES,
}

CATEGORY_VOCAB: dict[str, tuple[str, ...]] = {
    "position_group": POSITION_GROUP_VALUES,
    "primary_position": PRIMARY_POSITION_VALUES,
    "competition_name": COMPETITION_VALUES,
    "coarse_role": COARSE_ROLE_VALUES,
}

MODEL_PATHS: dict[str, Path] = {
    "primary": config.PAOE_MODEL_PRIMARY,
    "opportunity": config.PAOE_MODEL_OPPORTUNITY,
    "cross_era": config.PAOE_MODEL_CROSS_ERA,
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


def _coarse_role_series(rows: pd.DataFrame) -> pd.Series:
    """The `coarse_role` column CROSS_ERA conditions on: {GK, DF, MD, FW}.

    Used directly if `rows` already carries it (Task 6's Wyscout frames,
    where `role_code` is renamed to `coarse_role` before scoring -- Wyscout's
    own taxonomy already lives in this exact 4-value space). Derived from
    `position_group` via `COARSE_ROLE_MAP` if `rows` instead carries
    StatsBomb's 6-group taxonomy (training time, and any StatsBomb frame
    scored for comparison).
    """
    if "coarse_role" in rows.columns:
        return rows["coarse_role"]
    if "position_group" in rows.columns:
        return rows["position_group"].map(COARSE_ROLE_MAP)
    raise KeyError(
        "cannot derive 'coarse_role': rows has neither a 'coarse_role' nor a "
        "'position_group' column"
    )


def build_design_matrix(rows: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """One-hot-encode `rows` for `feature_set` onto a fixed column layout.

    Categorical features (`position_group`, `primary_position`, `coarse_role`)
    are expanded against `CATEGORY_VOCAB` -- the vocabulary observed in (or,
    for `coarse_role`, derived from) the StatsBomb training corpus -- rather
    than `pd.get_dummies` on `rows` itself. A category *absent* from `rows`
    (but still a member of the vocabulary) produces an all-zero column in its
    usual position rather than a narrower or reordered matrix: two frames
    built from this function always have identical `.columns`, in identical
    order, regardless of what each frame actually contains. This is what lets
    Task 6 reindex a new (and differently-populated) frame onto a saved
    column list and score it correctly.

    A value *outside* the vocabulary entirely is a different, more dangerous
    case (fix round 1, I1) and raises `ValueError` naming the column and the
    offending values, rather than silently encoding it as an all-zero block
    -- exactly what would otherwise happen scoring Wyscout's `position_group`-
    shaped values (`DF`/`MD`/`FW`) against a feature set built from
    StatsBomb's `position_group` vocabulary.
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
            values = _coarse_role_series(rows) if feature == "coarse_role" else rows[feature]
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


def train(feature_set: str) -> dict:
    """Train one feature set end to end: OOF metrics, final refit, saved booster.

    Returns a dict with `feature_names` (the exact, ordered design-matrix
    columns -- consumed by Task 6 to reindex new frames) plus per-fold and
    pooled out-of-fold metrics and gain-based feature importance.
    """
    print(f"\n=== training {feature_set} ===")
    df = pd.read_parquet(config.PROGRESSION_PARQUET)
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
        group_folds(groups, config.PAOE_CV_SPLITS), start=1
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

    return {
        "feature_set": feature_set,
        "n_rows": int(len(y)),
        "n_players": int(df[GROUP_COLUMN].nunique()),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "params": dict(LGBM_PARAMS),
        "final_n_estimators": n_estimators,
        "best_iterations": best_iterations,
        "folds": folds,
        "out_of_fold": pooled,
        "feature_importance_gain": [[name, gain] for name, gain in importance],
    }


def main() -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, dict] = {}
    feature_names: dict[str, list[str]] = {}

    for feature_set in ("primary", "opportunity", "cross_era"):
        result = train(feature_set)
        feature_names[feature_set] = result.pop("feature_names")
        metrics[feature_set] = result

    config.PAOE_METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"\nwrote {config.PAOE_METRICS_JSON}")
    config.PAOE_FEATURE_NAMES_JSON.write_text(json.dumps(feature_names, indent=2))
    print(f"wrote {config.PAOE_FEATURE_NAMES_JSON}")


if __name__ == "__main__":
    main()
