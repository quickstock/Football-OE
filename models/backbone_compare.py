"""Does holding the off-distribution matches out of the fit actually help?

The corpus covers 1,946 StatsBomb matches, but only 1,517 of them are the
regime we publish rankings for (Big-5 club football, 2015/16). The other 429 are
six international tournaments and the Indian Super League. Two defensible
choices:

  fitted  fit on the 1,517, score the rest      (config.BACKBONE_TRAIN_POOL)
  all     fit on all 1,946                      (more rows, mixed regimes)

Rather than argue it, measure it. Both models are evaluated on the SAME
held-out Big-5 games, so the comparison answers the only question that matters
here: which one prices Premier League and La Liga actions better?

The split is by game and is identical for both arms -- the held-out games are
removed from `all`'s training rows too, otherwise `all` would be scored on
matches it had trained on and would win by construction.

    .venv/bin/python models/backbone_compare.py

Writes models/artifacts/backbone_compare.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import backbone_frames as bf  # noqa: E402
from models import train_vaep  # noqa: E402

HOLDOUT_FRACTION = 0.20
SEED = 20260802
TARGETS = ("scores", "concedes")


def split_holdout(big5_game_ids: set[int]) -> tuple[set[int], set[int]]:
    """Deterministic game-level split of the Big-5 pool into fit / evaluate."""
    ordered = np.array(sorted(big5_game_ids))
    rng = np.random.default_rng(SEED)
    rng.shuffle(ordered)
    n_holdout = int(round(len(ordered) * HOLDOUT_FRACTION))
    holdout = set(int(g) for g in ordered[:n_holdout])
    return set(int(g) for g in ordered[n_holdout:]), holdout


def fit_model(matrix, y: np.ndarray, groups: np.ndarray, names: list[str]):
    """Fit one LGBM with early stopping, writing nothing to disk.

    Deliberately NOT train_vaep.train_target: that runs the full GroupKFold and
    saves over the shipping booster at config.VAEP_SCORES_MODEL. This is a
    measurement, so it must leave the published artifacts untouched.

    The early-stopping split is by GAME, like every other split in this project
    -- actions inside one match are far from independent, so a row-level split
    would leak and flatter both arms equally but meaninglessly.
    """
    import lightgbm as lgb

    unique = np.unique(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(unique)
    val_games = set(unique[: max(1, int(round(len(unique) * 0.10)))].tolist())
    is_val = np.fromiter((g in val_games for g in groups), bool, len(groups))

    model = lgb.LGBMClassifier(**train_vaep.LGBM_PARAMS)
    model.fit(
        matrix[~is_val],
        y[~is_val],
        eval_set=[(matrix[is_val], y[is_val])],
        eval_metric="binary_logloss",
        feature_name=names,
        callbacks=[
            lgb.early_stopping(train_vaep.EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    return model


def evaluate(model, matrix, meta, target: str) -> dict:
    predicted = model.predict_proba(matrix)[:, 1]
    actual = meta[target].to_numpy()
    base = float(actual.mean())
    return {
        "auc": float(roc_auc_score(actual, predicted)),
        "log_loss": float(log_loss(actual, predicted, labels=[0, 1])),
        "log_loss_baseline": float(
            log_loss(actual, np.full_like(predicted, base), labels=[0, 1])
        ),
        "brier": float(brier_score_loss(actual, predicted)),
        "brier_skill": float(
            1 - brier_score_loss(actual, predicted) / (base * (1 - base))
        ),
        "mean_predicted": float(predicted.mean()),
        "mean_observed": base,
    }


def main() -> None:
    provider = config.BACKBONE_TRAIN_PROVIDER
    big5 = bf.backbone_train_game_ids()
    fit_ids, holdout_ids = split_holdout(big5)

    games = bf.load_games(provider=provider)
    all_ids = set(games["game_id"].astype(int))
    # `all` gets every game EXCEPT the held-out Big-5 ones. Leaving them in
    # would let it train on its own evaluation set.
    all_fit_ids = all_ids - holdout_ids

    print(f"Big-5 pool          {len(big5):,} games")
    print(f"  fit arm 'fitted'  {len(fit_ids):,} games")
    print(f"  fit arm 'all'     {len(all_fit_ids):,} games "
          f"(+{len(all_fit_ids) - len(fit_ids):,} off-distribution)")
    print(f"  holdout (Big-5)   {len(holdout_ids):,} games, both arms\n")

    eval_matrix, eval_meta, _ = train_vaep.load_training_matrix(provider, holdout_ids)

    results: dict = {
        "seed": SEED,
        "holdout_fraction": HOLDOUT_FRACTION,
        "n_holdout_games": len(holdout_ids),
        "n_fit_games": {"fitted": len(fit_ids), "all": len(all_fit_ids)},
        "arms": {},
    }

    models: dict[str, dict] = {"fitted": {}, "all": {}}
    for arm, ids in (("fitted", fit_ids), ("all", all_fit_ids)):
        matrix, meta, names = train_vaep.load_training_matrix(provider, ids)
        arm_result = {}
        groups = meta["game_id"].to_numpy()
        for target in TARGETS:
            print(f"[{arm}] training {target} on {matrix.shape[0]:,} rows ...")
            model = fit_model(matrix, meta[target].to_numpy(), groups, names)
            models[arm][target] = model
            arm_result[target] = evaluate(model, eval_matrix, eval_meta, target)
            m = arm_result[target]
            print(f"[{arm}] {target}: AUC {m['auc']:.4f}  "
                  f"log-loss {m['log_loss']:.5f} (baseline {m['log_loss_baseline']:.5f})  "
                  f"Brier skill {m['brier_skill']:.4f}")
        results["arms"][arm] = arm_result
        del matrix, meta

    # Calibration of EACH ARM on each held-out regime.
    #
    # The paper's central claim was previously an inference: that pooling would
    # absorb a miscalibrated regime's base rate and hide it. That is a reasoned
    # mechanism, not a measurement, and a reviewer is entitled to say so. This
    # measures it: the pooled arm trains ON the off-distribution regimes, so if
    # the mechanism is real its calibration there should be near 1 while the
    # fitted arm's stays badly off.
    print("\ncalibration of each arm, by regime")
    games_all = bf.load_games(provider=provider)
    regime_of = {}
    fitted_comps = set(config.BACKBONE_TRAIN_COMPETITIONS)
    for gid, comp in zip(games_all["game_id"].astype(int), games_all["competition_name"]):
        regime_of[gid] = (
            "fitted_big5_club" if comp in fitted_comps
            else "heldout_isl" if comp == "Indian Super league"
            else "heldout_tournament"
        )
    regime_calibration: dict = {}
    for regime in ("fitted_big5_club", "heldout_tournament", "heldout_isl"):
        ids = {g for g, r in regime_of.items() if r == regime}
        # For the fitted regime use only the held-out games, so neither arm is
        # scored on its own training data.
        if regime == "fitted_big5_club":
            ids &= holdout_ids
        matrix, meta, _ = train_vaep.load_training_matrix(provider, ids)
        entry = {"n_games": int(meta.game_id.nunique()), "n_actions": int(len(meta))}
        for target in TARGETS:
            observed = float(meta[target].mean())
            entry[target] = {"observed": observed}
            for arm in ("fitted", "all"):
                pred = float(models[arm][target].predict_proba(matrix)[:, 1].mean())
                entry[target][arm] = {
                    "predicted": pred,
                    "ratio_predicted_over_observed": pred / observed if observed else None,
                }
        regime_calibration[regime] = entry
        f_s = entry["scores"]["fitted"]["ratio_predicted_over_observed"]
        a_s = entry["scores"]["all"]["ratio_predicted_over_observed"]
        f_c = entry["concedes"]["fitted"]["ratio_predicted_over_observed"]
        a_c = entry["concedes"]["all"]["ratio_predicted_over_observed"]
        print(f"  {regime:<20} scores: fitted {f_s:.4f}  pooled {a_s:.4f}   "
              f"concedes: fitted {f_c:.4f}  pooled {a_c:.4f}")
        del matrix, meta
    results["calibration_by_regime_by_arm"] = regime_calibration

    verdict = {}
    for target in TARGETS:
        a = results["arms"]["fitted"][target]
        b = results["arms"]["all"][target]
        verdict[target] = {
            "auc_delta_all_minus_fitted": b["auc"] - a["auc"],
            "log_loss_delta_all_minus_fitted": b["log_loss"] - a["log_loss"],
            "better": "all" if b["auc"] > a["auc"] else "fitted",
        }
    results["verdict"] = verdict

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.ARTIFACTS_DIR / "backbone_compare.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    for target, v in verdict.items():
        print(f"  {target}: AUC delta (all - fitted) {v['auc_delta_all_minus_fitted']:+.5f} "
              f"-> {v['better']} is better on held-out Big-5")


if __name__ == "__main__":
    main()
