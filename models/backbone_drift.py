"""Quantify cross-provider drift in the backbone's action values.

Phase 3's cross-era validation applies a 2015/16-trained expectation to Wyscout
2017/18, so we need to know how much of any difference is provider artefact
rather than real football. Two independent readings:

* **Transfer drift** - the StatsBomb-trained VAEP models applied to Wyscout,
  compared against their StatsBomb distribution with two-sample KS tests. This is
  the number Phase 3 actually depends on.
* **Native-fit drift** - a Wyscout-native xT grid correlated against the
  StatsBomb one. xT fits in a second, so this is nearly free, and it separates
  "the model mis-fires on Wyscout" from "the underlying annotation differs".

Expect drift and document it. Action density already differs ~58% between the
providers (StatsBomb ~2,003 actions/game vs Wyscout ~1,270), so per-action
distributions are the comparable unit, never per-game counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import train_xt  # noqa: E402

DRIFT_JSON = config.ARTIFACTS_DIR / "backbone_drift.json"
VALUE_COLUMNS = ["vaep_value", "offensive_value", "defensive_value", "xt_value"]
COMPARED_TYPES = ["pass", "cross", "dribble", "shot", "interception", "tackle", "clearance"]
KS_SAMPLE = 200_000


def _ks(left: np.ndarray, right: np.ndarray, seed: int = 42) -> dict:
    """Two-sample KS on capped samples - the full 3.1M x 2.5M comparison is both
    slow and guaranteed 'significant', so the statistic is what we report."""
    rng = np.random.default_rng(seed)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if len(left) > KS_SAMPLE:
        left = rng.choice(left, KS_SAMPLE, replace=False)
    if len(right) > KS_SAMPLE:
        right = rng.choice(right, KS_SAMPLE, replace=False)
    result = ks_2samp(left, right)
    return {
        "n_statsbomb": int(len(left)),
        "n_wyscout": int(len(right)),
        "ks_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "mean_statsbomb": float(left.mean()),
        "mean_wyscout": float(right.mean()),
        "std_statsbomb": float(left.std()),
        "std_wyscout": float(right.std()),
    }


def value_drift() -> dict:
    values = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "type_name"] + VALUE_COLUMNS,
    )
    statsbomb = values[values["provider"] == "statsbomb"]
    wyscout = values[values["provider"] == "wyscout"]
    print(f"statsbomb {len(statsbomb):,} rows | wyscout {len(wyscout):,} rows")

    overall = {
        column: _ks(statsbomb[column].to_numpy(), wyscout[column].to_numpy())
        for column in VALUE_COLUMNS
    }
    by_type = {}
    for action_type in COMPARED_TYPES:
        left = statsbomb.loc[statsbomb["type_name"] == action_type, "vaep_value"]
        right = wyscout.loc[wyscout["type_name"] == action_type, "vaep_value"]
        if len(left) < 1000 or len(right) < 1000:
            continue
        by_type[action_type] = _ks(left.to_numpy(), right.to_numpy())
    for column, stats in overall.items():
        print(f"  {column:18s} KS {stats['ks_statistic']:.4f} "
              f"mean {stats['mean_statsbomb']:+.5f} vs {stats['mean_wyscout']:+.5f}")
    return {"overall": overall, "by_action_type": by_type}


def native_xt_drift() -> dict:
    """Fit a Wyscout-native xT grid and correlate it with the StatsBomb one."""
    statsbomb_grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    wyscout_actions = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=train_xt.FIT_COLUMNS,
        filters=[("provider", "==", "wyscout")],
    )
    train_xt.assert_acting_frame(wyscout_actions, provider="wyscout")
    wyscout_grid = train_xt.fit_grid(wyscout_actions).xT
    left, right = statsbomb_grid.ravel(), wyscout_grid.ravel()
    diagnostics = train_xt.grid_diagnostics(wyscout_grid)
    print(f"  wyscout-native xT: monotone {diagnostics['monotone_increasing_in_x']} "
          f"max {diagnostics['max']:.5f}")
    return {
        "wyscout_grid_diagnostics": diagnostics,
        "pearson_vs_statsbomb": float(pearsonr(left, right).statistic),
        "spearman_vs_statsbomb": float(spearmanr(left, right).statistic),
        "level_ratio_wyscout_over_statsbomb": float(right.mean() / left.mean()),
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"transfer": value_drift(), "native_xt": native_xt_drift()}
    DRIFT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"wrote {DRIFT_JSON}")


if __name__ == "__main__":
    main()
