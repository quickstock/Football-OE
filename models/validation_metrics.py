"""Persist the validation figures the papers and the site quote.

Every number a paper claims must map to a committed file. Split-half
reliability, the cross-era correlation, calibration by regime and the Kante
ground-truth ranks were computed only inside tests, so they reached prose as
stdout that nobody could diff. That is exactly how PAOE's bad-control R2 drifted
from 0.539/0.397 to a quoted 0.538/0.396: a number with no artifact behind it.

Writes models/artifacts/validation_metrics.json.

    .venv/bin/python models/validation_metrics.py

GRAIN. Everything here is computed at the season grain -- (player_id,
competition_name, season_name) -- and the reliability figures are additionally
scoped to the PUBLISHED cohort by default.

That is not a detail. Reliability was previously measured per PLAYER over the
whole corpus: `qualifying_ids = set(season["player_id"])` against a frame holding
all 1,946 StatsBomb games. For the ~750 players who appear in more than one
competition, the odd/even halves interleaved Big-5 2015/16 with World Cup
2018-2024 and Indian Super League 2021/22 matches. The published metric is a
2015/16 Premier League and La Liga figure, so the reliability that supports it
has to be measured on that football. `--compare-grain` reports both so the
difference is visible rather than assumed away.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import build_paoe  # noqa: E402

SEASON_KEYS = list(build_paoe.SEASON_KEYS)
OUT = config.ARTIFACTS_DIR / "validation_metrics.json"


def _published_keys() -> set[tuple]:
    return {(t.competition_name, t.season_name) for t in config.RANKING_TARGETS}


def _per90(actual: np.ndarray, expected: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """Guarded per-90: minutes==0 is a documented hazard on both providers."""
    return np.where(minutes > 0, (actual - expected) / minutes * 90.0, np.nan)


def split_half(
    matches: pd.DataFrame,
    actual_col: str,
    expected_col: str,
    keys: list[str] = None,
) -> dict:
    """Odd/even split-half reliability at the given grain.

    Each unit's own matches are ordered chronologically and alternated (1st, 3rd,
    5th ... vs 2nd, 4th, 6th ...) rather than split on a global game_id parity,
    so every unit contributes to both halves whatever fixtures it happened to
    play.
    """
    keys = keys or SEASON_KEYS
    df = matches.sort_values([*keys, "game_date", "game_id"], kind="mergesort").copy()
    df["match_index"] = df.groupby(keys).cumcount()
    df["half"] = np.where(df["match_index"] % 2 == 0, "odd", "even")

    agg = (
        df.groupby([*keys, "half"])
        .agg(
            actual_sum=(actual_col, "sum"),
            expected_sum=(expected_col, "sum"),
            minutes_sum=("minutes", "sum"),
        )
        .reset_index()
    )
    wide = agg.pivot(index=keys, columns="half", values=["actual_sum", "expected_sum", "minutes_sum"])
    wide.columns = [f"{col}_{half}" for col, half in wide.columns]
    wide = wide.dropna()
    wide = wide[(wide["minutes_sum_odd"] > 0) & (wide["minutes_sum_even"] > 0)]
    if len(wide) < 30:
        raise ValueError(f"only {len(wide)} units with two usable halves -- refusing to report r")

    odd = _per90(
        wide["actual_sum_odd"].to_numpy(), wide["expected_sum_odd"].to_numpy(),
        wide["minutes_sum_odd"].to_numpy(),
    )
    even = _per90(
        wide["actual_sum_even"].to_numpy(), wide["expected_sum_even"].to_numpy(),
        wide["minutes_sum_even"].to_numpy(),
    )
    return {
        "n": int(len(wide)),
        "pearson": float(pearsonr(odd, even)[0]),
        "spearman": float(spearmanr(odd, even)[0]),
    }


def raw_rate_split_half(matches: pd.DataFrame, actual_col: str, keys: list[str] = None) -> dict:
    """Split-half of the RAW per-90 rate, the ceiling an over-expected metric
    is measured against: subtracting a prediction can only remove variance."""
    zeros = matches.assign(_zero=0.0)
    return split_half(zeros, actual_col, "_zero", keys)


def _load_paoe_matches() -> pd.DataFrame:
    boosters = build_paoe.load_boosters()
    m = pd.read_parquet(config.PROGRESSION_PARQUET)
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "game_date"])
    m = m.merge(games, on="game_id", how="left", validate="many_to_one")
    for name in ("primary", "opportunity"):
        m[f"expected_{name}"] = build_paoe._predict(m, name, boosters[name])
    return m


def _load_daoe_matches() -> pd.DataFrame:
    import lightgbm as lgb

    from models import train_daoe

    m = pd.read_parquet(config.DEFENSIVE_PARQUET)
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "game_date"])
    m = m.merge(games, on="game_id", how="left", validate="many_to_one")
    booster = lgb.Booster(model_file=str(config.DAOE_MODEL))
    X = train_daoe.build_design_matrix(m, "primary")
    m["expected"] = booster.predict(X)
    return m


def _scope(matches: pd.DataFrame, published_only: bool) -> pd.DataFrame:
    if not published_only:
        return matches
    keys = _published_keys()
    mask = [
        (c, s) in keys
        for c, s in zip(matches["competition_name"], matches["season_name"])
    ]
    return matches[mask]


def _qualifying(matches: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Keep only season-units clearing the minutes bar, at the season grain."""
    totals = matches.groupby(SEASON_KEYS)["minutes"].sum()
    keep = set(totals[totals >= threshold].index)
    mask = [tuple(k) in keep for k in matches[SEASON_KEYS].itertuples(index=False, name=None)]
    return matches[mask]


def calibration_by_regime() -> dict:
    """Predicted vs observed on data the backbone never saw.

    The transferable result: an aggregate score can look fine while a subgroup
    is badly miscalibrated, and only holding out and checking BY REGIME shows it.
    """
    labels = pd.read_parquet(
        config.VAEP_FEATURES_DIR / "statsbomb.parquet",
        columns=["game_id", "action_id", "scores", "concedes"],
    )
    values = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["game_id", "action_id", "p_scores", "p_concedes", "provider"],
    )
    values = values[values["provider"] == "statsbomb"].drop(columns="provider")
    d = labels.merge(values, on=["game_id", "action_id"], how="inner")
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "competition_name"])
    d = d.merge(games, on="game_id")

    fitted = set(config.BACKBONE_TRAIN_COMPETITIONS)
    d["regime"] = np.where(
        d["competition_name"].isin(fitted),
        "fitted_big5_club",
        np.where(d["competition_name"] == "Indian Super league", "heldout_isl", "heldout_tournament"),
    )

    out = {"by_regime": {}, "by_competition": {}}
    for regime, g in d.groupby("regime"):
        entry = {"n_actions": int(len(g)), "n_games": int(g["game_id"].nunique())}
        for target, pred_col in (("scores", "p_scores"), ("concedes", "p_concedes")):
            pred, obs = float(g[pred_col].mean()), float(g[target].mean())
            entry[target] = {
                "predicted": pred,
                "observed": obs,
                "ratio_predicted_over_observed": pred / obs if obs else None,
            }
        out["by_regime"][regime] = entry
    for competition, g in d.groupby("competition_name"):
        pred, obs = float(g["p_scores"].mean()), float(g["scores"].mean())
        out["by_competition"][competition] = {
            "n_games": int(g["game_id"].nunique()),
            "scores": {
                "predicted": pred,
                "observed": obs,
                "ratio_predicted_over_observed": pred / obs if obs else None,
            },
        }
    return out


def kante_ground_truth() -> dict:
    """The strongest available ground truth, as ranks rather than prose.

    The site hard-coded "1st of 86 ... 4th on pressures" and both figures went
    stale when the corpus changed (1 of 85, 3rd). Published as data so the page
    cannot drift from it again.
    """
    daoe = pd.read_parquet(config.DAOE_SEASON_PARQUET)
    defensive = pd.read_parquet(config.DEFENSIVE_PARQUET)
    names = pd.read_parquet(
        config.PLAYER_BASE_PARQUET, columns=["player_id", "player_name"]
    ).drop_duplicates("player_id")

    competition, season, group = "Premier League", "2015/2016", "CM"
    cohort = daoe[
        (daoe["competition_name"] == competition)
        & (daoe["season_name"] == season)
        & (daoe["position_group"] == group)
    ]
    matches = defensive[
        (defensive["competition_name"] == competition)
        & (defensive["season_name"] == season)
    ].merge(names, on="player_id")
    matches = matches[matches["player_id"].isin(set(cohort["player_id"]))]

    totals = matches.groupby("player_id").agg(
        minutes=("minutes", "sum"),
        def_actions=("def_actions", "sum"),
        pressures=("pressures", "sum"),
    )
    totals["all_eight_per90"] = totals["def_actions"] / totals["minutes"] * 90
    totals["pressures_per90"] = totals["pressures"] / totals["minutes"] * 90
    daoe_indexed = cohort.set_index("player_id")

    kante_ids = [
        pid for pid, name in zip(names["player_id"], names["player_name"])
        if "Kant" in str(name) and pid in totals.index
    ]
    if len(kante_ids) != 1:
        raise ValueError(f"expected exactly one Kante in the cohort, found {kante_ids}")
    kante = kante_ids[0]

    def rank_of(series: pd.Series, player_id: int) -> int:
        return int(series.rank(ascending=False, method="min").loc[player_id])

    return {
        "player_id": int(kante),
        "cohort": f"{competition} {season} central midfielders, >= {config.DAOE_MIN_MINUTES} min",
        "cohort_size": int(len(cohort)),
        "daoe_per90": {
            "rank": rank_of(daoe_indexed["daoe_per90"], kante),
            "value": float(daoe_indexed.loc[kante, "daoe_per90"]),
            "percentile_competition": float(daoe_indexed.loc[kante, "percentile_competition"]),
        },
        "raw_all_eight_per90": {
            "rank": rank_of(totals["all_eight_per90"], kante),
            "value": float(totals.loc[kante, "all_eight_per90"]),
        },
        "raw_pressures_per90": {
            "rank": rank_of(totals["pressures_per90"], kante),
            "value": float(totals.loc[kante, "pressures_per90"]),
        },
    }


def cross_era() -> dict:
    """StatsBomb Big-5 2015/16 against Wyscout 2017/18, matched on accent-folded
    full name, one row per player (biggest league by minutes)."""
    import unicodedata

    def fold(name: str) -> str:
        decomposed = unicodedata.normalize("NFKD", str(name))
        stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
        return " ".join(stripped.replace("-", " ").lower().split())

    season = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    sb = season[
        (season["provider"] == "statsbomb")
        & (season["competition_name"].isin(config.BACKBONE_TRAIN_COMPETITIONS))
        & (season["season_name"] == "2015/2016")
    ].sort_values("minutes", ascending=False).drop_duplicates("player_id").copy()
    wy = season[season["provider"] == "wyscout"].sort_values(
        "minutes", ascending=False
    ).drop_duplicates("player_id").copy()
    sb["norm"] = sb["player_name"].map(fold)
    wy["norm"] = wy["player_name_full"].map(fold)
    sb = sb[~sb["norm"].duplicated(keep=False)]
    wy = wy[~wy["norm"].duplicated(keep=False)]
    merged = sb.merge(wy, on="norm", suffixes=("_sb", "_wy"))

    out = {
        "n_statsbomb_qualifying": int(len(sb)),
        "n_wyscout_qualifying": int(len(wy)),
        "n_matched": int(len(merged)),
        "pearson": float(pearsonr(merged["paoe_cross_era_per90_sb"], merged["paoe_cross_era_per90_wy"])[0]),
        "spearman": float(spearmanr(merged["paoe_cross_era_per90_sb"], merged["paoe_cross_era_per90_wy"])[0]),
    }
    no_w = merged[merged["position_group_sb"] != "W"]
    out["excluding_wingers"] = {
        "n_matched": int(len(no_w)),
        "pearson": float(pearsonr(no_w["paoe_cross_era_per90_sb"], no_w["paoe_cross_era_per90_wy"])[0]),
    }
    return out


def reliability(compare_grain: bool) -> dict:
    paoe = _load_paoe_matches()
    daoe = _load_daoe_matches()

    out: dict = {}
    for scope_name, published_only in (("published_cohort", True), ("all_qualifying", False)):
        p = _qualifying(_scope(paoe, published_only), config.PAOE_MIN_MINUTES)
        d = _qualifying(_scope(daoe, published_only), config.DAOE_MIN_MINUTES)
        out[scope_name] = {
            "paoe_primary": split_half(p, "prog_value", "expected_primary"),
            "paoe_opportunity": split_half(p, "prog_value", "expected_opportunity"),
            "paoe_raw_ceiling": raw_rate_split_half(p, "prog_value"),
            "daoe_primary": split_half(d, "def_actions", "expected"),
            "daoe_raw_ceiling": raw_rate_split_half(d, "def_actions"),
        }

    if compare_grain:
        # The superseded measurement: grouped by player over the WHOLE corpus, so
        # a player's halves interleave competitions and eras.
        out["superseded_player_grain_whole_corpus"] = {
            "note": (
                "grouped by player_id over all 1,946 StatsBomb games; for the ~750 "
                "players appearing in more than one competition the halves mix "
                "Big-5 2015/16 with tournaments 2018-2024 and the ISL 2021/22"
            ),
            "paoe_primary": split_half(
                _qualifying(paoe, config.PAOE_MIN_MINUTES), "prog_value",
                "expected_primary", keys=["player_id"],
            ),
            "daoe_primary": split_half(
                _qualifying(daoe, config.DAOE_MIN_MINUTES), "def_actions",
                "expected", keys=["player_id"],
            ),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-compare-grain", action="store_true",
        help="skip the superseded player-grain measurement kept for comparison",
    )
    args = parser.parse_args()

    payload = {
        "grain": SEASON_KEYS,
        "published_cohort": sorted(f"{c} {s}" for c, s in _published_keys()),
        "minutes_threshold": {
            "paoe": config.PAOE_MIN_MINUTES,
            "daoe": config.DAOE_MIN_MINUTES,
        },
        "reliability": reliability(not args.no_compare_grain),
        "cross_era": cross_era(),
        "calibration_by_regime": calibration_by_regime(),
        "kante_ground_truth": kante_ground_truth(),
    }
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")

    r = payload["reliability"]
    print("\nreliability, published cohort (PL + La Liga 2015/16):")
    for k, v in r["published_cohort"].items():
        print(f"  {k:<18} r={v['pearson']:.4f}  rho={v['spearman']:.4f}  n={v['n']:,}")
    if "superseded_player_grain_whole_corpus" in r:
        print("\nsuperseded (player grain, whole corpus) for comparison:")
        for k in ("paoe_primary", "daoe_primary"):
            v = r["superseded_player_grain_whole_corpus"][k]
            print(f"  {k:<18} r={v['pearson']:.4f}  n={v['n']:,}")
    ce = payload["cross_era"]
    print(f"\ncross-era: r={ce['pearson']:.4f} over {ce['n_matched']} players")
    print("\ncalibration by regime (predicted / observed):")
    for regime, e in payload["calibration_by_regime"]["by_regime"].items():
        print(f"  {regime:<20} scores {e['scores']['ratio_predicted_over_observed']:.4f}   "
              f"concedes {e['concedes']['ratio_predicted_over_observed']:.4f}")
    k = payload["kante_ground_truth"]
    print(f"\nKante, {k['cohort_size']} PL central midfielders: "
          f"DAOE {k['daoe_per90']['rank']}, raw all-eight {k['raw_all_eight_per90']['rank']}, "
          f"pressures {k['raw_pressures_per90']['rank']}")


if __name__ == "__main__":
    main()
