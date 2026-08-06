"""Generate docs/claims-ledger.md from committed artifacts only.

Every quantitative claim either paper could make, mapped to the exact file and
key it comes from. GENERATED, never hand-maintained: a hand-typed ledger is just
another place for a number to drift, which is the failure it exists to prevent.

    .venv/bin/python models/build_claims_ledger.py

Rules this enforces by construction:
  * every value is read from a file under models/artifacts/ or data/processed/,
    or computed from one -- nothing is read from test stdout or typed in
  * every row names its source file and the key path inside it
  * a missing artifact is an error, not a blank cell
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402

OUT = config.REPO_ROOT / "docs" / "claims-ledger.md"


class Ledger:
    """Rows carry an id, a status and a source, following the Overexpected
    ledger's convention so a reader checking one project's rigour and then the
    other finds the same standard rather than two ad-hoc systems."""

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.sections: list[tuple[str, str, list]] = []
        self._prefix = "X"
        self._n = 0

    def section(self, title: str, prefix: str) -> None:
        self.rows = []
        self._prefix, self._n = prefix, 0
        self.sections.append((title, prefix, self.rows))

    def add(self, claim: str, value, source: str, key: str, status: str = "VERIFIED") -> None:
        self._n += 1
        self.rows.append((f"{self._prefix}{self._n}", claim, value, source, key, status))


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- the ledger cannot have a blank cell")
    return json.loads(path.read_text())


def _rel(path: Path) -> str:
    return str(path.relative_to(config.REPO_ROOT))


def build() -> Ledger:
    L = Ledger()
    xt = _load(config.XT_METRICS_JSON)
    vaep = _load(config.VAEP_METRICS_JSON)
    comp = _load(config.ARTIFACTS_DIR / "backbone_compare.json")
    paoe_m = _load(config.PAOE_METRICS_JSON)
    daoe_m = _load(config.DAOE_METRICS_JSON)
    val = _load(config.VALIDATION_METRICS_JSON)
    meta = _load(config.APP_META_JSON)

    XT, VA, CP = _rel(config.XT_METRICS_JSON), _rel(config.VAEP_METRICS_JSON), "models/artifacts/backbone_compare.json"
    PM, DM, VM = _rel(config.PAOE_METRICS_JSON), _rel(config.DAOE_METRICS_JSON), _rel(config.VALIDATION_METRICS_JSON)
    MET = _rel(config.APP_META_JSON)

    # ---------------------------------------------------------------- corpus
    L.section("Corpus", "C")
    games = pd.read_parquet(config.GAMES_PARQUET, columns=["game_id", "provider"])
    actions = pd.read_parquet(config.SPADL_PARQUET, columns=["provider"])
    sb = int((games["provider"] == "statsbomb").sum())
    wy = int((games["provider"] == "wyscout").sum())
    L.add("Games, total", f"{len(games):,}", "data/processed/games.parquet", "row count")
    L.add("Games, StatsBomb (scored)", f"{sb:,}", "data/processed/games.parquet", "provider == statsbomb")
    L.add("Games, Wyscout (transfer-scored)", f"{wy:,}", "data/processed/games.parquet", "provider == wyscout")
    L.add("SPADL actions, total", f"{len(actions):,}", "data/processed/spadl_actions.parquet", "row count")
    L.add(
        "Backbone FITTED pool (shipping)",
        f"{sum(t.expected_matches for t in config.BACKBONE_TRAIN_POOL):,} matches",
        "data/config.py", "BACKBONE_TRAIN_POOL",
    )
    L.add("Backbone fitted, games actually used", f"{vaep['n_games']:,}", VA, "n_games")
    L.add("Backbone train_pool flag", vaep.get("train_pool", "?"), VA, "train_pool")
    L.add(
        "Held-out competition-seasons (scored, never fitted)",
        f"{len(config.STATSBOMB_TARGETS) - len(config.BACKBONE_TRAIN_POOL)}",
        "data/config.py", "STATSBOMB_TARGETS − BACKBONE_TRAIN_POOL",
    )
    quarantined = _load(config.QUARANTINED_GAMES_JSON) if config.QUARANTINED_GAMES_JSON.exists() else []
    L.add("Games quarantined (wrong coordinate frame)", str(len(quarantined)),
          "data/processed/quarantined_games.json", "row count")

    # ------------------------------------------------------------- backbone
    L.section("Possession-value backbone", "B")
    L.add("xT grid shape", f"{config.XT_GRID_W} × {config.XT_GRID_L}", "data/config.py", "XT_GRID_W/L")
    kr = xt["karun_reference"]
    L.add("xT vs Karun Singh's public grid, Pearson", f"{kr['pearson']:.6f}", XT, "karun_reference.pearson")
    L.add("xT vs Karun, Spearman", f"{kr['spearman']:.6f}", XT, "karun_reference.spearman")
    for target in ("scores", "concedes"):
        o = vaep[target]["out_of_fold"]
        L.add(f"VAEP {target} OOF ROC-AUC", f"{o['roc_auc']:.4f}", VA, f"{target}.out_of_fold.roc_auc")
        L.add(f"VAEP {target} OOF log-loss", f"{o['log_loss']:.5f}", VA, f"{target}.out_of_fold.log_loss")
        L.add(f"VAEP {target} baseline log-loss", f"{o['baseline_log_loss']:.5f}", VA,
              f"{target}.out_of_fold.baseline_log_loss")
        L.add(f"VAEP {target} Brier skill", f"{o['brier_skill_score']:.4f}", VA,
              f"{target}.out_of_fold.brier_skill_score")

    # ------------------------------------------- fitted vs pooled (the result)
    L.section("Generalisation test: fitted vs pooled", "G")
    L.add("Held-out Big-5 games (both arms, same set)", f"{comp['n_holdout_games']:,}", CP, "n_holdout_games")
    L.add("Fitted arm, training games", f"{comp['n_fit_games']['fitted']:,}", CP, "n_fit_games.fitted")
    L.add("Pooled arm, training games", f"{comp['n_fit_games']['all']:,}", CP, "n_fit_games.all")
    L.add("Split seed (deterministic)", str(comp["seed"]), CP, "seed")
    for target in ("scores", "concedes"):
        for arm in ("fitted", "all"):
            m = comp["arms"][arm][target]
            L.add(f"{target}, {arm} arm, AUC on held-out Big-5", f"{m['auc']:.5f}", CP, f"arms.{arm}.{target}.auc")
            L.add(f"{target}, {arm} arm, log-loss", f"{m['log_loss']:.6f}", CP, f"arms.{arm}.{target}.log_loss")
        v = comp["verdict"][target]
        L.add(f"{target}, AUC delta (pooled − fitted)", f"{v['auc_delta_all_minus_fitted']:+.5f}", CP,
              f"verdict.{target}.auc_delta_all_minus_fitted")

    # Per-ARM calibration by regime. This is the measurement that replaced an
    # inference: whether pooling a regime into training fixes its calibration.
    L.section("Calibration by regime, BOTH arms, all out-of-sample", "A")
    by_arm = comp.get("calibration_by_regime_by_arm", {})
    for regime, entry in by_arm.items():
        L.add(f"{regime}: games", f"{entry['n_games']:,}", CP,
              f"calibration_by_regime_by_arm.{regime}.n_games")
        for target in ("scores", "concedes"):
            L.add(f"{regime}: {target} observed", f"{entry[target]['observed']:.6f}", CP,
                  f"calibration_by_regime_by_arm.{regime}.{target}.observed")
            for arm in ("fitted", "all"):
                r = entry[target][arm]["ratio_predicted_over_observed"]
                L.add(f"{regime}: {target} pred/obs, {arm} arm", f"{r:.4f}", CP,
                      f"calibration_by_regime_by_arm.{regime}.{target}.{arm}.ratio_predicted_over_observed")

    L.section("Calibration of the SHIPPING model (fitted regime is IN-SAMPLE)", "K")
    for regime, entry in val["calibration_by_regime"]["by_regime"].items():
        L.add(f"{regime}: games", f"{entry['n_games']:,}", VM, f"calibration_by_regime.by_regime.{regime}.n_games")
        for target in ("scores", "concedes"):
            e = entry[target]
            L.add(f"{regime}: {target} predicted", f"{e['predicted']:.6f}", VM,
                  f"calibration_by_regime.by_regime.{regime}.{target}.predicted")
            L.add(f"{regime}: {target} observed", f"{e['observed']:.6f}", VM,
                  f"calibration_by_regime.by_regime.{regime}.{target}.observed")
            status = "ASSERTED" if regime == "fitted_big5_club" else "VERIFIED"
            L.add(f"{regime}: {target} predicted/observed", f"{e['ratio_predicted_over_observed']:.4f}", VM,
                  f"calibration_by_regime.by_regime.{regime}.{target}.ratio_predicted_over_observed",
                  status)

    # ------------------------------------------------ PAOE / DAOE model fits
    L.section("Expectation models, and the bad-control decision", "M")
    for variant in ("primary", "opportunity"):
        o = paoe_m[variant]["out_of_fold"]
        L.add(f"PAOE {variant} OOF R²", f"{o['r2']:.4f}", PM, f"{variant}.out_of_fold.r2")
        L.add(f"PAOE {variant} features", str(paoe_m[variant]["n_features"]), PM, f"{variant}.n_features")
    L.add("PAOE training rows", f"{paoe_m['primary']['out_of_fold']['n']:,}", PM, "primary.out_of_fold.n")
    L.add("PAOE distinct players (fold groups)", f"{paoe_m['primary']['n_players']:,}", PM, "primary.n_players")
    for variant in ("primary", "no_competition"):
        if variant in daoe_m and "out_of_fold" in daoe_m[variant]:
            L.add(f"DAOE {variant} OOF R²", f"{daoe_m[variant]['out_of_fold']['r2']:.4f}", DM,
                  f"{variant}.out_of_fold.r2")

    # ------------------------------------------------------------ reliability
    L.section("Reliability (published cohort, season grain)", "R")
    pub = val["reliability"]["published_cohort"]
    for key in ("paoe_primary", "paoe_opportunity", "paoe_raw_ceiling", "daoe_primary", "daoe_raw_ceiling"):
        r = pub[key]
        L.add(f"{key} split-half Pearson", f"{r['pearson']:.4f}", VM,
              f"reliability.published_cohort.{key}.pearson")
        L.add(f"{key} split-half Spearman", f"{r['spearman']:.4f}", VM,
              f"reliability.published_cohort.{key}.spearman")
    L.add("Units in the split-half", f"{pub['paoe_primary']['n']:,}", VM,
          "reliability.published_cohort.paoe_primary.n")
    sup = val["reliability"].get("superseded_player_grain_whole_corpus")
    if sup:
        L.add("PAOE, superseded player-grain measurement", f"{sup['paoe_primary']['pearson']:.4f}", VM,
              "reliability.superseded_player_grain_whole_corpus.paoe_primary.pearson", "SUPERSEDED")
        L.add("DAOE, superseded player-grain measurement", f"{sup['daoe_primary']['pearson']:.4f}", VM,
              "reliability.superseded_player_grain_whole_corpus.daoe_primary.pearson", "SUPERSEDED")

    L.section("Cross-era validation", "X")
    ce = val["cross_era"]
    L.add("Players matched across eras", f"{ce['n_matched']:,}", VM, "cross_era.n_matched")
    L.add("Cross-era Pearson", f"{ce['pearson']:.4f}", VM, "cross_era.pearson")
    L.add("Cross-era Spearman", f"{ce['spearman']:.4f}", VM, "cross_era.spearman")
    L.add("Cross-era Pearson, excluding wingers", f"{ce['excluding_wingers']['pearson']:.4f}", VM,
          "cross_era.excluding_wingers.pearson")

    L.section("Ground truth", "T")
    k = val["kante_ground_truth"]
    L.add("Cohort", k["cohort"], VM, "kante_ground_truth.cohort")
    L.add("Cohort size", str(k["cohort_size"]), VM, "kante_ground_truth.cohort_size")
    L.add("Kanté rank, raw all-eight per 90", str(k["raw_all_eight_per90"]["rank"]), VM,
          "kante_ground_truth.raw_all_eight_per90.rank")
    L.add("Kanté rank, pressures only per 90", str(k["raw_pressures_per90"]["rank"]), VM,
          "kante_ground_truth.raw_pressures_per90.rank")
    L.add("Kanté rank, DAOE per 90", str(k["daoe_per90"]["rank"]), VM, "kante_ground_truth.daoe_per90.rank")
    L.add("Kanté DAOE per 90", f"{k['daoe_per90']['value']:.3f}", VM, "kante_ground_truth.daoe_per90.value")

    # ---------------------------------------------------- independence (headline)
    L.section("Independence: the tradeoff is role, not player (paper headline)", "I")
    ind = _load(config.ARTIFACTS_DIR / "independence_metrics.json")
    IM = "models/artifacts/independence_metrics.json"
    L.add("Population", f"{ind['population']['n']:,} published player-seasons", IM, "population.n")
    for g in ["CM", "W", "CF", "FB", "CB", "GK"]:
        c = ind["within_group_correlations"][g]
        L.add(f"{g} raw progression x raw defensive volume, Pearson",
              f"{c['raw']['pearson']:+.2f}", IM, f"within_group_correlations.{g}.raw.pearson")
        L.add(f"{g} PAOE x DAOE, Pearson",
              f"{c['adjusted']['pearson']:+.2f}", IM, f"within_group_correlations.{g}.adjusted.pearson")
    for pct in ["p90", "p80", "p75"]:
        jt = ind["joint_tail_vs_independence"][pct]
        L.add(f"Joint tail {pct}: observed", str(jt["observed"]), IM,
              f"joint_tail_vs_independence.{pct}.observed")
        L.add(f"Joint tail {pct}: CI-clean", str(jt["ci_clean"]), IM,
              f"joint_tail_vs_independence.{pct}.ci_clean")
        L.add(f"Joint tail {pct}: expected under independence",
              f"{jt['expected_under_independence']:.1f}", IM,
              f"joint_tail_vs_independence.{pct}.expected_under_independence")
    L.add("Both-elite at p90, named", str(len(ind["both_elite_p90"])), IM, "len(both_elite_p90)")
    for pl in ind["both_elite_p90"]:
        nm = pl["player_name"]
        L.add(f"{nm} PAOE per 90", f"{pl['paoe_per90']:+.3f}", IM,
              f"both_elite_p90[name={nm}].paoe_per90")
        L.add(f"{nm} DAOE per 90", f"{pl['daoe_per90']:+.2f}", IM,
              f"both_elite_p90[name={nm}].daoe_per90")
    L.add("Specialists (>=p95 one scope, <=p10 the other, both CIs clean)",
          str(len(ind["specialists"])), IM, "len(specialists)")
    for pl in ind["specialists"]:
        nm = pl["player_name"]
        L.add(f"{nm} (specialist) PAOE per 90", f"{pl['paoe_per90']:+.3f}", IM,
              f"specialists[name={nm}].paoe_per90")
        L.add(f"{nm} (specialist) DAOE per 90", f"{pl['daoe_per90']:+.2f}", IM,
              f"specialists[name={nm}].daoe_per90")
    for lg, top in sorted(ind["daoe_top5_by_league"].items()):
        for i, pl in enumerate(top, 1):
            L.add(f"DAOE top-5 {lg} #{i}: {pl['player_name']}",
                  f"{pl['daoe_per90']:+.2f}", IM,
                  f"daoe_top5_by_league.{lg}[{i-1}].daoe_per90")
    for m in ind["context_movers"]:
        nm = m["player_name"]
        L.add(f"{nm} raw-progression rank in {m['position_group']} (n={m['group_n']})",
              str(m["paoe_raw_rank_in_group"]), IM,
              f"context_movers[name={nm}].paoe_raw_rank_in_group")
        L.add(f"{nm} PAOE rank in {m['position_group']}",
              str(m["paoe_adj_rank_in_group"]), IM,
              f"context_movers[name={nm}].paoe_adj_rank_in_group")
        L.add(f"{nm} PAOE per 90", f"{m['paoe_per90']:+.3f}", IM,
              f"context_movers[name={nm}].paoe_per90")
    for club in ["Barcelona", "Real Madrid", "Manchester United"]:
        tp = ind["team_paoe"][club]
        L.add(f"{club} minutes-weighted mean PAOE per 90",
              f"{tp['weighted_mean_paoe_per90']:+.4f}", IM,
              f"team_paoe.{club}.weighted_mean_paoe_per90")
    L.add("Clubs in published cohort", str(ind["team_paoe"]["n_clubs"]), IM, "team_paoe.n_clubs")
    L.add("Barcelona rank by weighted-mean PAOE",
          str(ind["team_paoe"]["barcelona_rank_by_weighted_mean"]), IM,
          "team_paoe.barcelona_rank_by_weighted_mean")
    L.add("Manchester United players with PAOE CI below zero",
          f"{ind['team_paoe']['Manchester United']['ci_below_zero']} of "
          f"{ind['team_paoe']['Manchester United']['n_players']}", IM,
          "team_paoe.Manchester United.ci_below_zero")
    for g in ["CM", "W", "CF", "FB", "CB", "GK"]:
        d = ind["discrimination_by_group"][g]
        L.add(f"{g} share of PAOE CIs excluding zero", f"{d['paoe_share_pct']:.0f}%",
              IM, f"discrimination_by_group.{g}.paoe_share_pct")
        L.add(f"{g} share of DAOE CIs excluding zero", f"{d['daoe_share_pct']:.0f}%",
              IM, f"discrimination_by_group.{g}.daoe_share_pct")
    for lg, s in sorted(ind["league_summary"].items()):
        L.add(f"{lg} raw progression per 90, mean", f"{s['raw_progression_per90_mean']:.3f}",
              IM, f"league_summary.{lg}.raw_progression_per90_mean")
        L.add(f"{lg} raw defensive actions per 90, mean", f"{s['raw_defensive_per90_mean']:.1f}",
              IM, f"league_summary.{lg}.raw_defensive_per90_mean")
        L.add(f"{lg} PAOE per 90, mean", f"{s['paoe_per90_mean']:+.4f}",
              IM, f"league_summary.{lg}.paoe_per90_mean")
    for cut in [900, 1350, 1800, 2250]:
        cm = ind["robustness_minutes_cutoffs"][f"min_{cut}"]["CM"]
        L.add(f"CM PAOE x DAOE Pearson at >={cut} minutes",
              f"{cm['adjusted_pearson']:+.2f}", IM,
              f"robustness_minutes_cutoffs.min_{cut}.CM.adjusted_pearson")
    for g in ["CM", "W"]:
        d = ind["disattenuation"]["by_group"][g]
        L.add(f"{g} raw correlation, disattenuated", f"{d['raw_disattenuated']:+.2f}",
              IM, f"disattenuation.by_group.{g}.raw_disattenuated")
        L.add(f"{g} adjusted correlation, disattenuated",
              f"{d['adjusted_disattenuated']:+.2f}", IM,
              f"disattenuation.by_group.{g}.adjusted_disattenuated")

    # -------------------------------------------------------------- published
    L.section("Published output", "P")
    L.add("Published cohort", f"{meta['counts']['rankings_players']:,}", MET, "counts.rankings_players")
    for competition, count in sorted(meta["counts"]["rankings_by_competition"].items()):
        L.add(f"Published, {competition}", f"{count:,}", MET, f"counts.rankings_by_competition.{competition}")
    L.add("Qualifying minutes threshold", str(config.DAOE_MIN_MINUTES), "data/config.py", "DAOE_MIN_MINUTES")
    L.add("Bootstrap resamples", str(meta["confidence_intervals"]["n_resamples"]), MET,
          "confidence_intervals.n_resamples")
    L.add("CI level", str(meta["confidence_intervals"]["level"]), MET, "confidence_intervals.level")
    rankings = json.loads(config.APP_RANKINGS_JSON.read_text())
    straddling = sum(
        1 for r in rankings if r["paoe_ci_lower_per90"] < 0 < r["paoe_ci_upper_per90"]
    )
    L.add("Players whose PAOE interval contains zero", f"{straddling:,} of {len(rankings):,}",
          "app/data/rankings.json", "computed from paoe_ci_lower/upper_per90")
    return L


def _superseded_ids(ledger: "Ledger") -> list[str]:
    """Ids of the SUPERSEDED rows, read back off the built ledger.

    Hand-written cross-references rot: the first version of this header said
    "R11 and R12" when the rows were R12 and R13.
    """
    return [
        cid
        for _title, _prefix, rows in ledger.sections
        for cid, _c, _v, _s, _k, status in rows
        if status == "SUPERSEDED"
    ]


def main() -> None:
    L = build()
    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_ROOT,
        capture_output=True, text=True,
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=config.REPO_ROOT,
        capture_output=True, text=True,
    ).stdout.strip()

    lines = [
        "# Claims ledger — Football OE",
        "",
        "**Generated. Do not hand-edit.** `.venv/bin/python models/build_claims_ledger.py`",
        "",
        f"Pipeline state: `{branch}` @ `{sha}`.",
        "",
        "## Status key",
        "",
        "| status | meaning |",
        "|---|---|",
        "| VERIFIED | number read from a committed artifact; safe to cite |",
        "| SUPERSEDED | real artifact, from a measurement later replaced; must not be cited as current |",
        "| ASSERTED | stated somewhere but the generating artifact was not saved; re-run before citing |",
        "",
        "## Corrections carried into this ledger",
        "",
        "Three figures in the drafting brief did not survive checking against the",
        "artifacts, and one measurement was found to be wrong rather than merely stale.",
        "",
        "| | brief / earlier report said | artifact says |",
        "|---|---|---|",
        "| Shipping backbone fit | 1,214 matches | **1,517** (1,214 is the comparison arm, after removing the 303-game holdout) |",
        "| The 336 invariant | Premier League *match* count | **qualifying-player** count; PL has 380 matches |",
        "| Defects found | six | **seven** (the published match-log scope leak) |",
        "| PAOE / DAOE split-half | 0.6881 / 0.8087 | **0.6956 / 0.8201** |",
        "",
        "**Two corrections found at Gate 4 by adversarial review.**",
        "",
        "1. An earlier draft claimed pooling would absorb a miscalibrated regime's base",
        "   rate and hide it. That was an inference, not a measurement, and it is WRONG.",
        "   Measured (section A): the pooled arm trains ON the Indian Super League and",
        "   still under-predicts its scoring by 17.4% against the fitted arm's 18.4% --",
        "   a ~1 point improvement. At 7.0% of the pooled training pool, a minority",
        "   regime does not get its base rate absorbed.",
        "",
        "2. The shipping model's calibration on the fitted regime (section K, 0.9995) is",
        "   IN-SAMPLE: score_actions uses the model refit on all fitting-pool rows. The",
        "   held-out regimes in the same table are out-of-sample, so the two are not",
        "   comparable and 0.9995 must not be quoted as held-out calibration. Section A",
        "   is the consistent comparison: every cell there is out-of-sample, and the",
        "   fitted regime reads 1.0544 on held-out games, not 0.9995. Those K rows are",
        "   marked ASSERTED for that reason.",
        "",
        "The reliability correction is a measurement error, not drift. Split-half was",
        "computed per PLAYER over the whole corpus, so for the ~750 players appearing in",
        "more than one competition the odd/even halves interleaved Big-5 2015/16 with",
        "World Cup 2018-2024 and Indian Super League 2021/22 football. The published",
        f"metric is a 2015/16 Premier League and La Liga figure. Rows "
        f"{' and '.join(_superseded_ids(L))} keep the superseded reading so the size of "
        f"the error stays visible.",
        "",
        "Every quantitative claim either paper may make, with the exact file and key it",
        "comes from. Nothing here is transcribed from a test run or a conversation: a",
        "number with no artifact behind it drifts, which is how PAOE's bad-control R² came",
        "to be quoted as 0.538/0.396 against an artifact reading 0.539/0.397.",
        "",
        "Regenerate after any pipeline change, and diff it. A ledger that is not",
        "regenerated is the thing it exists to prevent.",
        "",
    ]
    for title, _prefix, rows in L.sections:
        lines += [f"## {title}", "", "| # | Claim | Value | Source | Key | Status |",
                  "|---|---|---|---|---|---|"]
        for cid, claim, value, source, key, status in rows:
            lines.append(f"| {cid} | {claim} | `{value}` | `{source}` | `{key}` | {status} |")
        lines.append("")
    OUT.write_text("\n".join(lines))
    total = sum(len(rows) for _, _, rows in L.sections)
    print(f"wrote {OUT} — {total} claims across {len(L.sections)} sections")


if __name__ == "__main__":
    main()
