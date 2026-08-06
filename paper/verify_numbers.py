"""Cross-check every number in the compiled paper against the claims ledger.

Runs on the RENDERED PDF, not the .tex: the point is what a reader sees.

Two normalisations are needed and both are real, not conveniences:
  * siunitx groups 4-digit numbers with a thin space, so 1214 renders "1 214"
  * the extractor wraps math-mode digits in emphasis, so "$r = 0.5446$" surfaces
    as "0*.*5446"
Without them this reports false misses on numbers that are correct in the PDF.

    ~/.cargo/bin/pdf2md paper/footballoe.pdf --raw --compact > /tmp/paper.md
    .venv/bin/python paper/verify_numbers.py /tmp/paper.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import config  # noqa: E402


def normalise(text: str) -> str:
    text = text.replace("*", "").replace("_", "").replace("|", " ")
    # Math-mode minus renders as U+2212 and the extractor may split it from its
    # digits; it also breaks numbers across table cells as "14. 04". All are
    # extraction artifacts of the renderer, not properties of the PDF.
    text = text.replace("\u2212", "-")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text)
    text = re.sub(r"-\s+(?=\d)", "-", text)
    # Collapse thin/space-grouped digits: "1 214" -> "1214", "6 342 340" -> "6342340".
    for _ in range(3):
        text = re.sub(r"(?<=\d)[   ](?=\d\d\d\b)", "", text)
    return text


def expected() -> list[tuple[str, str]]:
    val = json.loads(config.VALIDATION_METRICS_JSON.read_text())
    comp = json.loads((config.ARTIFACTS_DIR / "backbone_compare.json").read_text())
    pm = json.loads(config.PAOE_METRICS_JSON.read_text())
    va = json.loads(config.VAEP_METRICS_JSON.read_text())
    xt = json.loads(config.XT_METRICS_JSON.read_text())
    meta = json.loads(config.APP_META_JSON.read_text())
    pub = val["reliability"]["published_cohort"]
    cal = val["calibration_by_regime"]["by_regime"]
    ce, k = val["cross_era"], val["kante_ground_truth"]
    ind = json.loads((config.ARTIFACTS_DIR / "independence_metrics.json").read_text())
    out = [
        # --- headline: independence (section I of the ledger) ---
        ("published cohort", str(meta["counts"]["rankings_players"])),
    ]
    for g, label in (("CM", "CM"), ("W", "W"), ("CF", "CF"),
                     ("FB", "FB"), ("CB", "CB"), ("GK", "GK")):
        c = ind["within_group_correlations"][g]
        out.append((f"{label} raw r", f"{c['raw']['pearson']:+.2f}".replace("+", "")))
        out.append((f"{label} adjusted r", f"{c['adjusted']['pearson']:+.2f}".replace("+", "")))
        out.append((f"{label} n", str(c["n"])))
    for pct in ("p90", "p80", "p75"):
        jt = ind["joint_tail_vs_independence"][pct]
        out.append((f"joint {pct} observed", str(jt["observed"])))
        out.append((f"joint {pct} expected", f"{jt['expected_under_independence']:.1f}"))
    for pl in ind["both_elite_p90"]:
        nm = pl["player_name"].split()[-1]
        out.append((f"seven: {nm} PAOE", f"{pl['paoe_per90']:+.3f}".replace("+", "")))
        out.append((f"seven: {nm} DAOE", f"{pl['daoe_per90']:+.2f}".replace("+", "")))
    for lg, top in sorted(ind["daoe_top5_by_league"].items()):
        for pl in top:
            nm = pl["player_name"].split()[-1]
            out.append((f"top5 {lg[:2]} {nm}", f"{pl['daoe_per90']:+.2f}".replace("+", "")))
    for m in ind["context_movers"]:
        nm = m["player_name"].split()[-1]
        out.append((f"mover {nm} raw rank", str(m["paoe_raw_rank_in_group"])))
        out.append((f"mover {nm} adj rank", str(m["paoe_adj_rank_in_group"])))
    tp = ind["team_paoe"]
    out.append(("Barcelona wmean", f"{tp['Barcelona']['weighted_mean_paoe_per90']:.4f}"))
    out.append(("ManU wmean", f"{tp['Manchester United']['weighted_mean_paoe_per90']:.4f}".lstrip("-")))
    out.append(("clubs", str(tp["n_clubs"])))
    for g in ("CM", "CF", "W", "CB", "FB", "GK"):
        d = ind["discrimination_by_group"][g]
        out.append((f"discrim {g} PAOE", f"{d['paoe_share_pct']:.0f}"))
        out.append((f"discrim {g} DAOE", f"{d['daoe_share_pct']:.0f}"))
    for cut in (900, 1350, 1800, 2250):
        r = ind["robustness_minutes_cutoffs"][f"min_{cut}"]["CM"]["adjusted_pearson"]
        out.append((f"robust CM {cut}", f"{r:+.2f}".replace("+", "")))
    for g in ("CM", "W"):
        d = ind["disattenuation"]["by_group"][g]
        out.append((f"disatt {g} raw", f"{d['raw_disattenuated']:+.2f}".replace("+", "")))
        out.append((f"disatt {g} adj", f"{d['adjusted_disattenuated']:+.2f}".replace("+", "")))
    ls = ind["league_summary"]
    out.append(("raw prog mean", f"{ls['Premier League']['raw_progression_per90_mean']:.3f}"))
    out.append(("raw def PL", f"{ls['Premier League']['raw_defensive_per90_mean']:.1f}"))
    out.append(("raw def LL", f"{ls['La Liga']['raw_defensive_per90_mean']:.1f}"))

    # --- construction + validation (demoted sections still printed) ---
    out += [
        ("PAOE R2 primary", f"{pm['primary']['out_of_fold']['r2']:.4f}"),
        ("PAOE R2 opportunity", f"{pm['opportunity']['out_of_fold']['r2']:.4f}"),
        ("PAOE split-half", f"{pub['paoe_primary']['pearson']:.4f}"),
        ("PAOE opportunity split-half", f"{pub['paoe_opportunity']['pearson']:.4f}"),
        ("PAOE raw ceiling", f"{pub['paoe_raw_ceiling']['pearson']:.4f}"),
        ("DAOE split-half", f"{pub['daoe_primary']['pearson']:.4f}"),
        ("DAOE raw ceiling", f"{pub['daoe_raw_ceiling']['pearson']:.4f}"),
        ("cross-era r", f"{ce['pearson']:.4f}"),
        ("cross-era n", str(ce["n_matched"])),
        ("cross-era excluding wingers", f"{ce['excluding_wingers']['pearson']:.4f}"),
        ("holdout games", str(comp["n_holdout_games"])),
        ("fitted arm games", str(comp["n_fit_games"]["fitted"])),
        ("pooled arm games", str(comp["n_fit_games"]["all"])),
        ("xT vs Karun", f"{xt['karun_reference']['pearson']:.4f}"),
        ("Kante cohort", str(k["cohort_size"])),
    ]
    for target in ("scores", "concedes"):
        o = va[target]["out_of_fold"]
        out.append((f"VAEP {target} AUC", f"{o['roc_auc']:.4f}"))
    # Two-arm experiment: the paper prints the calibration table in full, and
    # only the SHIPPING model's held-out-league figures from section K. The
    # in-sample 0.9995/0.9958 and the shipping tournament ratios are ledger
    # inventory the metrics framing no longer quotes.
    exp = comp["calibration_by_regime_by_arm"]
    for regime in ("fitted_big5_club", "heldout_tournament", "heldout_isl"):
        for target in ("scores", "concedes"):
            for arm in ("fitted", "all"):
                r = exp[regime][target][arm]["ratio_predicted_over_observed"]
                out.append((f"2arm {regime} {target} {arm}", f"{r:.4f}"))
    for target in ("scores", "concedes"):
        r = cal["heldout_isl"][target]["ratio_predicted_over_observed"]
        out.append((f"shipping ISL {target}", f"{r:.4f}"))
    for competition, count in meta["counts"]["rankings_by_competition"].items():
        out.append((f"published {competition}", str(count)))
    return out


def main() -> int:
    body = normalise(Path(sys.argv[1]).read_text())
    checks = expected()
    missing = [(n, v) for n, v in checks if v not in body]
    print(f"{len(checks) - len(missing)}/{len(checks)} ledger values present in the rendered PDF")
    for name, value in missing:
        print(f"  MISSING  {name}: {value}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
