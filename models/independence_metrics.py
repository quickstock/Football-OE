"""The metrics-paper headline, derived in the pipeline: raw progression and raw
defensive volume trade off within position groups; PAOE and DAOE do not.

This was first computed ad hoc from rankings.json during the findings
exploration (docs/findings-exploration.md). It is now the paper's main result,
and this project has drifted three separate times by letting a printed number
live outside the pipeline — so the computation moves here, writes a committed
artifact, and the ledger cites the artifact.

Source: app/data/rankings.json, the published cohort exactly as shipped (the
same source ledger claim P7 already cites). Population: all 679 published
player-seasons, PL + La Liga 2015/16, >=900 minutes. Grain: player-season.
Raw rates are actual/minutes*90 — the pipeline's linear transform.

Scope discipline, encoded not implied:
  - correlations are WITHIN position group (PAOE is not cross-group comparable;
    the winger under-prediction is a documented defect)
  - the joint tail crosses PAOE's within-group percentile with DAOE's
    within-league percentile — the two published scopes
  - every named player carries both 90% CIs; "CI-clean" means the interval
    excludes zero on the side being claimed

    .venv/bin/python models/independence_metrics.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402

OUT = config.ARTIFACTS_DIR / "independence_metrics.json"

GROUPS = ["CM", "W", "CF", "FB", "CB", "GK"]
JOINT_PERCENTILES = [90, 80, 75]
MINUTES_CUTS = [900, 1350, 1800, 2250]


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    rk = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            rk[order[k]] = avg
        i = j + 1
    return rk


def spearman(xs: list[float], ys: list[float]) -> float:
    return pearson(_ranks(xs), _ranks(ys))


def main() -> int:
    rows = json.loads((config.APP_DATA_DIR / "rankings.json").read_text())

    # Tripwires: this must be the published cohort the ledger describes, not a
    # stale or partial file. Anchored to ledger P1 and P7.
    assert len(rows) == 679, f"expected the 679-row published cohort, got {len(rows)}"
    contains_zero = sum(
        1 for r in rows if r["paoe_ci_lower_per90"] < 0 < r["paoe_ci_upper_per90"]
    )
    assert contains_zero == 337, f"P7 anchor broken: {contains_zero} intervals contain zero"

    for r in rows:
        r["paoe_raw90"] = r["paoe_actual"] / r["minutes"] * 90
        r["daoe_raw90"] = r["daoe_actual"] / r["minutes"] * 90
        r["paoe_sig_pos"] = r["paoe_ci_lower_per90"] > 0
        r["daoe_sig_pos"] = r["daoe_ci_lower_per90"] > 0

    # 1. Within-group correlations, raw and adjusted.
    correlations = {}
    for g in GROUPS:
        sub = [r for r in rows if r["position_group"] == g]
        correlations[g] = {
            "n": len(sub),
            "raw": {
                "pearson": round(pearson([r["paoe_raw90"] for r in sub],
                                         [r["daoe_raw90"] for r in sub]), 4),
                "spearman": round(spearman([r["paoe_raw90"] for r in sub],
                                           [r["daoe_raw90"] for r in sub]), 4),
            },
            "adjusted": {
                "pearson": round(pearson([r["paoe_per90"] for r in sub],
                                         [r["daoe_per90"] for r in sub]), 4),
                "spearman": round(spearman([r["paoe_per90"] for r in sub],
                                           [r["daoe_per90"] for r in sub]), 4),
            },
        }

    # 2. Joint tail against independence.
    joint_tail = {}
    for p in JOINT_PERCENTILES:
        both = [r for r in rows
                if r["paoe_percentile"] >= p and r["daoe_percentile_competition"] >= p]
        ci_clean = [r for r in both if r["paoe_sig_pos"] and r["daoe_sig_pos"]]
        joint_tail[f"p{p}"] = {
            "observed": len(both),
            "ci_clean": len(ci_clean),
            "expected_under_independence": round(len(rows) * ((100 - p) / 100) ** 2, 1),
        }

    # 3. The players who clear the 90th on both scopes — the paper names them.
    def player_row(r: dict) -> dict:
        return {
            "player_id": r["player_id"],
            "player_name": r["player_name"],
            "team_name": r["team_name"],
            "position_group": r["position_group"],
            "competition_name": r["competition_name"],
            "paoe_per90": r["paoe_per90"],
            "paoe_ci": [r["paoe_ci_lower_per90"], r["paoe_ci_upper_per90"]],
            "paoe_percentile": r["paoe_percentile"],
            "daoe_per90": r["daoe_per90"],
            "daoe_ci": [r["daoe_ci_lower_per90"], r["daoe_ci_upper_per90"]],
            "daoe_percentile_competition": r["daoe_percentile_competition"],
        }

    both_elite = sorted(
        (r for r in rows
         if r["paoe_percentile"] >= 90 and r["daoe_percentile_competition"] >= 90
         and r["paoe_sig_pos"] and r["daoe_sig_pos"]),
        key=lambda r: -(r["paoe_percentile"] + r["daoe_percentile_competition"]),
    )

    # 4. The specialists: >=95th on one scope, <=10th on the other, with the
    # HIGH side CI-clean positive AND the LOW side CI-clean on its own sign.
    def low_side_clean(r: dict, metric: str) -> bool:
        return r[f"{metric}_ci_upper_per90"] < 0

    specialists = []
    for r in rows:
        if (r["paoe_percentile"] >= 95 and r["paoe_sig_pos"]
                and r["daoe_percentile_competition"] <= 10 and low_side_clean(r, "daoe")):
            specialists.append({**player_row(r), "pole": "progression"})
        elif (r["daoe_percentile_competition"] >= 95 and r["daoe_sig_pos"]
              and r["paoe_percentile"] <= 10 and low_side_clean(r, "paoe")):
            specialists.append({**player_row(r), "pole": "defence"})

    # 5. Robustness: adjusted within-group Pearson across minutes cutoffs.
    robustness = {}
    for cut in MINUTES_CUTS:
        sub_all = [r for r in rows if r["minutes"] >= cut]
        entry = {"n_total": len(sub_all)}
        for g in GROUPS:
            sub = [r for r in sub_all if r["position_group"] == g]
            if len(sub) >= 20:
                entry[g] = {
                    "n": len(sub),
                    "adjusted_pearson": round(
                        pearson([r["paoe_per90"] for r in sub],
                                [r["daoe_per90"] for r in sub]), 4),
                }
        robustness[f"min_{cut}"] = entry

    # 6. DAOE top five per league — §"what the rankings surface" prints these.
    daoe_top5 = {}
    for lg in sorted({r["competition_name"] for r in rows}):
        sub = sorted((r for r in rows if r["competition_name"] == lg),
                     key=lambda r: -r["daoe_per90"])[:5]
        daoe_top5[lg] = [player_row(r) for r in sub]

    # 7. Context movers — the discussion's named cases: raw rank vs adjusted
    # rank WITHIN position group, with values and CIs.
    def group_ranks(g: str, key_raw: str, key_adj: str):
        sub = [r for r in rows if r["position_group"] == g]
        raw_rank = {r["player_id"]: i + 1 for i, r in enumerate(
            sorted(sub, key=lambda r: -r[key_raw]))}
        adj_rank = {r["player_id"]: i + 1 for i, r in enumerate(
            sorted(sub, key=lambda r: -r[key_adj]))}
        return sub, raw_rank, adj_rank

    MOVER_IDS = {
        5203: "Sergio Busquets", 6379: "Sergi Roberto", 5207: "Cristiano Ronaldo",
        5506: "Javier Mascherano",
    }
    movers = []
    for g in ["CM", "W", "CF", "FB", "CB"]:
        sub, raw_rank, adj_rank = group_ranks(g, "paoe_raw90", "paoe_per90")
        for r in sub:
            if r["player_id"] in MOVER_IDS:
                movers.append({
                    **player_row(r),
                    "group_n": len(sub),
                    "paoe_raw_rank_in_group": raw_rank[r["player_id"]],
                    "paoe_adj_rank_in_group": adj_rank[r["player_id"]],
                })
    # Mathieu is named in the discussion too; resolve by name (accents vary).
    for g in ["CB"]:
        sub, raw_rank, adj_rank = group_ranks(g, "paoe_raw90", "paoe_per90")
        for r in sub:
            if "Mathieu" in r["player_name"] and r["team_name"] == "Barcelona":
                movers.append({
                    **player_row(r), "group_n": len(sub),
                    "paoe_raw_rank_in_group": raw_rank[r["player_id"]],
                    "paoe_adj_rank_in_group": adj_rank[r["player_id"]],
                })

    # 8. Team-level PAOE: minutes-weighted mean + CI-clean counts, the three
    # clubs the discussion names.
    team_paoe = {}
    for club in ["Barcelona", "Real Madrid", "Manchester United"]:
        sub = [r for r in rows if r["team_name"] == club]
        wsum = sum(r["paoe_per90"] * r["minutes"] for r in sub)
        wmin = sum(r["minutes"] for r in sub)
        team_paoe[club] = {
            "n_players": len(sub),
            "weighted_mean_paoe_per90": round(wsum / wmin, 4),
            "ci_below_zero": sum(1 for r in sub if r["paoe_ci_upper_per90"] < 0),
            "ci_above_zero": sum(1 for r in sub if r["paoe_sig_pos"]),
        }
    # Rank Barcelona's weighted mean among ALL clubs (the discussion claims
    # "highest of all clubs").
    all_clubs = {}
    for r in rows:
        c = all_clubs.setdefault(r["team_name"], [0.0, 0.0])
        c[0] += r["paoe_per90"] * r["minutes"]; c[1] += r["minutes"]
    club_means = sorted(((w / m, name) for name, (w, m) in all_clubs.items()), reverse=True)
    team_paoe["n_clubs"] = len(club_means)
    team_paoe["barcelona_rank_by_weighted_mean"] = (
        [name for _, name in club_means].index("Barcelona") + 1
    )

    # 9. Discrimination by group: share of 90% CIs excluding zero, either side.
    discrimination = {}
    for g in GROUPS:
        sub = [r for r in rows if r["position_group"] == g]
        pa = sum(1 for r in sub
                 if not (r["paoe_ci_lower_per90"] < 0 < r["paoe_ci_upper_per90"]))
        da = sum(1 for r in sub
                 if not (r["daoe_ci_lower_per90"] < 0 < r["daoe_ci_upper_per90"]))
        discrimination[g] = {
            "n": len(sub),
            "paoe_ci_excl_zero": pa, "paoe_share_pct": round(100 * pa / len(sub), 1),
            "daoe_ci_excl_zero": da, "daoe_share_pct": round(100 * da / len(sub), 1),
        }

    # 10. League summary — the "no league difference" sentence's numbers.
    league_summary = {}
    for lg in sorted({r["competition_name"] for r in rows}):
        sub = [r for r in rows if r["competition_name"] == lg]
        def mean(k): return round(sum(r[k] for r in sub) / len(sub), 4)
        league_summary[lg] = {
            "n": len(sub),
            "raw_progression_per90_mean": mean("paoe_raw90"),
            "raw_defensive_per90_mean": round(mean("daoe_raw90"), 2),
            "paoe_per90_mean": mean("paoe_per90"),
            "daoe_per90_mean": round(mean("daoe_per90"), 3),
        }

    # 11. Disattenuation — the reviewer objection this preempts: residuals are
    # noisier than raw rates, so attenuation alone shrinks correlations. Correct
    # both with the ledger's own split-half reliabilities (Spearman-style
    # r_true = r_obs / sqrt(rel_x * rel_y)) and show the collapse survives.
    rel = json.loads(config.VALIDATION_METRICS_JSON.read_text())["reliability"]["published_cohort"]
    att = {
        "raw_reliabilities": {
            "progression": rel["paoe_raw_ceiling"]["pearson"],
            "defensive": rel["daoe_raw_ceiling"]["pearson"],
        },
        "adjusted_reliabilities": {
            "paoe": rel["paoe_primary"]["pearson"],
            "daoe": rel["daoe_primary"]["pearson"],
        },
    }
    raw_den = math.sqrt(att["raw_reliabilities"]["progression"]
                        * att["raw_reliabilities"]["defensive"])
    adj_den = math.sqrt(att["adjusted_reliabilities"]["paoe"]
                        * att["adjusted_reliabilities"]["daoe"])
    att["by_group"] = {
        g: {
            "raw_disattenuated": round(correlations[g]["raw"]["pearson"] / raw_den, 2),
            "adjusted_disattenuated": round(correlations[g]["adjusted"]["pearson"] / adj_den, 2),
        }
        for g in ("CM", "W")
    }
    artifact = {
        "description": (
            "Raw progression and raw defensive volume trade off within position "
            "groups; conditioned on role, league, team context and game state "
            "(PAOE x DAOE) the trade-off nearly vanishes. Computed over the "
            "published cohort exactly as shipped in rankings.json."
        ),
        "population": {
            "n": len(rows),
            "source": "app/data/rankings.json",
            "grain": "player-season, PL + La Liga 2015/16, >=900 minutes",
        },
        "within_group_correlations": correlations,
        "joint_tail_vs_independence": joint_tail,
        "both_elite_p90": [player_row(r) for r in both_elite],
        "specialists": specialists,
        "robustness_minutes_cutoffs": robustness,
        "daoe_top5_by_league": daoe_top5,
        "context_movers": movers,
        "team_paoe": team_paoe,
        "discrimination_by_group": discrimination,
        "league_summary": league_summary,
        "disattenuation": att,
    }

    OUT.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(config.REPO_ROOT)}")
    print(f"  correlations (raw -> adjusted, Pearson): " + ", ".join(
        f"{g} {correlations[g]['raw']['pearson']:+.2f}->{correlations[g]['adjusted']['pearson']:+.2f}"
        for g in GROUPS))
    print(f"  joint tail p90: {joint_tail['p90']['observed']} observed "
          f"({joint_tail['p90']['ci_clean']} CI-clean) vs "
          f"{joint_tail['p90']['expected_under_independence']} expected")
    print(f"  both-elite named: {len(both_elite)}   specialists named: {len(specialists)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
