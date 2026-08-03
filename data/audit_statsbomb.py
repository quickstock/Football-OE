#!/usr/bin/env python3
"""Phase 0 data audit: StatsBomb open data (github.com/statsbomb/open-data).

Enumerates every competition/season in the open-data repo, counts matches,
and inspects sample event files for the competitions we care about
(Premier League, La Liga) to confirm what is actually present:
x/y coordinates, pressure events, per-event position labels, shot
freeze frames, lineups, and 360 frame availability.

Stdlib only, Python 3.9+. Reproducible from a clean clone:

    python3 data/audit_statsbomb.py

Writes data/audit_output/statsbomb_audit.json and prints a summary.
"""
import json
import os
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_output")
TARGET_COMPS = ("Premier League", "La Liga")
MAX_SEASONS_SAMPLED_PER_COMP = 4  # events files are 5-10 MB each; sample, don't hoover
MATCHES_SAMPLED_PER_SEASON = 1


def fetch(path, method="GET"):
    req = urllib.request.Request(
        f"{BASE}/{path}", method=method, headers={"User-Agent": "football-oe-phase0-audit"}
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read() if method == "GET" else True


def fetch_json(path):
    return json.loads(fetch(path))


def try_fetch_json(path):
    try:
        return fetch_json(path)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def exists(path):
    try:
        return bool(fetch(path, method="HEAD"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def count_matches(comp):
    matches = try_fetch_json(f"matches/{comp['competition_id']}/{comp['season_id']}.json")
    return comp, matches or []


def spread_sample(items, k):
    """k items spread evenly across the list (first/last included)."""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (k - 1)
    return [items[round(i * step)] for i in range(k)]


def inspect_match(match):
    mid = match["match_id"]
    events = fetch_json(f"events/{mid}.json")
    type_counts = Counter(e["type"]["name"] for e in events)
    lineups = try_fetch_json(f"lineups/{mid}.json")
    lineup_has_positions = bool(
        lineups and any(p.get("positions") for team in lineups for p in team.get("lineup", []))
    )
    shots = [e for e in events if e["type"]["name"] == "Shot"]
    return {
        "match_id": mid,
        "match_date": match.get("match_date"),
        "home": match["home_team"]["home_team_name"],
        "away": match["away_team"]["away_team_name"],
        "n_events": len(events),
        "event_types": dict(type_counts.most_common()),
        "n_pressure_events": type_counts.get("Pressure", 0),
        "n_carries": type_counts.get("Carry", 0),
        "pct_events_with_location": round(
            100 * sum(1 for e in events if "location" in e) / len(events), 1
        ),
        "pct_events_with_position_label": round(
            100 * sum(1 for e in events if "position" in e) / len(events), 1
        ),
        "n_shots": len(shots),
        "n_shots_with_freeze_frame": sum(
            1 for s in shots if s.get("shot", {}).get("freeze_frame")
        ),
        "has_lineups_file": lineups is not None,
        "lineups_have_position_timespans": lineup_has_positions,
        "has_360_file": exists(f"three-sixty/{mid}.json"),
    }


def main():
    comps = fetch_json("competitions.json")
    print(f"competitions.json: {len(comps)} competition-seasons\n")

    with ThreadPoolExecutor(max_workers=12) as ex:
        counted = list(ex.map(count_matches, comps))

    rows = []
    for comp, matches in counted:
        rows.append(
            {
                "competition_id": comp["competition_id"],
                "season_id": comp["season_id"],
                "competition": comp["competition_name"],
                "season": comp["season_name"],
                "gender": comp["competition_gender"],
                "n_matches": len(matches),
                "match_available_360": comp.get("match_available_360") is not None,
            }
        )
    rows.sort(key=lambda r: (r["competition"], r["season"]))

    total = sum(r["n_matches"] for r in rows)
    print(f"{'competition':<28} {'season':<10} {'gender':<7} {'matches':>7}  360")
    for r in rows:
        print(
            f"{r['competition']:<28} {r['season']:<10} {r['gender']:<7} "
            f"{r['n_matches']:>7}  {'yes' if r['match_available_360'] else '-'}"
        )
    print(f"\nTOTAL matches across all competitions: {total}\n")

    # Deep-dive the target competitions: sample seasons, sample matches, read events.
    target_details = {}
    for comp_name in TARGET_COMPS:
        seasons = [
            (comp, matches)
            for comp, matches in counted
            if comp["competition_name"] == comp_name and matches
        ]
        seasons.sort(key=lambda cm: cm[0]["season_name"])
        sampled_seasons = spread_sample(seasons, MAX_SEASONS_SAMPLED_PER_COMP)
        season_reports = []
        for comp, matches in sampled_seasons:
            matches_sorted = sorted(matches, key=lambda m: m.get("match_date", ""))
            sampled = spread_sample(matches_sorted, MATCHES_SAMPLED_PER_SEASON)
            print(
                f"inspecting {comp_name} {comp['season_name']} "
                f"({len(matches)} matches, sampling {len(sampled)})..."
            )
            season_reports.append(
                {
                    "season": comp["season_name"],
                    "season_id": comp["season_id"],
                    "competition_id": comp["competition_id"],
                    "n_matches": len(matches),
                    "sampled_matches": [inspect_match(m) for m in sampled],
                }
            )
        target_details[comp_name] = season_reports

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "statsbomb_audit.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "source": BASE,
                "n_competition_seasons": len(rows),
                "total_matches": total,
                "competitions": rows,
                "target_details": target_details,
            },
            f,
            indent=2,
        )
    print(f"\nwrote {out_path}")

    # Human-readable verdict on the fields that gate the project.
    for comp_name, season_reports in target_details.items():
        print(f"\n=== {comp_name} ===")
        for sr in season_reports:
            for m in sr["sampled_matches"]:
                print(
                    f"  {sr['season']}: {m['home']} v {m['away']} | "
                    f"{m['n_events']} events | pressures={m['n_pressure_events']} | "
                    f"carries={m['n_carries']} | loc={m['pct_events_with_location']}% | "
                    f"pos_label={m['pct_events_with_position_label']}% | "
                    f"freeze_frames={m['n_shots_with_freeze_frame']}/{m['n_shots']} shots | "
                    f"360={'yes' if m['has_360_file'] else 'no'}"
                )


if __name__ == "__main__":
    main()
