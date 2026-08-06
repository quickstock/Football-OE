"""Static JSON export: the only bridge between the Python analysis and the
Next.js frontend (app/). Reads the two published season tables (PAOE, DAOE)
plus per-match detail tables, and writes versioned, committed JSON to
app/data/ -- meta.json, rankings.json, players/{player_id}.json.

**Team/competition attribution.** Neither season parquet carries a `team_id`
or a settled `competition_name` in its output columns (DAOE computes
`competition_name` internally only to group `percentile_competition`, then
drops it -- see build_daoe.py's `OUTPUT_COLUMNS`). This module re-derives both
from `player_match_base.parquet` with the exact same "dominant group by total
minutes" rule `build_daoe.py`/`build_paoe.py` already use for
`position_group` (`_dominant_by_minutes`) -- reproduced here as
`_dominant_group`, generalised to any grouping key(s). This is not an
arbitrary choice: it is verified byte-for-byte against `build_daoe.py`'s own
`_dominant_by_minutes(scored, "competition_name")` (the exact function that
produces the grouping `percentile_competition` is computed over), so a
player's exported `competition_name` here is *the same* group their
`percentile_competition` was ranked within.

**Cohort size and what a row means -- read before touching the assert below.**

One row is one player in ONE competition-season. That is the key of both season
tables (models/build_paoe.SEASON_KEYS), not an attribute attached afterwards.

It used to be keyed by player alone, with competition attributed by minutes
dominance. That was accidentally correct while every StatsBomb match in the
corpus was Big-5 2015/16, and it broke when the men's pool added tournaments and
the Indian Super League: pooled by player, Marcus Rashford's "Premier League"
row summed 884 PL minutes from 2015/16 with 453 World Cup and 114 Euro minutes
from 2018-2021 into one figure. 13 players qualified only by borrowing minutes
from another competition that way.

It was in fact already wrong before the expansion, for mid-season transfers
between Big-5 leagues -- Mauro Zarate was published as a Premier League player
on 833 PL + 766 Serie A minutes, and Mario Suarez and Alhassane Bangoura the
same way. Keying on the competition-season fixes all of it.

The publishable cohort (PL + La Liga 2015/16) is **679**. The earlier figure of
680 counted one of those blended players; the Phase 5 plan doc's 667 remains a
separate documentation error (eight attribution variants were tried against it
and none reproduce it).

**Confidence intervals.** `ci_lower`/`ci_upper` on both season tables are on
the SEASON TOTAL (the same scale as `paoe`/`daoe`), while the UI (and this
export) displays per-90 rates. Converted here with the exact same linear
transform as the point estimate -- divide by minutes, multiply by 90 (see
`_season_ci_to_per90`) -- so the interval and the point estimate stay on one
scale together. Both layers already use a 1,000-resample, 90%-level bootstrap
with a fixed seed (`config.PAOE_BOOTSTRAP_RESAMPLES`/`DAOE_BOOTSTRAP_RESAMPLES`
= 1000, `PAOE_CI_LEVEL`/`DAOE_CI_LEVEL` = 0.90); `meta.json` records this.

**Percentile choice** (validated defects, not arbitrary -- see CLAUDE.md /
the Phase 5 plan doc's "Five constraints"): PAOE exports `percentile` (within
`position_group`) as primary, because PAOE systematically under-predicts
wingers and a cross-position comparison is invalid. DAOE exports
`percentile_competition` (within league) as primary, because the league
feature corrects the per-competition mean offset but not the tail, so a
pooled DAOE percentile would still favour Serie A/Ligue 1. The other
percentile is included as a clearly-named secondary field on both
(`percentile_opportunity` for PAOE, `percentile_position` for DAOE) --
never as the headline.

Usage:
    .venv/bin/python models/export_app_data.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import build_daoe, build_paoe  # noqa: E402

# Measured against the verified input parquets (see module docstring) using
# the dominant-by-total-minutes rule already load-bearing for
# `percentile_competition`. NOT the Phase 5 plan doc's stated 667 -- that
# figure does not reproduce under any of eight attribution methods tried;
# this is flagged prominently in the Task 1 report rather than silently
# shipped as if it matched.
EXPECTED_RANKINGS_COUNT = 679
# Measured at the per-competition-season grain on the men's corpus. Diagnostic
# only -- the hard assert is EXPECTED_RANKINGS_COUNT above. 1. Bundesliga is
# absent because it left the pool (single-club archive); Indian Super League is
# present because it is a real 115-game season where players clear 900 minutes,
# unlike the tournaments, where a full run is ~630.
EXPECTED_FULL_COHORT_BY_COMPETITION = {
    "Serie A": 346,
    "Ligue 1": 343,
    "La Liga": 343,
    "Premier League": 336,
    "Indian Super league": 136,
}

# Display-name overrides for players commonly known by something other than their
# StatsBomb full legal name -- e.g. FotMob/Sofascore-style short forms. Keyed by
# `player_id`, never by name string: two different players in this cohort share
# the surname "Danilo" (#3063 "Danilo", Real Madrid vs #10037 "Danilo Barbosa",
# Valencia), so a name-keyed table would risk silently merging them. There is no
# external name-matching dependency here -- this is a small, hand-curated list of
# recognisable names, not a scrape or a crosswalk against another provider.
# Anyone not in this table falls back to their full legal name (apostrophe-fixed).
COMMON_NAME_OVERRIDES: dict[int, str] = {
    5503: "Lionel Messi",
    3064: "David Silva",
    11386: "Santi Cazorla",
    5246: "Luis Suárez",
    4320: "Neymar",
    5207: "Cristiano Ronaldo",
    3496: "Mesut Özil",
    3814: "Riyad Mahrez",
    3961: "N'Golo Kanté",
    3089: "Kevin De Bruyne",
    5216: "Andrés Iniesta",
    5574: "Toni Kroos",
    5211: "Jordi Alba",
    5213: "Gerard Piqué",
    5203: "Sergio Busquets",
    6379: "Sergi Roberto",
    5506: "Javier Mascherano",
    5201: "Sergio Ramos",
    5485: "Raphaël Varane",
    4324: "Dani Alves",
    5552: "Marcelo",
    3063: "Danilo",
    5695: "James Rodríguez",
    6399: "Gareth Bale",
    5463: "Luka Modrić",
    19677: "Karim Benzema",
    5202: "Nacho",
    5721: "Dani Carvajal",
    3958: "Pedro",
    3621: "Eden Hazard",
    3472: "Willian",
    5198: "Diego Costa",
    3538: "Wayne Rooney",
    3473: "James Milner",
    7780: "Lucas Leiva",
    3501: "Philippe Coutinho",
    3535: "Roberto Firmino",
    3483: "Mamadou Sakho",
    3456: "Kurt Zouma",
    3645: "Gary Cahill",
    3381: "Nemanja Matić",
    3237: "Sergio Agüero",
    3087: "Yaya Touré",
    38412: "Kolo Touré",
    3101: "Vincent Kompany",
    3233: "Raheem Sterling",
    6821: "Jesús Navas",
    3289: "Romelu Lukaku",
    3629: "Sadio Mané",
    3669: "Virgil van Dijk",
    3385: "Alexis Sánchez",
    3604: "Olivier Giroud",
    3668: "Theo Walcott",
    3517: "Aaron Ramsey",
    3437: "Francis Coquelin",
    3525: "Alex Oxlade-Chamberlain",
    3960: "José Fonte",
    3491: "Dimitri Payet",
    3507: "Wilfried Zaha",
    3831: "Dušan Tadić",
    3037: "Mousa Dembélé",
    3585: "Erik Lamela",
    3083: "Son Heung-min",
    20005: "Toby Alderweireld",
    3567: "Georginio Wijnaldum",
    3532: "Jordan Henderson",
    4090: "Adam Lallana",
    3671: "Leonardo Ulloa",
    5540: "Valon Behrami",
    3684: "Cheikhou Kouyaté",
    3963: "Victor Moses",
    3296: "Marouane Fellaini",
    3600: "Morgan Schneiderlin",
    3612: "Ashley Young",
    3602: "Marcos Rojo",
    3294: "Juan Mata",
    20039: "Anthony Martial",
    5719: "Marco Asensio",
    5560: "Carlos Vela",
    3726: "Gerard Deulofeu",
    6402: "Paco Alcácer",
    3478: "Cesc Fàbregas",
    3957: "César Azpilicueta",
    4041: "Salomón Rondón",
    5249: "Diego Godín",
    5259: "José Giménez",
    5487: "Antoine Griezmann",
    6377: "Ángel Correa",
    6382: "Fernando Torres",
    5633: "Yannick Carrasco",
    5199: "Koke",
    6381: "Saúl",
    6724: "Nolito",
    3054: "Fernandinho",
    3291: "Joe Hart",
    3311: "Daley Blind",
    3333: "David de Gea",
    4751: "Michael Carrick",
    18414: "Bastian Schweinsteiger",
    3670: "Jonathan Walters",
    6320: "Filipe Luís",
    4691: "Claudio Bravo",
    3944: "Gylfi Sigurðsson",
    5217: "Iago Aspas",
    6608: "Nabil El Zhar",
    5718: "Rodrigo",
    5741: "Enzo Pérez",
    5737: "Steven Nzonzi",
    6300: "Sebastián Coates",
    6401: "Kevin Gameiro",
    20542: "Álvaro Negredo",
    3486: "Fernando Llorente",
    23816: "José Antonio Reyes",
    3509: "Thibaut Courtois",
    5200: "Lucas Vázquez",
    6596: "José Gayà",
    6573: "Bernardo Espinosa",
    10037: "Danilo Barbosa",
    3603: "Mame Diouf",
    42900: "Cheick Tioté",
    5598: "Óscar Duarte",
    3665: "Andy King",
    3052: "Pablo Zabaleta",
    4317: "Kevin Mirallas",
    5456: "Mateo Kovačić",
    3606: "Ander Herrera",
    28559: "Enner Valencia",
    4831: "Nacer Chadli",
    6842: "Iker Muniain",
    3529: "Daniel Sturridge",
    5577: "Guillermo Ochoa",
    5581: "Joel Campbell",
    6673: "Sergio Canales",
    3094: "Dele Alli",
    5504: "Éver Banega",
    3598: "Wilfried Bony",
}


def _fix_doubled_apostrophe(name: str) -> str:
    """StatsBomb source data stores some apostrophes doubled -- e.g. Kanté as
    `N''Golo Kanté` -- a known, documented hazard (see CLAUDE.md). Collapse to a
    single apostrophe for every name, not just the ones in COMMON_NAME_OVERRIDES,
    since the doubling affects players well beyond the curated list (M'Vila,
    N'Diaye, O'Shea, O'Neil among them in this cohort)."""
    return name.replace("''", "'")


def _display_name(player_id: int, full_name: str) -> str:
    """The name shown in the app: a curated common/short form where we have one
    (player_id-keyed, never name-keyed -- see COMMON_NAME_OVERRIDES docstring),
    falling back to the StatsBomb full legal name with doubled apostrophes fixed.
    """
    override = COMMON_NAME_OVERRIDES.get(int(player_id))
    if override is not None:
        return override
    return _fix_doubled_apostrophe(full_name)


REQUIRED_FINITE_RANKING_FIELDS = [
    "matches", "minutes",
    "paoe_actual", "paoe_expected", "paoe_value", "paoe_per90",
    "paoe_ci_lower_per90", "paoe_ci_upper_per90",
    "paoe_percentile", "paoe_percentile_opportunity",
    "daoe_actual", "daoe_expected", "daoe_value", "daoe_per90",
    "daoe_ci_lower_per90", "daoe_ci_upper_per90",
    "daoe_percentile_competition", "daoe_percentile_position",
]


# --- team / competition attribution ------------------------------------------

def _dominant_group(base: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per player_id, the combination of `keys` with the most total minutes.

    Generalises build_daoe.py's/build_paoe.py's own `_dominant_by_minutes`
    (verified byte-for-byte identical for the single-key `competition_name`
    case -- see module docstring) to multi-column keys, so team_id and
    team_name are picked together from the same winning row rather than
    independently (which could otherwise pair a team_id with a different
    team's name on a tie).
    """
    totals = base.groupby(["player_id", *keys], observed=True)["minutes"].sum().reset_index()
    totals = totals.sort_values("minutes", ascending=False)
    return totals.drop_duplicates("player_id").set_index("player_id")


def attribute_team_and_competition(season_keys: pd.DataFrame) -> pd.DataFrame:
    """team_id/team_name per (player_id, competition_name, season_name),
    dominant by minutes WITHIN that competition-season.

    competition_name is NO LONGER attributed here. It is part of the season
    table's key -- one row is one player in one competition-season -- so there
    is nothing to infer. Attributing it by dominance is what let Marcus
    Rashford's Premier League row absorb his World Cup and Euro minutes, and
    what published Mauro Zarate as a Premier League player on a figure that was
    48% Serie A.

    Team still needs attributing -- and it needs attributing INSIDE the row's
    own competition-season. The first version of this ranked teams by the
    player's total minutes across the whole corpus, which is the Zárate defect
    surviving in the team field: Kovačić's La Liga 2015/16 row shipped
    team_name="Croatia" (1,451 tournament minutes beat 1,101 for Real Madrid)
    and Hernán Santana's shipped "NorthEast United" (1,659 ISL 2021/22 minutes
    beat 973 for Las Palmas). Two of 679 published rows, both display-only, no
    ledger-cited value involved.

    What the fix guarantees, exactly: the printed club is the one the player
    logged the most minutes for IN the row's competition-season, so it is
    always a club that actually fielded them in that competition that season.
    A January transfer inside one league still collapses to the majority club
    -- one label per row is the documented rule, unchanged.
    """
    keys = ["player_id", "competition_name", "season_name"]
    wanted = season_keys[keys].drop_duplicates()
    base = pd.read_parquet(
        config.PLAYER_BASE_PARQUET,
        columns=[*keys, "team_id", "team_name", "minutes"],
    )
    base = base.merge(wanted, on=keys)

    totals = (
        base.groupby([*keys, "team_id", "team_name"], observed=True)["minutes"]
        .sum()
        .reset_index()
        .sort_values("minutes", ascending=False)
    )
    attribution = totals.drop_duplicates(keys)[[*keys, "team_id", "team_name"]]

    missing = wanted.merge(attribution[keys], on=keys, how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"]
    if len(missing):
        raise ValueError(
            f"{len(missing)} season-row(s) have no player_match_base rows in their "
            f"own competition-season: {missing[keys].head(10).to_dict('records')}"
        )
    return attribution


# --- joining PAOE + DAOE -------------------------------------------------------

def load_season_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    paoe = pd.read_parquet(config.PAOE_SEASON_PARQUET)
    paoe_sb = paoe[paoe["provider"] == "statsbomb"].reset_index(drop=True)
    daoe = pd.read_parquet(config.DAOE_SEASON_PARQUET).reset_index(drop=True)
    return paoe_sb, daoe


def join_layers(paoe_sb: pd.DataFrame, daoe: pd.DataFrame) -> pd.DataFrame:
    """Inner join PAOE (StatsBomb) and DAOE on player_id.

    All StatsBomb qualifying players appear in both (measured fact); this
    must not drop anyone.
    """
    joined = daoe.merge(
        paoe_sb,
        on=["player_id", "competition_name", "season_name"],
        how="inner",
        suffixes=("_daoe", "_paoe"),
        validate="one_to_one",
    )
    if len(joined) != len(daoe) or len(joined) != len(paoe_sb):
        raise AssertionError(
            f"inner join dropped players: daoe={len(daoe)}, paoe_sb={len(paoe_sb)}, "
            f"joined={len(joined)} -- STOP CONDITION, do not work around"
        )

    mismatched = int((joined["position_group_daoe"] != joined["position_group_paoe"]).sum())
    if mismatched:
        raise AssertionError(
            f"{mismatched} player(s) have different position_group between the PAOE and "
            "DAOE season tables -- expected identical (both derived from the same "
            "player_match_base minutes-weighted dominance)"
        )
    mismatched_minutes = int((joined["minutes_daoe"] != joined["minutes_paoe"]).sum())
    if mismatched_minutes:
        raise AssertionError(f"{mismatched_minutes} player(s) have different season minutes between layers")

    joined["position_group"] = joined["position_group_daoe"]
    joined["minutes"] = joined["minutes_daoe"]
    joined["matches"] = joined["matches_daoe"]
    return joined


# --- CI conversion -------------------------------------------------------------

def _season_to_per90(value: pd.Series, minutes: pd.Series) -> np.ndarray:
    """The one linear transform applied identically to point estimates and
    CI bounds: value / minutes * 90. Guards the zero-minutes hazard even
    though qualifying players always have minutes >= 900 (CLAUDE.md)."""
    return np.where(minutes > 0, value / minutes * 90.0, np.nan)


# --- rankings ------------------------------------------------------------------

def build_rankings(joined: pd.DataFrame) -> pd.DataFrame:
    """One row per publishable player-season, restricted to
    config.RANKING_TARGETS (Premier League + La Liga)."""
    attribution = attribute_team_and_competition(joined)
    joined = joined.merge(
        attribution, on=["player_id", "competition_name", "season_name"], how="left"
    )
    if joined["team_id"].isna().any():
        raise ValueError("team attribution left NaN team_id rows -- refusing to export")

    print("Full cohort by competition (dominant-by-minutes attribution):")
    full_counts = joined["competition_name"].value_counts()
    for competition, count in full_counts.items():
        expected = EXPECTED_FULL_COHORT_BY_COMPETITION.get(competition)
        flag = "" if expected == count else f"  (plan doc says {expected})"
        print(f"  {competition}: {count}{flag}")

    # Match the SEASON too, not just the competition. Rows are per
    # competition-season now, so filtering on the name alone would publish a
    # second season of the same league the moment one enters the corpus.
    ranking_keys = {
        (target.competition_name, target.season_name) for target in config.RANKING_TARGETS
    }
    rankings = joined[
        [
            (c, s) in ranking_keys
            for c, s in zip(joined["competition_name"], joined["season_name"])
        ]
    ].copy()

    print(f"\nPublishable cohort (config.RANKING_TARGETS = {sorted(ranking_keys)}): "
          f"{len(rankings):,}")
    for competition, group in rankings.groupby("competition_name"):
        print(f"  {competition}: {len(group):,}")

    if len(rankings) != EXPECTED_RANKINGS_COUNT:
        raise AssertionError(
            f"publishable cohort count mismatch: expected {EXPECTED_RANKINGS_COUNT} "
            f"(measured, see module docstring), got {len(rankings)}. STOP CONDITION: "
            "do not work around; report this."
        )

    rankings["player_name"] = [
        _display_name(pid, full)
        for pid, full in zip(rankings["player_id"], rankings["player_name_full"])
    ]

    rankings["paoe_actual"] = rankings["prog_value_sum"]
    rankings["paoe_expected"] = rankings["expected_primary_sum"]
    rankings["paoe_value"] = rankings["paoe"]
    rankings["paoe_ci_lower_per90"] = _season_to_per90(rankings["ci_lower_paoe"], rankings["minutes"])
    rankings["paoe_ci_upper_per90"] = _season_to_per90(rankings["ci_upper_paoe"], rankings["minutes"])
    rankings["paoe_percentile"] = rankings["percentile_paoe"]
    rankings["paoe_percentile_opportunity"] = rankings["percentile_opportunity"]

    rankings["daoe_actual"] = rankings["def_actions_sum"]
    rankings["daoe_expected"] = rankings["expected_sum"]
    rankings["daoe_value"] = rankings["daoe"]
    rankings["daoe_ci_lower_per90"] = _season_to_per90(rankings["ci_lower_daoe"], rankings["minutes"])
    rankings["daoe_ci_upper_per90"] = _season_to_per90(rankings["ci_upper_daoe"], rankings["minutes"])
    rankings["daoe_percentile_competition"] = rankings["percentile_competition"]
    rankings["daoe_percentile_position"] = rankings["percentile_daoe"]

    output_columns = [
        "player_id", "player_name", "team_id", "team_name",
        # season_name travels with competition_name: together they are the row's
        # identity, and the match log below is filtered on the pair.
        "competition_name", "season_name",
        "position_group", "coarse_role", "matches", "minutes", "touches",
        "paoe_actual", "paoe_expected", "paoe_value", "paoe_per90",
        "paoe_ci_lower_per90", "paoe_ci_upper_per90",
        "paoe_percentile", "paoe_percentile_opportunity",
        "daoe_actual", "daoe_expected", "daoe_value", "daoe_per90",
        "daoe_ci_lower_per90", "daoe_ci_upper_per90",
        "daoe_percentile_competition", "daoe_percentile_position",
    ]
    for column in output_columns:
        if column not in rankings.columns:
            raise AssertionError(f"missing output column {column!r}")
    return rankings[output_columns].reset_index(drop=True)


# --- validation ------------------------------------------------------------

def verify_rankings(rankings: pd.DataFrame) -> None:
    if len(rankings) != rankings["player_id"].nunique():
        raise AssertionError("duplicate player_id in rankings")

    finite = np.isfinite(rankings[REQUIRED_FINITE_RANKING_FIELDS].to_numpy(dtype=np.float64)).all()
    if not finite:
        raise AssertionError("NaN/inf leaked into a required rankings field")

    for percentile_col in (
        "paoe_percentile", "paoe_percentile_opportunity",
        "daoe_percentile_competition", "daoe_percentile_position",
    ):
        if not rankings[percentile_col].between(0, 100).all():
            raise AssertionError(f"{percentile_col} has a value outside [0, 100]")

    ci_pairs = [
        ("paoe_per90", "paoe_ci_lower_per90", "paoe_ci_upper_per90"),
        ("daoe_per90", "daoe_ci_lower_per90", "daoe_ci_upper_per90"),
    ]
    for point_col, lower_col, upper_col in ci_pairs:
        contains = (rankings[lower_col] <= rankings[point_col]) & (rankings[point_col] <= rankings[upper_col])
        if not contains.all():
            offenders = rankings.loc[~contains, ["player_id", lower_col, point_col, upper_col]]
            raise AssertionError(
                f"{(~contains).sum()} player(s) have a per-90 CI that does not contain the "
                f"per-90 point estimate for {point_col}:\n{offenders.head(10)}"
            )


# --- per-match scoring for player detail pages --------------------------------

def score_progression_matches(player_ids: set[int]) -> pd.DataFrame:
    """Per-match PAOE (actual/expected/value) for the given players, scored
    with the PRIMARY booster -- the same scoring build_paoe.py applies at
    season grain, reused here at match grain for the consistency scatter."""
    progression = pd.read_parquet(config.PROGRESSION_PARQUET)
    progression = progression[progression["player_id"].isin(player_ids)].copy()

    boosters = build_paoe.load_boosters()
    scored = build_paoe.add_statsbomb_scores(progression, boosters)
    scored = scored.rename(columns={"prog_value": "paoe_actual", "expected": "paoe_expected"})
    scored["paoe_value"] = scored["paoe"]
    return scored[[
        "game_id", "player_id", "team_id", "opponent_team_id", "is_home", "minutes",
        "paoe_actual", "paoe_expected", "paoe_value",
        "prog_count", "final_third_count", "box_entry_count", "touches",
    ]]


def score_defensive_matches(player_ids: set[int]) -> pd.DataFrame:
    """Per-match DAOE (actual/expected/value) for the given players, scored
    with the DAOE booster -- mirrors score_progression_matches above."""
    defensive = pd.read_parquet(config.DEFENSIVE_PARQUET)
    defensive = defensive[defensive["player_id"].isin(player_ids)].copy()

    booster = build_daoe.load_booster()
    scored = build_daoe.add_scores(defensive, booster)
    scored = scored.rename(columns={"def_actions": "daoe_actual", "expected": "daoe_expected"})
    scored["daoe_value"] = scored["daoe"]
    return scored[[
        "game_id", "player_id",
        "daoe_actual", "daoe_expected", "daoe_value",
        "pressures", "counterpressures", "ball_recoveries", "duels",
        "clearances", "blocks", "fouls", "dribbled_past", "interceptions",
    ]]


def build_player_details(rankings: pd.DataFrame) -> dict[int, dict]:
    """One detail dict per ranked player_id: identity + both layers'
    actual-vs-expected, component breakdowns, and a per-match log."""
    player_ids = set(rankings["player_id"])
    print(f"\nScoring per-match PAOE/DAOE for {len(player_ids):,} ranked players "
          "(player detail pages)...")

    paoe_matches = score_progression_matches(player_ids)
    daoe_matches = score_defensive_matches(player_ids)

    match_log = paoe_matches.merge(
        daoe_matches, on=["game_id", "player_id"], how="inner", validate="one_to_one"
    )
    dropped = len(paoe_matches) - len(match_log)
    if dropped:
        raise AssertionError(
            f"{dropped} player-match row(s) present in progression but not defensive "
            "detail (or vice versa) for the ranked cohort -- expected a clean inner join"
        )

    # Scope every player's match log to the competition-season the row is ABOUT.
    #
    # Selecting by player_id alone put nine years of football on a 2015/16 page:
    # 182 of 679 published players had tournament matches in their log, and
    # Christian Eriksen's page carried 47 matches against the 35 its own header
    # reported -- two World Cups and two Euros. The headline figure was already
    # correctly scoped by the season grain; this is the same bug one level down,
    # in the per-match scatter underneath it.
    games = pd.read_parquet(
        config.GAMES_PARQUET, columns=["game_id", "competition_name", "season_name"]
    )
    match_log = match_log.merge(games, on="game_id", how="left", validate="many_to_one")
    labels = rankings.set_index("player_id")[["competition_name", "season_name"]]
    match_log = match_log.merge(
        labels, left_on="player_id", right_index=True, suffixes=("", "_row")
    )
    in_scope = (
        (match_log["competition_name"] == match_log["competition_name_row"])
        & (match_log["season_name"] == match_log["season_name_row"])
    )
    out_of_scope = int((~in_scope).sum())
    match_log = match_log[in_scope].drop(
        columns=["competition_name", "season_name", "competition_name_row", "season_name_row"]
    )
    if out_of_scope:
        print(f"  scoped out {out_of_scope:,} match(es) outside the published "
              "competition-season")

    details: dict[int, dict] = {}
    rankings_by_id = rankings.set_index("player_id")
    for player_id, group in match_log.groupby("player_id"):
        row = rankings_by_id.loc[player_id]
        matches_list = [
            {
                "game_id": int(m.game_id),
                "opponent_team_id": int(m.opponent_team_id),
                "is_home": bool(m.is_home),
                "minutes": int(m.minutes),
                "paoe": {
                    "actual": float(m.paoe_actual),
                    "expected": float(m.paoe_expected),
                    "value": float(m.paoe_value),
                },
                "daoe": {
                    "actual": int(m.daoe_actual),
                    "expected": float(m.daoe_expected),
                    "value": float(m.daoe_value),
                },
            }
            for m in group.sort_values("game_id").itertuples(index=False)
        ]

        # The page's own header reports row["matches"]; the scatter draws
        # matches_list. If they disagree the page contradicts itself, which is
        # exactly how the out-of-scope leak looked before it was caught.
        if len(matches_list) != int(row["matches"]):
            raise AssertionError(
                f"player {player_id}: match log has {len(matches_list)} entries but "
                f"the season row reports {int(row['matches'])} matches -- "
                "STOP CONDITION, the detail page would contradict itself"
            )

        details[int(player_id)] = {
            "player_id": int(player_id),
            "player_name": row["player_name"],
            "team_id": int(row["team_id"]),
            "team_name": row["team_name"],
            "competition_name": row["competition_name"],
            "position_group": row["position_group"],
            "coarse_role": row["coarse_role"],
            "matches": int(row["matches"]),
            "minutes": int(row["minutes"]),
            "paoe": {
                "actual": float(row["paoe_actual"]),
                "expected": float(row["paoe_expected"]),
                "value": float(row["paoe_value"]),
                "per90": float(row["paoe_per90"]),
                "ci_lower_per90": float(row["paoe_ci_lower_per90"]),
                "ci_upper_per90": float(row["paoe_ci_upper_per90"]),
                "percentile": float(row["paoe_percentile"]),
                "percentile_opportunity": float(row["paoe_percentile_opportunity"]),
            },
            "daoe": {
                "actual": float(row["daoe_actual"]),
                "expected": float(row["daoe_expected"]),
                "value": float(row["daoe_value"]),
                "per90": float(row["daoe_per90"]),
                "ci_lower_per90": float(row["daoe_ci_lower_per90"]),
                "ci_upper_per90": float(row["daoe_ci_upper_per90"]),
                "percentile_competition": float(row["daoe_percentile_competition"]),
                "percentile_position": float(row["daoe_percentile_position"]),
            },
            "progression_components": {
                "prog_count": int(group["prog_count"].sum()),
                "final_third_count": int(group["final_third_count"].sum()),
                "box_entry_count": int(group["box_entry_count"].sum()),
                "touches": int(group["touches"].sum()),
            },
            "defensive_components": {
                "pressures": int(group["pressures"].sum()),
                "counterpressures": int(group["counterpressures"].sum()),
                "ball_recoveries": int(group["ball_recoveries"].sum()),
                "duels": int(group["duels"].sum()),
                "clearances": int(group["clearances"].sum()),
                "blocks": int(group["blocks"].sum()),
                "fouls": int(group["fouls"].sum()),
                "dribbled_past": int(group["dribbled_past"].sum()),
                "interceptions": int(group["interceptions"].sum()),
            },
            "match_log": matches_list,
        }
    return details


# --- meta.json -----------------------------------------------------------------

def _ground_truth_for_meta() -> dict:
    """The Kante ranks, read from models/artifacts/validation_metrics.json.

    Read, not recomputed: one definition, in one place, so the paper's ledger and
    the site's prose cannot disagree. The artifact is the authority.
    """
    if not config.VALIDATION_METRICS_JSON.exists():
        raise FileNotFoundError(
            f"{config.VALIDATION_METRICS_JSON} not found -- run "
            "`.venv/bin/python models/validation_metrics.py` first. The methodology "
            "page quotes these ranks and must not fall back to a stale literal."
        )
    k = json.loads(config.VALIDATION_METRICS_JSON.read_text())["kante_ground_truth"]
    return {
        "kante": {
            "cohort_size": k["cohort_size"],
            "rank_all_eight": k["raw_all_eight_per90"]["rank"],
            "rank_pressures_only": k["raw_pressures_per90"]["rank"],
            "rank_daoe": k["daoe_per90"]["rank"],
        }
    }


def _generalisation_for_meta() -> dict:
    """Calibration by regime and by arm, read from backbone_compare.json.

    ADDITIVE. This function only adds a new `generalisation` key to meta.json; it
    touches no existing value. That matters because docs/claims-ledger.md cites
    app/data/meta.json directly for the published counts (679 / 343 / 336), the
    bootstrap resample count and the CI level, and the paper is submission-locked.

    Read, never recomputed, for the same reason the Kante block is: the site
    quoting a number the paper does not is exactly the failure this project keeps
    finding, and the artifact is the single authority.

    The site needs this because the finding is about the MODEL rather than about
    any player, so it has no row in rankings.json to live on. Without it the story
    would have to hard-code the figures into prose, which is the rule this
    codebase breaks least often and least cheaply.
    """
    path = config.ARTIFACTS_DIR / "backbone_compare.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `make backbone-compare` first. The story page "
            "quotes these calibration ratios and must not fall back to a literal."
        )
    compare = json.loads(path.read_text())
    cal = compare["calibration_by_regime_by_arm"]

    def regime(key: str) -> dict:
        entry = cal[key]
        return {
            "n_games": entry["n_games"],
            "scores": {
                "observed": entry["scores"]["observed"],
                "fitted_arm_ratio": entry["scores"]["fitted"]["ratio_predicted_over_observed"],
                "pooled_arm_ratio": entry["scores"]["all"]["ratio_predicted_over_observed"],
            },
            "concedes": {
                "observed": entry["concedes"]["observed"],
                "fitted_arm_ratio": entry["concedes"]["fitted"]["ratio_predicted_over_observed"],
                "pooled_arm_ratio": entry["concedes"]["all"]["ratio_predicted_over_observed"],
            },
        }

    return {
        "description": (
            "Fitting the possession-value backbone on one homogeneous competition "
            "versus pooling seven. Both arms scored on the same held-out matches. "
            "Ratios are mean predicted over mean observed; 1.0 is calibrated."
        ),
        "n_holdout_games": compare["n_holdout_games"],
        "n_fit_games": compare["n_fit_games"],
        "regimes": {key: regime(key) for key in cal},
    }


def _model_selection_for_meta() -> dict:
    """The bad-control result: the two progression specifications, fit against
    reliability.

    ADDITIVE, like `_generalisation_for_meta`. This is the paper's lead finding
    and the story page had no way to state it: the methodology page explains the
    mechanism in prose but quotes no figures, and neither R^2 nor split-half
    reliability was exported anywhere. Exported rather than written into the copy
    for the usual reason -- a hard-coded 0.396 outlives the model that produced it.

    Read from the same two artifacts the claims ledger cites for these values, so
    the site and the manuscript cannot disagree about them.
    """
    paoe = json.loads(config.PAOE_METRICS_JSON.read_text())
    reliability = json.loads(config.VALIDATION_METRICS_JSON.read_text())
    published = reliability["reliability"]["published_cohort"]
    return {
        "description": (
            "Two feature sets for the progression expectation, both honestly "
            "cross-validated. The better-fitting one is the less reliable metric "
            "and is not published."
        ),
        "published": {
            "n_features": paoe["primary"]["n_features"],
            "oof_r2": paoe["primary"]["out_of_fold"]["r2"],
            "split_half_r": published["paoe_primary"]["pearson"],
        },
        "opportunity": {
            "n_features": paoe["opportunity"]["n_features"],
            "oof_r2": paoe["opportunity"]["out_of_fold"]["r2"],
            "split_half_r": published["paoe_opportunity"]["pearson"],
        },
        # The ceiling a residual is measured against: subtracting an estimated
        # quantity adds its estimation noise, so a well-formed residual should sit
        # BELOW the reliability of the raw rate it adjusts.
        "raw_rate_split_half_r": published["paoe_raw_ceiling"]["pearson"],
        "n_player_seasons": published["paoe_primary"]["n"],
    }


def build_meta(rankings: pd.DataFrame) -> dict:
    ranking_competitions = sorted({target.competition_name for target in config.RANKING_TARGETS})
    return {
        "schema_version": config.EXPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "description": (
                "Football OE: possession-value and defensive-action-over-expected "
                "rankings for outfield players, StatsBomb open data, 2015/16 season, "
                "Premier League and La Liga."
            ),
            "provider": "statsbomb",
            "competitions": ranking_competitions,
            "season": "2015/2016",
            "min_minutes_to_qualify": config.DAOE_MIN_MINUTES,
        },
        # Figures the methodology PROSE quotes. Exported so the page reads them
        # instead of hard-coding them: the page shipped "1st of 86" long after
        # the cohort became 85, which is the CountUp bug's lesson applied to
        # prose rather than to a display component.
        "ground_truth": _ground_truth_for_meta(),
        # Added for the story page's generalisation section. Additive: no existing
        # meta.json value changes, because the claims ledger cites this file.
        "generalisation": _generalisation_for_meta(),
        "model_selection": _model_selection_for_meta(),
        "counts": {
            "rankings_players": int(len(rankings)),
            "rankings_by_competition": {
                competition: int(count)
                for competition, count in rankings["competition_name"].value_counts().items()
            },
        },
        "confidence_intervals": {
            "scale": "per_90",
            "level": config.DAOE_CI_LEVEL,
            "method": (
                "Bootstrap, 1,000 player-match resamples per player, fixed seed. "
                "Stored season-total bounds converted to per-90 with the same "
                "linear transform as the point estimate (value / minutes * 90)."
            ),
            "n_resamples": config.DAOE_BOOTSTRAP_RESAMPLES,
        },
        "percentile_methodology": {
            "paoe_primary": (
                "percentile: ranked within position_group. PAOE systematically "
                "under-predicts wingers (+6.400 SE), so cross-position comparison "
                "is invalid; this is the headline field."
            ),
            "paoe_secondary": (
                "percentile_opportunity: the per-touch efficiency view, ranked "
                "within position_group. Secondary -- never the headline."
            ),
            "daoe_primary": (
                "percentile_competition: ranked within league (competition_name). "
                "The league feature corrects the mean per-competition offset but "
                "not the tail, so a pooled percentile is not used as primary."
            ),
            "daoe_secondary": (
                "percentile_position: ranked within position_group. Secondary -- "
                "never the headline."
            ),
        },
        "licenses": {
            "statsbomb": {
                "name": "StatsBomb Open Data",
                "source": "https://github.com/hudl/open-data",
                "terms": "non-commercial",
                "attribution_required": True,
                "attribution_text": (
                    "Data provided by StatsBomb. Non-commercial use only; the "
                    "StatsBomb brand logo must be credited on any published "
                    "analysis (StatsBomb Public Data User Agreement, clause 1.4)."
                ),
            },
            "wyscout": {
                "name": "Wyscout public dataset (2017/18 Big-5)",
                "source": "https://figshare.com/collections/Soccer_match_event_dataset/4415000",
                "terms": "CC BY 4.0",
                "attribution_required": True,
                "attribution_text": (
                    "Pappalardo, L., Cintia, P., Rossi, A., Massucco, E., Ferragina, "
                    "P., Pedreschi, D., & Giannotti, F. (2019). A public data set of "
                    "spatio-temporal match events in soccer competitions. Scientific "
                    "Data, 6(1), 236. Licensed CC BY 4.0."
                ),
            },
        },
        "known_limitations": {
            "daoe_positioning": (
                "Event data captures defensive actions, not positioning. A low "
                "DAOE is weak evidence of anything for a positionally excellent "
                "defender rarely required to act."
            ),
            "not_a_combined_rating": (
                "Neither metric is a rating. PAOE measures progression; DAOE "
                "measures defensive volume. The app must never imply a combined "
                "best-player ordering."
            ),
        },
    }


# --- write -----------------------------------------------------------------

ROUND_NDIGITS = 6  # far more precision than any of these metrics needs; keeps
                    # the committed JSON small without losing anything visible


def _round_floats(obj):
    """Recursively round every float in a JSON-shaped object to
    ROUND_NDIGITS. json.dumps(float) otherwise emits the full float64/float32
    repr (15-17 significant digits), which is silently wasted on values whose
    real precision is bootstrap noise -- rounding cuts the committed JSON
    roughly in half with no visible loss."""
    if isinstance(obj, float):
        return round(obj, ROUND_NDIGITS)
    if isinstance(obj, dict):
        return {key: _round_floats(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(item) for item in obj]
    return obj


def _write_json(path: Path, obj, *, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: a structural guard, not just a style choice -- valid
    # JSON has no NaN/Infinity token, so this raises loudly if one slipped
    # through the numeric checks above rather than writing invalid JSON.
    # Compact separators (no indent) for the two large, machine-read files
    # (rankings.json, players/*.json) -- indent=2 adds ~40% pure whitespace
    # that a frontend build never looks at; meta.json is tiny and kept
    # human-readable since it's the one file worth reading directly.
    kwargs = dict(indent=2) if pretty else dict(separators=(",", ":"))
    path.write_text(json.dumps(_round_floats(obj), allow_nan=False, sort_keys=False, **kwargs))


def _story_actions() -> pd.DataFrame:
    """SPADL actions joined to their xT value, StatsBomb + the two published
    competitions only. Shared by both story exports below."""
    sp = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=[
            "game_id", "action_id", "provider", "competition_name", "team_id",
            "player_id", "start_x", "start_y", "end_x", "end_y", "type_name",
            "result_name", "period_id", "time_seconds",
        ],
    )
    # RANKING_TARGETS holds CompetitionTarget dataclasses, not strings -- comparing
    # against it directly silently matches nothing.
    target_names = [t.competition_name for t in config.RANKING_TARGETS]
    sp = sp[
        (sp["provider"] == "statsbomb") & (sp["competition_name"].isin(target_names))
    ].copy()
    av = pd.read_parquet(config.ACTION_VALUES_PARQUET, columns=["game_id", "action_id", "xt_value"])
    return sp.merge(av, on=["game_id", "action_id"], how="left").sort_values(["game_id", "action_id"])


def export_player_zones(actions: pd.DataFrame, details: dict[int, dict]) -> int:
    """ADDITIVE (Half-Spaces player cards): where each player's progression
    starts, on the same five-channel × three-third grid as the corridors
    chapter. Adds a `progression_zones` key to each player detail dict in
    place; every pre-existing key is untouched, and the player files are only
    ever extended, never re-valued.

    Same action filter as `export_corridors` — successful move actions gaining
    more than 5m — so the player card and the site-wide chapter describe the
    same thing and can be read against each other.
    """
    MOVE = {"pass", "cross", "dribble"}
    a = actions[
        actions["type_name"].isin(MOVE)
        & (actions["result_name"] == "success")
        & actions["xt_value"].notna()
        & actions["player_id"].isin(list(details))
    ].copy()
    a = a[(a["end_x"] - a["start_x"]) > 5.0]

    PITCH_L, PITCH_W = 105.0, 68.0
    a["third"] = pd.cut(
        a["start_x"], [-0.01, PITCH_L / 3, 2 * PITCH_L / 3, PITCH_L + 0.01],
        labels=["defensive", "middle", "attacking"],
    )
    a["channel"] = pd.cut(
        a["start_y"],
        [-0.01, PITCH_W * 0.2, PITCH_W * 0.4, PITCH_W * 0.6, PITCH_W * 0.8, PITCH_W + 0.01],
        labels=["wide_right", "half_space_right", "centre", "half_space_left", "wide_left"],
    )
    g = (
        a.groupby(["player_id", "third", "channel"], observed=True)
        .agg(value=("xt_value", "sum"), actions=("xt_value", "size"))
        .reset_index()
    )
    for player_id, cells in g.groupby("player_id"):
        details[int(player_id)]["progression_zones"] = [
            {
                "third": str(r["third"]),
                "channel": str(r["channel"]),
                "value": round(float(r["value"]), 3),
                "actions": int(r["actions"]),
            }
            for _, r in cells.iterrows()
        ]
    # Anyone with no qualifying progressive action still gets the key, so the
    # frontend type stays non-optional and "no data" renders as an empty grid
    # rather than a crash.
    for detail in details.values():
        detail.setdefault("progression_zones", [])
    return int(g["player_id"].nunique())


def export_chain(actions: pd.DataFrame) -> dict:
    """One real goal, action by action, for story chapter 2.

    SPADL carries no possession id, so the chain is reconstructed as the maximal
    run of consecutive actions by the SAME team within one period that ends at
    `config.CHAIN_GOAL_ACTION_ID`. Walking backwards from the goal (rather than
    segmenting the whole season and indexing in) means the result cannot shift if
    the upstream table is rebuilt.

    `xt_value` is null for shots, take-ons and defensive actions: xT prices
    *moving the ball*, so only successful move actions carry one. Those arrive as
    `null`, not 0 -- the chapter draws them as links with no value rather than
    links worth nothing, which are different claims.
    """
    game = actions[actions["game_id"] == config.CHAIN_GAME_ID]
    if game.empty:
        raise ValueError(f"CHAIN_GAME_ID {config.CHAIN_GAME_ID} not in the StatsBomb corpus.")

    goal_rows = game[game["action_id"] == config.CHAIN_GOAL_ACTION_ID]
    if len(goal_rows) != 1:
        raise ValueError(
            f"Expected exactly 1 action with id {config.CHAIN_GOAL_ACTION_ID} in game "
            f"{config.CHAIN_GAME_ID}, found {len(goal_rows)}."
        )
    goal = goal_rows.iloc[0]
    if not (goal["type_name"].startswith("shot") and goal["result_name"] == "success"):
        raise ValueError(
            f"Anchor action {config.CHAIN_GOAL_ACTION_ID} is a "
            f"{goal['type_name']}/{goal['result_name']}, not a scored shot."
        )

    # Walk back from the goal while the team and period hold.
    period = game[game["period_id"] == goal["period_id"]].sort_values("action_id")
    upto = period[period["action_id"] <= goal["action_id"]]
    same_team = (upto["team_id"] == goal["team_id"]).to_numpy()
    keep = len(same_team)
    for i in range(len(same_team) - 1, -1, -1):
        if not same_team[i]:
            keep = len(same_team) - 1 - i
            break
    else:
        keep = len(same_team)
    chain = upto.iloc[len(upto) - keep:]

    base = pd.read_parquet(
        config.PLAYER_BASE_PARQUET,
        columns=["player_id", "player_name", "team_id", "team_name", "competition_name"],
    )
    names = base.drop_duplicates("player_id").set_index("player_id")["player_name"]
    teams = base.drop_duplicates("team_id").set_index("team_id")["team_name"]

    steps = []
    for _, r in chain.iterrows():
        xt = r["xt_value"]
        steps.append({
            "player": _display_name(int(r["player_id"]), str(names.get(int(r["player_id"]), "Unknown"))),
            "type": str(r["type_name"]),
            "result": str(r["result_name"]),
            "start": [round(float(r["start_x"]), 2), round(float(r["start_y"]), 2)],
            "end": [round(float(r["end_x"]), 2), round(float(r["end_y"]), 2)],
            "xt": None if pd.isna(xt) else round(float(xt), 5),
        })

    valued = [s["xt"] for s in steps if s["xt"] is not None]
    return {
        "game_id": int(config.CHAIN_GAME_ID),
        "competition_name": str(goal["competition_name"]),
        "team_name": str(teams.get(int(goal["team_id"]), "Unknown")),
        "period_id": int(goal["period_id"]),
        "minute": int(goal["time_seconds"] // 60) + (45 if int(goal["period_id"]) == 2 else 0),
        "n_actions": len(steps),
        "total_xt": round(float(sum(valued)), 5),
        "steps": steps,
    }


def export_corridors(actions: pd.DataFrame) -> dict:
    """Where progression value is actually created, by channel and third.

    Successful move actions that advance the ball, bucketed by the channel
    (left / centre / right, across the pitch width) and third (defensive /
    middle / attacking, along its length) they STARTED in. Value is summed xT
    gain, so a corridor's weight is the value it produced rather than the number
    of actions taken in it -- volume and value are different stories and this
    chart is about the second.
    """
    MOVE = {"pass", "cross", "dribble"}
    a = actions[
        actions["type_name"].isin(MOVE)
        & (actions["result_name"] == "success")
        & actions["xt_value"].notna()
    ].copy()
    # Progressive only: gained ground toward goal. Matches the PAOE definition's
    # spirit (>5m upfield) so the chapter and the metric describe the same thing.
    a = a[(a["end_x"] - a["start_x"]) > 5.0]

    PITCH_L, PITCH_W = 105.0, 68.0
    third = pd.cut(a["start_x"], [-0.01, PITCH_L / 3, 2 * PITCH_L / 3, PITCH_L + 0.01],
                   labels=["defensive", "middle", "attacking"])
    channel = pd.cut(a["start_y"], [-0.01, PITCH_W / 3, 2 * PITCH_W / 3, PITCH_W + 0.01],
                     labels=["right", "centre", "left"])
    a = a.assign(third=third, channel=channel)

    g = a.groupby(["third", "channel"], observed=True).agg(
        value=("xt_value", "sum"), actions=("xt_value", "size")
    ).reset_index()
    total = float(g["value"].sum())

    cells = [
        {
            "third": str(r["third"]),
            "channel": str(r["channel"]),
            "value": round(float(r["value"]), 3),
            "actions": int(r["actions"]),
            "share": round(float(r["value"]) / total * 100, 2),
        }
        for _, r in g.iterrows()
    ]
    # ADDITIVE (Half-Spaces redesign): the same actions over FIVE channels — the
    # canonical wide / half-space / centre / half-space / wide division the site
    # is now named for — by the same three thirds. A new key on an existing
    # exported file; nothing above changes, and the ledger cites none of this
    # file, but the additive-only rule is applied to every export uniformly.
    ch5 = pd.cut(
        a["start_y"],
        [-0.01, PITCH_W * 0.2, PITCH_W * 0.4, PITCH_W * 0.6, PITCH_W * 0.8, PITCH_W + 0.01],
        # SPADL y runs right-to-left from the attacker's view (y=0 is the RIGHT
        # touchline), mirroring the 3-channel labels above.
        labels=["wide_right", "half_space_right", "centre", "half_space_left", "wide_left"],
    )
    g5 = (
        a.assign(third=third, channel=ch5)
        .groupby(["third", "channel"], observed=True)
        .agg(value=("xt_value", "sum"), actions=("xt_value", "size"))
        .reset_index()
    )
    cells5 = [
        {
            "third": str(r["third"]),
            "channel": str(r["channel"]),
            "value": round(float(r["value"]), 3),
            "actions": int(r["actions"]),
        }
        for _, r in g5.iterrows()
    ]

    return {
        "definition": "Successful passes, crosses and dribbles gaining more than 5m toward goal, "
                      "bucketed by the third and channel they started in. Value is summed xT gain.",
        "n_actions": int(g["actions"].sum()),
        "total_value": round(total, 2),
        "cells": cells,
        "channels_5": {
            "definition": "The same actions over the five canonical channels: wide, half-space, "
                          "centre, half-space, wide (equal fifths of pitch width), by third.",
            "cells": cells5,
        },
    }


def export_xt_grid() -> dict:
    """Re-export the fitted xT surface for the frontend.

    The scrollytelling section draws this grid directly, so the app needs it in
    `app/data/`. Read from the committed Phase 2 artifact and copied through here
    rather than placed in `app/data/` by hand, so `make export` on a clean clone
    still produces every file the frontend imports.

    Only the fields the app actually renders are forwarded, plus the provenance
    counts, so a reader can see the surface came from 3.1M real actions.
    """
    grid = json.loads(config.XT_GRID_JSON.read_text())

    # Shape is load-bearing for the renderer: `grid` is W rows of L columns.
    if len(grid["grid"]) != config.XT_GRID_W:
        raise ValueError(
            f"xt_grid.json has {len(grid['grid'])} rows, expected XT_GRID_W="
            f"{config.XT_GRID_W}. The frontend indexes this as [y][x]."
        )
    if any(len(row) != config.XT_GRID_L for row in grid["grid"]):
        raise ValueError(
            f"xt_grid.json rows are not all XT_GRID_L={config.XT_GRID_L} long."
        )

    return {
        "l": grid["l"],
        "w": grid["w"],
        "grid": grid["grid"],
        "n_actions": grid["n_actions"],
        "n_games": grid["n_games"],
        "provider": grid["provider"],
        "competitions": grid["competitions"],
    }


def write_outputs(
    meta: dict,
    rankings: pd.DataFrame,
    details: dict[int, dict],
    xt_grid: dict,
    chain: dict,
    corridors: dict,
) -> None:
    _write_json(config.APP_META_JSON, meta, pretty=True)

    rankings_records = json.loads(rankings.to_json(orient="records"))
    _write_json(config.APP_RANKINGS_JSON, rankings_records)

    for player_id, detail in details.items():
        _write_json(config.APP_PLAYERS_DIR / f"{player_id}.json", detail)

    # Remove player files for anyone no longer in the cohort. Without this the
    # export only ever ADDS, so a player who drops out keeps a live page serving
    # a figure that the rankings no longer contain -- Zarate, Suarez and
    # Bangoura each left when the season grain stopped blending two competitions
    # into one row, and their pages would have stayed reachable at /player/<id>.
    stale = [
        path
        for path in config.APP_PLAYERS_DIR.glob("*.json")
        if int(path.stem) not in details
    ]
    for path in stale:
        path.unlink()
    if stale:
        print(f"  pruned {len(stale)} player file(s) no longer in the cohort: "
              f"{sorted(int(p.stem) for p in stale)}")

    _write_json(config.APP_XT_GRID_JSON, xt_grid)
    _write_json(config.APP_CHAIN_JSON, chain, pretty=True)
    _write_json(config.APP_CORRIDORS_JSON, corridors, pretty=True)


def main() -> None:
    started = time.perf_counter()

    print("Loading paoe_player_season.parquet + daoe_player_season.parquet...", flush=True)
    paoe_sb, daoe = load_season_tables()
    print(f"  paoe (statsbomb): {len(paoe_sb):,} players")
    print(f"  daoe: {len(daoe):,} players")

    print("\nJoining PAOE + DAOE on player_id (inner)...", flush=True)
    joined = join_layers(paoe_sb, daoe)
    print(f"  joined: {len(joined):,} players")

    print("\nAttributing team/competition and building rankings...", flush=True)
    rankings = build_rankings(joined)

    print("\nVerifying rankings (no NaN, percentiles in range, CI contains point estimate)...",
          flush=True)
    verify_rankings(rankings)

    meta = build_meta(rankings)
    details = build_player_details(rankings)
    xt_grid = export_xt_grid()

    print("\nBuilding story-chapter data (chain, corridors)...", flush=True)
    story_actions = _story_actions()
    chain = export_chain(story_actions)
    corridors = export_corridors(story_actions)
    n_zoned = export_player_zones(story_actions, details)
    print(f"  player zones: {n_zoned:,} of {len(details):,} players carry progressive actions")
    print(f"  chain: {chain['n_actions']} actions, {chain['team_name']}, "
          f"{chain['competition_name']}, minute {chain['minute']}")
    print(f"  corridors: {len(corridors['cells'])} cells over "
          f"{corridors['n_actions']:,} progressive actions")

    print("\nWriting app/data/*.json...", flush=True)
    write_outputs(meta, rankings, details, xt_grid, chain, corridors)

    print(f"\nwrote meta.json, rankings.json ({len(rankings):,} rows), "
          f"players/*.json ({len(details):,} files), xt_grid.json "
          f"({xt_grid['w']}x{xt_grid['l']}), chain.json, corridors.json "
          f"to {config.APP_DATA_DIR}")
    print(f"done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
