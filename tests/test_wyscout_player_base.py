"""Unit tests for the pure per-team-formation functions in
models/build_wyscout_player_base.py.

Fixture-based tests (Step 1 of the task brief) run against tiny inline dicts
shaped exactly like real ``teamsData[team_id]`` records -- no parquet I/O, no
network. The build-dependent coverage/reconciliation tests are appended at
the bottom, skipped until data/processed/wyscout_player_match_base.parquet
exists, mirroring tests/test_player_base.py's identical pattern.
"""
import pytest

from models import build_wyscout_player_base as bwpb

MATCH_LENGTH = 94.0  # a representative match length for fixtures below


def team_fixture(lineup=None, bench=None, substitutions=None):
    """Build a minimal teamsData[team_id]-shaped dict."""
    return {
        "teamId": 100,
        "formation": {
            "lineup": lineup or [],
            "bench": bench or [],
            "substitutions": substitutions,
        },
    }


# --- player_name_full decoding (Task 5 review, fix round 1, I1c) -----------

_ESCAPED_ANDRES = "Andr" + chr(92) + "u00e9s"  # literal backslash + u00e9s, as on disk
_ESCAPED_KONATE = "Konat" + chr(92) + "u00e9"
_ESCAPED_LIONEL_ANDRES = "Lionel Andr" + chr(92) + "u00e9s"


def test_decode_wyscout_name_recovers_the_accented_character():
    # _ESCAPED_* build the exact double-escaped content confirmed on disk
    # (players.json's firstName/lastName for these two players: repr shows
    # 'Andr\\u00e9s', i.e. the six literal characters \, u, 0, 0, e, 9 --
    # constructed via chr(92) here rather than a source-level escape so the
    # test is unambiguous about containing a literal backslash, not the
    # actual accented character).
    assert bwpb.decode_wyscout_name(_ESCAPED_ANDRES) == "Andrés"
    assert bwpb.decode_wyscout_name(_ESCAPED_KONATE) == "Konaté"


def test_decode_wyscout_name_reproduces_messis_full_statsbomb_name():
    first = bwpb.decode_wyscout_name(_ESCAPED_LIONEL_ANDRES)
    last = bwpb.decode_wyscout_name("Messi Cuccittini")
    assert f"{first} {last}" == "Lionel Andrés Messi Cuccittini"


def test_decode_wyscout_name_is_a_no_op_on_already_correct_text():
    assert bwpb.decode_wyscout_name("Adrián") == "Adrián"
    assert bwpb.decode_wyscout_name("N'Diaye") == "N'Diaye"


def test_decode_wyscout_name_passes_through_none():
    assert bwpb.decode_wyscout_name(None) is None


# --- minutes logic ----------------------------------------------------------

def test_starter_who_plays_full_match_gets_match_length():
    team = team_fixture(lineup=[{"playerId": 1}])
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=MATCH_LENGTH, dismissals={})
    assert len(rows) == 1
    assert rows[0]["minutes"] == 94
    assert rows[0]["is_starter"] is True


def test_player_substituted_off_gets_the_sub_minute():
    team = team_fixture(
        lineup=[{"playerId": 1}],
        substitutions=[{"playerIn": 2, "playerOut": 1, "minute": 61}],
    )
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=MATCH_LENGTH, dismissals={})
    by_id = {r["player_id"]: r for r in rows}
    assert by_id[1]["minutes"] == 61
    assert by_id[1]["is_starter"] is True


def test_player_substituted_on_gets_match_length_minus_sub_minute():
    team = team_fixture(
        lineup=[{"playerId": 1}],
        bench=[{"playerId": 2}],
        substitutions=[{"playerIn": 2, "playerOut": 1, "minute": 61}],
    )
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=MATCH_LENGTH, dismissals={})
    by_id = {r["player_id"]: r for r in rows}
    assert by_id[2]["minutes"] == 94 - 61
    assert by_id[2]["is_starter"] is False


def test_bench_player_never_introduced_is_excluded():
    team = team_fixture(
        lineup=[{"playerId": 1}],
        bench=[{"playerId": 2}],
        substitutions=None,
    )
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=MATCH_LENGTH, dismissals={})
    assert len(rows) == 1
    assert rows[0]["player_id"] == 1


def test_dismissed_player_is_truncated_at_the_dismissal_minute():
    # Mirrors the Phase 1 StatsBomb hazard (sent-off players kept being
    # tracked, inflating minutes). Here truncation comes from the events-tag
    # dismissal map (settled decision -- formation's own redCards field is
    # NOT used, see module docstring: it sometimes holds the dismissal MINUTE
    # rather than a 0/1 count, e.g. "70", "93").
    team = team_fixture(lineup=[{"playerId": 1}])
    rows = bwpb.parse_team_formation(
        team, game_id=1, match_length=MATCH_LENGTH, dismissals={1: 61.5}
    )
    assert rows[0]["minutes"] == 62  # round(61.5) via Python's banker's rounding -> 62
    assert rows[0]["is_starter"] is True


def test_dismissed_substitute_is_truncated_relative_to_their_own_entry():
    team = team_fixture(
        lineup=[{"playerId": 1}],
        bench=[{"playerId": 2}],
        substitutions=[{"playerIn": 2, "playerOut": 1, "minute": 61}],
    )
    rows = bwpb.parse_team_formation(
        team, game_id=1, match_length=MATCH_LENGTH, dismissals={2: 80.0}
    )
    by_id = {r["player_id"]: r for r in rows}
    assert by_id[2]["minutes"] == 19  # 80 - 61


# --- real-data quirks (not in the brief's Step 1 list, but each pins a real
# parsing judgement call this task had to make against the actual corpus) ---

def test_substitutions_literal_null_string_is_normalized_to_empty():
    # Confirmed on 6 team-formations across the 5-league corpus:
    # formation.substitutions is sometimes the literal STRING "null", not
    # JSON null/[]. Iterating over a string silently yields characters
    # instead of raising -- must be normalized first.
    assert bwpb.normalize_substitutions("null") == []
    assert bwpb.normalize_substitutions(None) == []
    assert bwpb.normalize_substitutions([{"playerIn": 1, "playerOut": 2, "minute": 10}]) == [
        {"playerIn": 1, "playerOut": 2, "minute": 10}
    ]


def test_team_formation_with_literal_null_string_substitutions_treated_as_no_subs():
    team = team_fixture(lineup=[{"playerId": 1}], substitutions="null")
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=MATCH_LENGTH, dismissals={})
    assert len(rows) == 1
    assert rows[0]["minutes"] == 94


def test_playerin_zero_sentinel_is_skipped_but_playerout_is_still_processed():
    # Confirmed on 8 substitutions across 3 Italian matches: playerIn == 0 is
    # the same Wyscout sentinel documented for SPADL action rows (CLAUDE.md).
    # The incoming player's identity is unknown, so no row for player_id 0;
    # the outgoing player's minutes must still end normally at that minute.
    team = team_fixture(
        lineup=[{"playerId": 1}],
        substitutions=[{"playerIn": 0, "playerOut": 1, "minute": 75}],
    )
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=MATCH_LENGTH, dismissals={})
    assert len(rows) == 1
    assert rows[0]["player_id"] == 1
    assert rows[0]["minutes"] == 75
    assert all(r["player_id"] != 0 for r in rows)


def test_late_entry_past_match_length_clamps_to_zero_not_negative():
    # Confirmed on 14 of 50,587 real rows: a substitute's own recorded
    # "minute" can exceed the events-derived match_length by a small amount
    # (worst case 1.85 min) because Wyscout has no independent final-whistle
    # oracle (unlike StatsBomb's "Half End" events). Small gaps are clamped,
    # not left negative or raised.
    team = team_fixture(
        lineup=[{"playerId": 1}],
        bench=[{"playerId": 2}],
        substitutions=[{"playerIn": 2, "playerOut": 1, "minute": 94}],
    )
    rows = bwpb.parse_team_formation(team, game_id=1, match_length=93.5, dismissals={})
    by_id = {r["player_id"]: r for r in rows}
    assert by_id[2]["minutes"] == 0


def test_late_entry_far_past_match_length_raises():
    # A gap much bigger than the measured 1.85-minute worst case is NOT the
    # known benign rounding artefact -- must raise, not silently clamp.
    team = team_fixture(
        lineup=[{"playerId": 1}],
        bench=[{"playerId": 2}],
        substitutions=[{"playerIn": 2, "playerOut": 1, "minute": 94}],
    )
    with pytest.raises(ValueError):
        bwpb.parse_team_formation(team, game_id=1, match_length=50.0, dismissals={})


def test_dismissal_minute_outside_match_range_raises():
    team = team_fixture(lineup=[{"playerId": 1}])
    with pytest.raises(ValueError):
        bwpb.parse_team_formation(
            team, game_id=1, match_length=MATCH_LENGTH, dismissals={1: 200.0}
        )


# --- event_minute / collect_match_lengths / collect_dismissals --------------

def test_event_minute_converts_first_half_directly():
    assert bwpb.event_minute("1H", 120.0) == pytest.approx(2.0)


def test_event_minute_converts_second_half_with_45_minute_offset():
    # eventSec restarts at 0 for 2H -- the direct Wyscout analogue of SPADL's
    # time_seconds reset (Phase 1 hazard). Getting this branch wrong makes
    # every second-half dismissal look like a first-half one.
    assert bwpb.event_minute("2H", 120.0) == pytest.approx(47.0)


def test_event_minute_raises_on_unexpected_period():
    with pytest.raises(ValueError):
        bwpb.event_minute("ET", 10.0)


def test_collect_match_lengths_uses_max_2h_eventsec_plus_45():
    events = [
        {"matchId": 1, "matchPeriod": "1H", "eventSec": 2700.0},
        {"matchId": 1, "matchPeriod": "2H", "eventSec": 2600.0},
        {"matchId": 1, "matchPeriod": "2H", "eventSec": 100.0},
    ]
    lengths = bwpb.collect_match_lengths(events)
    assert lengths[1] == pytest.approx(45.0 + 2600.0 / 60.0)


def test_collect_dismissals_picks_up_red_card_and_second_yellow_tags():
    events = [
        {"matchId": 1, "playerId": 9, "matchPeriod": "2H", "eventSec": 600.0,
         "tags": [{"id": 1701}]},
        {"matchId": 1, "playerId": 8, "matchPeriod": "1H", "eventSec": 60.0,
         "tags": [{"id": 1703}]},
        {"matchId": 1, "playerId": 7, "matchPeriod": "1H", "eventSec": 60.0,
         "tags": [{"id": 1702}]},  # ordinary yellow -- must NOT appear
    ]
    dismissals = bwpb.collect_dismissals(events)
    assert dismissals[1][9] == pytest.approx(55.0)
    assert dismissals[1][8] == pytest.approx(1.0)
    assert 7 not in dismissals[1]


def test_collect_dismissals_takes_the_earliest_of_duplicate_tags_for_a_player():
    events = [
        {"matchId": 1, "playerId": 9, "matchPeriod": "1H", "eventSec": 600.0,
         "tags": [{"id": 1701}]},
        {"matchId": 1, "playerId": 9, "matchPeriod": "1H", "eventSec": 300.0,
         "tags": [{"id": 1703}]},
    ]
    dismissals = bwpb.collect_dismissals(events)
    assert dismissals[1][9] == pytest.approx(5.0)


# --- build-dependent coverage/reconciliation tests --------------------------
# Skipped until data/processed/wyscout_player_match_base.parquet exists, so
# the suite stays green on a fresh clone before
# `python models/build_wyscout_player_base.py` -- same pattern as
# tests/test_player_base.py.
import pandas as pd  # noqa: E402
from data import config  # noqa: E402

requires_output = pytest.mark.skipif(
    not config.WYSCOUT_PLAYER_BASE_PARQUET.exists(),
    reason="needs wyscout_player_match_base.parquet (run: "
           ".venv/bin/python models/build_wyscout_player_base.py)",
)
requires_cross_era = pytest.mark.skipif(
    not (config.WYSCOUT_PLAYER_BASE_PARQUET.exists() and config.PLAYER_BASE_PARQUET.exists()),
    reason="needs both wyscout_player_match_base.parquet and player_match_base.parquet "
           "(run: .venv/bin/python models/build_wyscout_player_base.py and "
           "models/build_player_base.py)",
)


@requires_output
def test_covers_the_wyscout_club_league_games():
    """The four Big-5 leagues + Germany, excluding internationals: measured
    at 1,826 games (380 x 4 + 306 for Germany's shorter 2017/18 season)."""
    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    games = pd.read_parquet(config.GAMES_PARQUET)
    club_games = games[
        (games["provider"] == "wyscout")
        & (~games["competition_name"].isin(["World Cup", "European Championship"]))
    ]
    assert df["game_id"].nunique() == len(club_games)
    assert set(df["game_id"].unique()) == set(club_games["game_id"].unique())


@requires_output
def test_role_codes_are_a_subset_of_the_four_wyscout_groups():
    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    assert df["role_code"].notna().all()
    assert set(df["role_code"].unique()) <= {"GK", "DF", "MD", "FW"}


@requires_output
def test_no_player_id_zero_sentinel():
    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    assert (df["player_id"] != 0).all()


@requires_output
def test_no_duplicate_game_player_rows():
    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    assert not df.duplicated(subset=["game_id", "player_id"]).any()


@requires_output
def test_minutes_are_non_negative_and_never_exceed_a_generous_match_length_ceiling():
    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    assert (df["minutes"] >= 0).all()
    # Phase 1's own StatsBomb match lengths topped out at 105.5 min; Wyscout's
    # measured max (task-3-report.md) is lower still. 130 is a generous
    # ceiling with real headroom above either, not a guessed round number.
    assert (df["minutes"] <= 130).all()


@requires_output
def test_team_minutes_reconcile_to_the_11_a_side_structural_invariant():
    """Phase 1 structural invariant (CLAUDE.md): team_minutes ~= 11 x
    match_length, checked as a ratio (cancels out each match's own length)
    rather than an absolute band guessed from mental arithmetic.

    FIX ROUND 1 (I1): the previous version of this test called
    ``bwpb.collect_match_lengths(events)`` to get its "independent" oracle --
    but that IS the function that produced the parquet's own minutes in the
    first place, so the test compared a quantity against itself. Concrete
    failure the reviewer demonstrated: mutating ``collect_match_lengths`` to
    ``40.0 + sec/60`` (instead of ``45.0``) shifts every full-match player's
    minutes down by ~5 AND (because the old test recomputed match_length the
    same buggy way) shifts the denominator down by the same ~5, so the ratio
    stayed ~1.0 and the test stayed green -- exactly the defect
    HANDOFF.md already records Phase 1's own review catching once ("a
    reconciliation test that validated minutes against the same function
    that produced them").

    Fixed here by NOT calling ``collect_match_lengths`` at all: the
    "45 + max 2H eventSec" formula is duplicated as literal code below,
    reading the raw events files directly, so a mutation to the shared
    function's internal offset cannot move both sides of the ratio in the
    same direction (the parquet -- built from the, possibly mutated,
    shared function -- is the only thing that would move).

    Verified by actually performing the reviewer's mutation (2026-07-30):
    changed ``collect_match_lengths`` to ``40.0 + sec/60`` and rebuilt.

    First surprise: the rebuild didn't even reach this test -- it crashed
    inside ``parse_team_formation``'s own dismissal-range stop condition
    (a 5-minute-shorter match_length now falls short of some real,
    correctly-computed events-based dismissal minutes) and, once that guard
    was also temporarily loosened to let the build complete, it crashed a
    SECOND time inside I2's new aggregate clamp-magnitude check (487 rows
    clamped vs the 20-row limit, max gap 6.85 min vs the 2.5-min limit) --
    both are additional, independent regression signals for this exact
    mutation class, on top of this test.

    Second surprise, worth recording since it corrected a wrong assumption
    made while writing the first version of this fix: a per-row
    ``ratio.between(low, high).all()`` check CANNOT separate the two
    builds by itself. Measured directly: the correct build's ratio ranges
    [0.905, 1.005] (mean 0.997, std 0.0114); the mutated build's ratio
    (against this same independent oracle) ranges [0.860, 0.957] (mean
    0.944, std 0.0104) -- the two RANGES OVERLAP (0.905 < 0.957), because
    per-team-game variance is comparable in scale to this mutation's shift.
    No single min/max band admits the correct distribution's low tail while
    excluding the mutated distribution's high tail. The MEANS, however, are
    cleanly separated (0.997 vs 0.944, a ~0.053 gap versus a combined std of
    ~0.011) -- so this test keeps a wide per-row band only for gross errors
    (a dropped substitution structure, a halved match length) and adds a
    tight check on the ratio's OWN MEAN specifically to catch a systematic
    few-minute shift, which is the mutation's actual signature. Confirmed:
    with bounds [0.96, 1.03], the correct build's mean (0.997) passes and the
    mutated build's mean (0.944) fails. Reverted the source and rebuilt the
    correct parquet afterward. Full numbers: task-3-report.md fix round 1.
    """
    import json as _json

    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)

    # Independent oracle: the "45 + max 2H eventSec" formula duplicated as
    # literal code, NOT a call to bwpb.collect_match_lengths -- see the
    # docstring above for why sharing that function defeated the test.
    match_length: dict = {}
    for league in bwpb.WYSCOUT_LEAGUE_FILES:
        events_path = config.WYSCOUT_RAW / f"events_{league}.json"
        events = _json.loads(events_path.read_text())
        max_2h_sec: dict = {}
        for event in events:
            if event.get("matchPeriod") != "2H":
                continue
            sec = event.get("eventSec")
            if sec is None:
                continue
            match_id = event["matchId"]
            if sec > max_2h_sec.get(match_id, 0.0):
                max_2h_sec[match_id] = sec
        for match_id, sec in max_2h_sec.items():
            match_length[match_id] = 45.0 + sec / 60.0

    per_team = df.groupby(["game_id", "team_id"])["minutes"].sum()
    ml = per_team.index.get_level_values("game_id").map(match_length)
    ratio = per_team / (11 * ml)

    # Wide per-row band: only catches a gross error (e.g. a totally dropped
    # substitution structure), NOT this mutation class -- see docstring.
    assert ratio.between(0.80, 1.15).all(), (
        f"implausible team-minutes/(11 x match_length) ratio: "
        f"min={ratio.min():.4f}, max={ratio.max():.4f}"
    )
    # Tight mean check: THIS is what catches a systematic few-minute
    # match-length shift (measured correct mean 0.997 vs measured mutated
    # mean 0.944 -- see docstring).
    assert 0.96 <= ratio.mean() <= 1.03, (
        f"team-minutes/(11 x match_length) ratio mean {ratio.mean():.4f} outside "
        "[0.96, 1.03] -- consistent with a systematic match-length shift"
    )


@requires_output
def test_late_entry_clamp_magnitude_matches_the_measured_corpus_baseline():
    """I2 (fix round 1): the per-row _MAX_LATE_ENTRY_SLACK_MIN guard (10 min)
    only catches one row blowing up; it has no power against a SYSTEMATIC
    shift (e.g. a future match-length regression that shortens every match by
    a few minutes) that pushes hundreds of individually-small gaps past the
    clamp while every single one stays under 10 minutes and nothing raises.

    Re-parses the real corpus via bwpb.build_all_rows(clamp_log=...) --
    the exact function main() uses -- so this exercises the real parsing
    path, not a re-implementation of it. Bounds match main()'s own
    _MAX_CLAMPED_ROWS/_MAX_CLAMPED_GAP_MIN, with the measured baseline (14
    rows, 1.85 min max, 2026-07-30) in the assertion message so a future
    reader knows what "normal" looked like.
    """
    clamp_log: list = []
    bwpb.build_all_rows(clamp_log=clamp_log)

    assert len(clamp_log) <= bwpb._MAX_CLAMPED_ROWS, (
        f"{len(clamp_log)} rows hit the late-entry clamp (measured baseline: 14) -- "
        f"exceeds the {bwpb._MAX_CLAMPED_ROWS}-row bound; investigate before trusting "
        "downstream per-90 stats"
    )
    assert max(clamp_log) <= bwpb._MAX_CLAMPED_GAP_MIN, (
        f"max clamp gap {max(clamp_log):.2f} min (measured baseline: 1.85 min) -- exceeds "
        f"the {bwpb._MAX_CLAMPED_GAP_MIN}-minute bound; investigate before trusting "
        "downstream per-90 stats"
    )


@requires_output
def test_player_name_full_is_populated_and_non_empty():
    """I1c (Task 5 review, fix round 1): every row must carry a decoded full
    name, not just the shortName-based player_name."""
    df = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    assert "player_name_full" in df.columns
    assert df["player_name_full"].notna().all()
    assert (df["player_name_full"].str.strip() != "").all()


@requires_cross_era
def test_player_name_full_matches_statsbomb_for_at_least_600_qualified_players():
    """I1c (Task 5 review, fix round 1): player_name (shortName, "L. Messi")
    shares almost nothing with StatsBomb's full legal name ("Lionel Andrés
    Messi Cuccittini") -- exact match on those two alone finds only 2 players.
    player_name_full (decoded firstName + lastName) exists so Task 7's
    cross-era check has a name to match players on.

    600 is a floor well below the measured count (see task-5-report.md for
    the exact number from this build) -- set low enough to survive future
    refits and catch only a genuine name-format regression, not to pin the
    exact figure.
    """
    wy = pd.read_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET)
    wy_minutes = wy.groupby(["player_id", "player_name_full"])["minutes"].sum().reset_index()
    wy_qualified = wy_minutes[wy_minutes["minutes"] >= config.PAOE_MIN_MINUTES]

    sb = pd.read_parquet(config.PLAYER_BASE_PARQUET)
    sb_minutes = sb.groupby(["player_id", "player_name"])["minutes"].sum().reset_index()
    sb_qualified = sb_minutes[sb_minutes["minutes"] >= config.PAOE_MIN_MINUTES]

    sb_names = set(sb_qualified["player_name"].str.strip())
    wy_names = set(wy_qualified["player_name_full"].str.strip())
    matched = sb_names & wy_names
    print(
        f"\ncross-era name match: {len(matched)} players with >= "
        f"{config.PAOE_MIN_MINUTES} minutes in both eras "
        f"(StatsBomb pool {len(sb_names)}, Wyscout pool {len(wy_names)})"
    )
    assert len(matched) >= 600, len(matched)
