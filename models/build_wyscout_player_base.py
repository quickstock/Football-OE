"""Wyscout player-match base table: minutes played and coarse role, one row per
(game_id, player_id) for every player who actually featured in a Wyscout 2017/18
club-league match.

Reads raw Wyscout ``matches_{league}.json`` (lineups/substitutions) and
``events_{league}.json`` (red-card/second-yellow tags), plus
``data/processed/games.parquet`` and ``data/raw/wyscout/players.json``, and
writes ``data/processed/wyscout_player_match_base.parquet``. This is the
Wyscout-side counterpart to ``models/build_player_base.py`` (StatsBomb), built
so Phase 3's cross-era validation has a real minutes/role table for the
2017/18 corpus to compare against.

Corrects a wrong project assumption
------------------------------------
CLAUDE.md and HANDOFF.md previously implied Wyscout has no lineup data (see
``build_player_base.py``'s own docstring: "Wyscout has no lineup files at
all"). It does, at 100% coverage: every club-league team-match in
``matches_{league}.json`` carries ``teamsData[team_id].formation`` with an
11-player ``lineup``, a ``bench``, and a ``substitutions`` list
(``playerIn``/``playerOut``/``minute``, absolute match minutes). Confirmed by
direct enumeration: 760/760 England team-matches, and 3,652/3,652 across all
five club-league files, have ``hasFormation: 1``. This script is that
correction, not just the doc update.

Scope: the four Big-5 leagues plus Germany (``England``, ``Spain``, ``Italy``,
``Germany``, ``France``) -- 1,826 matches. ``matches_European_Championship.json``
and ``matches_World_Cup.json`` are deliberately excluded: internationals are
out of scope for this project (CLAUDE.md/HANDOFF.md scope Wyscout to the
2017/18 club leagues throughout).

Dismissal minutes ARE recoverable -- from events primarily, formation as a
documented fallback for one row
------------------------------------------------------------------------------
``formation`` lineup/bench entries carry a ``redCards`` field. Fix round 1
(task-3 review) corrected an earlier overstatement in this docstring: the
field is unreliable **as a flag** (it is not a 0/1 count -- confirmed
directly against the raw data that every non-"0" value across the sampled
England entries is a number that looks exactly like the dismissal MINUTE,
e.g. ``redCards: "70"``, ``redCards: "93"``, never a plain small count like
``"1"``), but it turns out to be reliable **as a minute** whenever it is
non-zero -- a source-side encoding artefact (the summary field holds the
event minute instead of a count), not a documented convention, but a
consistent one. So this script's PRIMARY source is still
``events_{league}.json``, which carries tag id 1701 ("red_card") and 1703
("second_yellow_card") on the disciplinary event itself, each with
``matchPeriod`` ("1H"/"2H") and ``eventSec`` -- exactly analogous to SPADL's
``time_seconds`` (Phase 1 hazard): ``eventSec`` RESETS at the start of 2H,
while ``formation.substitutions`` minutes are already absolute match minutes.
So a raw ``eventSec`` must be converted before it is comparable to a
substitution minute: ``event_minute()`` below does ``eventSec / 60`` for "1H"
and ``45 + eventSec / 60`` for "2H". Getting this backwards would make every
second-half dismissal look like a first-half one and silently over-truncate
minutes for the rest of the match -- the direct Wyscout analogue of the
Phase 1 StatsBomb bug where sent-off players kept being tracked and minutes
inflated in ~90% of dismissal rows.

The events-tagged dismissal count does not exactly match the formation flag
count -- measured and reconciled rather than silently picked: on England
alone, 41 tagged (match, player) pairs across 37 matches vs 39
formation-flagged; across all five leagues, 332 tagged pairs vs 331
formation-flagged, with 330 confirmed by both. Both discrepancies were
confirmed by direct inspection to be genuine, not double-counted or
off-squad (full breakdown in task-3-report.md):

- 2 tagged-only (both England, both second-yellow): formation's own
  ``redCards`` field is left at ``"0"`` for these two, but ``yellowCards``
  holds the dismissal minute instead ("79", "91") -- the same encoding
  artefact on the wrong field. Events are authoritative here; nothing to
  fall back to.
- 1 formation-only: France, game 2500725, player 25562 (M. Amalfitano).
  ``redCards: "70"``, but NO tagged event (1701/1703) exists anywhere in
  ``events_France.json`` for this player in this match -- the events stream
  simply never tagged this one dismissal. This is the ONE row (of 50,587) in
  the whole corpus where ``dismissals.get(player_id)`` is ``None`` despite a
  real dismissal having happened, and the ONLY place ``parse_team_formation``
  falls back to formation's ``redCards`` field, treating its value as the
  dismissal minute directly (confirmed safe: it is never "0" when used this
  way, and never collides with a real tagged dismissal since the fallback
  only fires when no tagged dismissal was found for that player). Before this
  fix, Amalfitano incorrectly got the full match length (94 min); the
  fallback corrects this to ~70.

Bench players never introduced (0 minutes) are OMITTED, not emitted as
zero-minute rows -- the same decision build_player_base.py made for StatsBomb's
unused substitutes, for the same reason (a 0-minute row with no meaningful
role/context would corrupt downstream per-90 and role-conditioned aggregates
more than it would help).

Two more raw-data quirks, confirmed empirically, that a naive parse would trip
over:

1. ``formation.substitutions`` is occasionally the LITERAL STRING ``"null"``
   (not JSON ``null``, not ``[]``) -- confirmed on 6 team-formations across
   the 5-league corpus. Iterating over a string yields its characters, which
   silently corrupts the substitution list instead of raising. Normalized to
   ``[]`` by ``normalize_substitutions()``.
2. ``substitutions[].playerIn`` is occasionally ``0`` -- the same Wyscout
   sentinel documented in CLAUDE.md for SPADL action rows (16,154 there).
   Confirmed on 8 substitutions across 3 Italian matches. The incoming
   player's identity is genuinely unknown, so no row can be built for them;
   ``playerOut`` is unaffected and still ends that player's minutes normally.

Match length: not assumed to be 90 (Phase 1 hazard). Wyscout carries no
explicit final-whistle event (StatsBomb's independent "Half End" oracle has
no Wyscout analogue), so, per the task spec, match length is derived as each
match's own maximum ``2H`` ``eventSec`` plus a nominal 45 (i.e. treating the
first half as exactly 45 real minutes and adding the second half's own
measured real duration, including its stoppage time) -- consistent with the
same absolute-minute convention ``substitutions[].minute`` already uses.
Measured distribution (n=1,826): see task-3-report.md for the exact
percentiles; comparable in shape to Phase 1's StatsBomb figure (mean 95.0,
std 2.9).

Because this estimate is the LAST recorded 2H event, not the true final
whistle, a very-late substitution's own recorded minute can occasionally
exceed it by a small amount (confirmed: 14 of 50,587 rows, worst case 1.85
minutes, all 14 independently confirmed in fix-round-1 review to be genuine
stoppage-time substitutions, not a parsing bug) -- the Wyscout analogue of
Phase 1's Important 4 (SPADL's time_seconds understating the true final
whistle by up to 3.17 min for StatsBomb). Wyscout has no independent oracle
to correct the estimate itself, so this script clamps the resulting small
negative duration to 0 minutes (rather than raising, since it is bounded and
expected).

Fix round 1 (I2): the 10-minute ``_MAX_LATE_ENTRY_SLACK_MIN`` raise-guard
only catches a single row blowing up, not a systematic shift (e.g. a future
change to the match-length derivation that shortens every match by a few
minutes, silently turning hundreds of legitimate late-stoppage substitutes
into 0-minute rows while every individual gap stays under 10 minutes and
nothing raises). So ``main()`` separately checks the AGGREGATE clamp
magnitude against the measured baseline (14 rows, 1.85 min max) with real but
finite headroom (``_MAX_CLAMPED_ROWS`` = 20, ``_MAX_CLAMPED_GAP_MIN`` = 2.5)
and raises if either is exceeded, rather than only warning -- a systematic
drift must stop the build, not silently poison every downstream per-90
calculation.

Task 5 review, fix round 1 (I1c) -- ``player_name_full`` added
------------------------------------------------------------------------------
``player_name`` (``players.json``'s ``shortName``, e.g. "L. Messi") shares
almost nothing with StatsBomb's full legal name ("Lionel Andrés Messi
Cuccittini"); exact matching on those two alone finds only 2 players across
both corpora, which is not enough for Task 7's cross-era name matching.
``players.json`` also carries ``firstName``/``lastName``, which are
sometimes DOUBLE-escaped on disk (see ``decode_wyscout_name``'s docstring);
decoding and concatenating them (``player_name_full``) reproduces StatsBomb's
``player_name`` string exactly for players confirmed in both eras. Measured
2026-07-30: this takes cross-era name matching from 2 to several hundred
players with >=900 minutes in both eras (see task-5-report.md for the exact
count from the real build). ``player_name`` (shortName) is kept unchanged
alongside it, not replaced.

Usage:
    .venv/bin/python models/build_wyscout_player_base.py
        Full build from data/raw/wyscout/{matches,events}_{league}.json (five
        club leagues), data/raw/wyscout/players.json, and
        data/processed/games.parquet, writing
        data/processed/wyscout_player_match_base.parquet.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

# Allow `python models/build_wyscout_player_base.py` (direct execution) to
# resolve `data.config`. See models/build_player_base.py for the identical
# pattern and rationale.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402

# Club leagues in scope -- deliberately excludes matches_European_Championship.json
# and matches_World_Cup.json (internationals out of scope for this project).
WYSCOUT_LEAGUE_FILES = ["England", "Spain", "Italy", "Germany", "France"]

# tags2name.csv: 1701 red_card, 1703 second_yellow_card. An ordinary yellow
# (1702) never ends a player's involvement.
DISMISSAL_TAG_IDS = frozenset({1701, 1703})

VALID_ROLE_CODES = frozenset({"GK", "DF", "MD", "FW"})

OUTPUT_COLUMNS = [
    "game_id", "player_id", "player_name", "player_name_full", "team_id",
    "competition_name", "season_name", "minutes", "role_code", "is_starter",
]

# Worst measured late-entry gap is 1.85 min (see module docstring); this is a
# generous multiple of that, so a genuinely broken match_length or substitution
# minute still raises rather than getting silently clamped away.
_MAX_LATE_ENTRY_SLACK_MIN = 10.0

# Small float-safety margin for the dismissal-in-range stop condition below --
# not a real tolerance for bad data, just rounding slack.
_DISMISSAL_RANGE_SLACK_MIN = 0.1

# I2 (fix round 1): aggregate bounds on the late-entry clamp, measured on the
# real corpus at 14 rows / 1.85 min max. These carry real headroom (not a
# guessed round number) but must still catch a SYSTEMATIC shift -- e.g. a
# future match-length regression that quietly turns hundreds of legitimate
# late-stoppage substitutes into 0-minute rows while each individual gap
# stays under _MAX_LATE_ENTRY_SLACK_MIN and never trips that guard alone.
_MAX_CLAMPED_ROWS = 20
_MAX_CLAMPED_GAP_MIN = 2.5

# Formation's own redCards/yellowCards fields are NOT reliable dismissal
# FLAGS ("0" vs non-zero) but ARE reliable as a MINUTE whenever non-zero
# (fix round 1, M1 -- see module docstring). "null" is defensive: never
# observed on redCards in the real corpus, but goals/yellowCards do use it
# elsewhere in the same records.
_REDCARDS_NON_DISMISSAL_VALUES = frozenset({"0", "null", None})


# --- pure functions -----------------------------------------------------
# No I/O anywhere below: these take already-loaded, in-memory JSON, so
# tests/test_wyscout_player_base.py's unit tests run in milliseconds against
# inline fixture dicts -- no parquet, no network, no multi-hundred-MB event
# files.

def decode_wyscout_name(value: str | None) -> str | None:
    """Recover the real character from a DOUBLE-escaped name field.

    Fix round 1 (I1c), Task 5 review: ``players.json``'s ``firstName``/
    ``lastName`` fields are sometimes double-escaped on disk -- the raw JSON
    text contains a literal backslash followed by ``uXXXX`` (e.g.
    ``Andr\\u00e9s``) rather than the actual accented character, so a single
    ``json.loads`` pass leaves the literal escape sequence sitting in the
    parsed string instead of decoding it. Confirmed directly: Messi's
    ``firstName`` ``"Lionel Andr\\u00e9s"`` decodes to exactly ``"Lionel
    Andrés"``, and concatenated with his decoded ``lastName`` ("Messi
    Cuccittini") reproduces StatsBomb's ``player_name`` string for the same
    player character for character.

    ``encode("latin1", "backslashreplace")`` round-trips any character
    outside Latin-1 back through its own escape sequence rather than raising,
    so this is safe to call even on a name that was NOT double-escaped in the
    first place -- the decode is then a no-op.
    """
    if value is None:
        return value
    return value.encode("latin1", "backslashreplace").decode("unicode_escape")


def normalize_substitutions(raw_subs) -> list:
    """``formation.substitutions`` is usually a list, but confirmed on 6
    team-formations (5-league corpus) to sometimes be the literal STRING
    ``"null"`` rather than JSON ``null``/``[]``. Iterating over a string
    silently yields its characters instead of raising, so this must be
    normalized explicitly rather than trusted as already being a list.
    """
    if raw_subs is None or raw_subs == "null":
        return []
    return raw_subs


def event_minute(match_period: str, event_sec: float) -> float:
    """Convert a period-relative ``eventSec`` to an absolute match minute.

    ``eventSec`` restarts at 0 for "2H" (confirmed empirically, exactly like
    SPADL's ``time_seconds`` -- Phase 1 hazard), while
    ``formation.substitutions[].minute`` is already absolute. Getting the "2H"
    branch wrong (e.g. using raw ``eventSec / 60`` for both halves) makes
    every second-half dismissal look like a first-half one.
    """
    if match_period == "1H":
        return event_sec / 60.0
    if match_period == "2H":
        return 45.0 + event_sec / 60.0
    raise ValueError(f"unexpected matchPeriod {match_period!r} (expected '1H' or '2H')")


def collect_match_lengths(events: list) -> dict:
    """game_id -> match length in minutes, per the task spec: 45 + (that
    match's own maximum "2H" eventSec, in minutes).

    Not assumed to be 90 (Phase 1 hazard) -- see module docstring for the
    measured distribution and why this particular derivation (rather than an
    independent final-whistle oracle, which Wyscout's event schema has no
    equivalent of) was used.
    """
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
    return {match_id: 45.0 + sec / 60.0 for match_id, sec in max_2h_sec.items()}


def collect_dismissals(events: list) -> dict:
    """game_id -> {player_id: earliest dismissal minute}, from events tagged
    1701 (red card) or 1703 (second yellow card).

    ``min()`` over duplicate tags for the same (match, player) is a defensive
    choice (confirmed: never triggered on the real corpus -- no (match,
    player) pair carries more than one dismissal-type tag) -- the real
    send-off is whichever happened first, mirroring
    ``build_player_base._dismissal_seconds``'s identical defensive ``min()``.
    """
    out: dict = {}
    for event in events:
        tags = event.get("tags") or []
        tag_ids = {tag.get("id") for tag in tags}
        if not (tag_ids & DISMISSAL_TAG_IDS):
            continue
        match_id = event["matchId"]
        player_id = event["playerId"]
        minute = event_minute(event["matchPeriod"], event["eventSec"])
        per_match = out.setdefault(match_id, {})
        per_match[player_id] = min(per_match.get(player_id, minute), minute)
    return out


def parse_team_formation(
    team: dict, game_id: int, match_length: float, dismissals: dict, clamp_log: list = None
) -> list:
    """One team's raw ``teamsData[team_id]`` dict -> row dicts for every
    player who actually featured this match.

    ``dismissals`` is ``{player_id: dismissal_minute}``, already scoped to
    this one ``game_id`` by the caller (mirrors ``match_end_minute`` being a
    single float per call in ``build_player_base.parse_lineup``).

    ``clamp_log`` (fix round 1, I2), if given a list, gets the magnitude
    (minutes) of every late-entry clamp appended to it -- so the caller can
    check the AGGREGATE clamp count/magnitude against measured bounds, not
    just each individual row against ``_MAX_LATE_ENTRY_SLACK_MIN``. ``None``
    (the default) skips this bookkeeping entirely -- used by the fixture
    tests below, which don't care about corpus-wide aggregates.

    Bench players never introduced (not a starter, never appear in
    ``substitutions[].playerIn``) are OMITTED -- see module docstring for the
    rationale (mirrors ``build_player_base.parse_lineup``'s identical decision
    for StatsBomb's unused substitutes).
    """
    team_id = int(team["teamId"])
    formation = team["formation"]
    lineup = formation.get("lineup") or []
    bench = formation.get("bench") or []
    starter_ids = {p["playerId"] for p in lineup}
    all_ids = starter_ids | {p["playerId"] for p in bench}

    # Fix round 1, M1: formation's redCards field is not a reliable FLAG, but
    # is reliable as a MINUTE whenever non-zero (see module docstring). Kept
    # only as a fallback for the rare case (currently exactly 1 row in the
    # whole corpus) where no tagged events-based dismissal exists.
    redcards_minute_fallback = {
        p["playerId"]: p.get("redCards")
        for p in lineup + bench
        if p.get("redCards") not in _REDCARDS_NON_DISMISSAL_VALUES
    }

    subs = normalize_substitutions(formation.get("substitutions"))
    sub_on: dict = {}
    sub_off: dict = {}
    for sub in subs:
        player_in, player_out, minute = sub["playerIn"], sub["playerOut"], float(sub["minute"])
        if player_in == 0:
            # Wyscout sentinel (CLAUDE.md hazard) -- also occurs in
            # substitutions, not just SPADL action rows. The incoming
            # player's identity is unknown, so no row can be built for them;
            # playerOut is unaffected.
            pass
        else:
            sub_on[player_in] = min(sub_on.get(player_in, minute), minute)
        sub_off[player_out] = min(sub_off.get(player_out, minute), minute)

    rows = []
    for player_id in all_ids:
        if player_id in starter_ids:
            entry = 0.0
            is_starter = True
        elif player_id in sub_on:
            entry = sub_on[player_id]
            is_starter = False
        else:
            continue  # unused substitute: never introduced, omitted

        exit_minute = sub_off.get(player_id, match_length)

        dismissal = dismissals.get(player_id)
        if dismissal is None and player_id in redcards_minute_fallback:
            # Fix round 1, M1: only reached when no tagged events dismissal
            # exists for this player -- currently exactly one row in the
            # whole corpus (France, game 2500725, player 25562). See module
            # docstring for the full justification.
            dismissal = float(redcards_minute_fallback[player_id])
        if dismissal is not None:
            if not (entry - _DISMISSAL_RANGE_SLACK_MIN <= dismissal <= match_length + _DISMISSAL_RANGE_SLACK_MIN):
                raise ValueError(
                    f"game {game_id} player {player_id}: dismissal minute {dismissal:.2f} "
                    f"falls outside [{entry:.2f}, {match_length:.2f}] -- stop condition, "
                    "investigate rather than silently truncate"
                )
            exit_minute = min(exit_minute, dismissal)

        raw_minutes = exit_minute - entry
        if raw_minutes < -_MAX_LATE_ENTRY_SLACK_MIN:
            raise ValueError(
                f"game {game_id} player {player_id}: computed {raw_minutes:.2f} minutes "
                f"(entry={entry:.2f}, exit={exit_minute:.2f}, match_length={match_length:.2f}) "
                f"-- exceeds the {_MAX_LATE_ENTRY_SLACK_MIN}-minute late-entry slack, so this "
                "is not the known benign rounding gap; investigate rather than clamp"
            )
        if raw_minutes < 0 and clamp_log is not None:
            clamp_log.append(-raw_minutes)
        minutes = round(max(raw_minutes, 0.0))

        rows.append({
            "game_id": game_id,
            "player_id": int(player_id),
            "team_id": team_id,
            "minutes": minutes,
            "is_starter": is_starter,
        })
    return rows


# --- I/O + orchestration -------------------------------------------------

def _log(msg: str) -> None:
    print(msg, flush=True)


def _summarise(df: pd.DataFrame, match_length: dict, clamp_log: list) -> None:
    _log("\n" + "=" * 72)
    _log("WYSCOUT PLAYER-MATCH BASE TABLE")
    _log("=" * 72)
    _log(f"  rows: {len(df):,}  games: {df['game_id'].nunique():,}  "
         f"players: {df['player_id'].nunique():,}")
    _log("  role_code distribution:")
    for role, n in df["role_code"].value_counts().items():
        _log(f"    {role:<4} {n:>7,}  ({n / len(df):.1%})")

    ml = pd.Series(match_length, name="match_length")
    ml = ml.loc[ml.index.isin(df["game_id"].unique())]
    _log("  match_length (minutes) -- describe:")
    for line in ml.describe().to_string().splitlines():
        _log(f"    {line}")

    per_team = df.groupby(["game_id", "team_id"])["minutes"].sum()
    ratio = per_team / (11 * per_team.index.get_level_values("game_id").map(match_length))
    _log("  team_minutes / (11 x match_length) -- describe:")
    for line in ratio.describe().to_string().splitlines():
        _log(f"    {line}")

    # M2 (fix round 1): disclose the zero-minute rows explicitly, same as
    # CLAUDE.md already does for StatsBomb's 4 legitimate zero-minute rows,
    # so the per-90-guard note in CLAUDE.md covers both providers.
    n_zero = int((df["minutes"] == 0).sum())
    n_clamped = len(clamp_log)
    max_clamp_gap = max(clamp_log) if clamp_log else 0.0
    _log(f"  zero-minute rows: {n_zero:,} ({n_clamped:,} from the late-entry clamp below, "
         f"{n_zero - n_clamped:,} from rounding a sub-0.5-minute cameo down to 0)")
    _log(f"  late-entry clamp: {n_clamped} row(s), max gap {max_clamp_gap:.2f} min "
         f"(bounds: <= {_MAX_CLAMPED_ROWS} rows, <= {_MAX_CLAMPED_GAP_MIN} min)")


def build_all_rows(clamp_log: list = None) -> tuple:
    """Parse every club-league match across all 5 raw league files into row
    dicts, returning ``(rows, match_length_by_game)``.

    Used by ``main()`` for the real build, and directly by
    ``tests/test_wyscout_player_base.py``'s build-dependent tests (I2's clamp
    magnitude check) so the test exercises the exact parsing path the real
    build uses, rather than a re-implementation of it that could silently
    diverge. (The I1 fix's reconciliation test deliberately does NOT use this
    function's ``match_length`` for its independent oracle -- see that test's
    docstring for why.)
    """
    rows: list = []
    all_match_length: dict = {}
    n_teamformations = 0
    for league in WYSCOUT_LEAGUE_FILES:
        matches_path = config.WYSCOUT_RAW / f"matches_{league}.json"
        events_path = config.WYSCOUT_RAW / f"events_{league}.json"
        if not matches_path.exists() or not events_path.exists():
            raise SystemExit(f"{matches_path} or {events_path} not found -- run data/fetch_wyscout.py first")

        _log(f"[{league}] loading {events_path.name}...")
        t0 = time.time()
        events = json.loads(events_path.read_text())
        match_length = collect_match_lengths(events)
        dismissals_by_match = collect_dismissals(events)
        _log(f"  {len(events):,} events, {len(match_length)} matches with 2H events, "
             f"{sum(len(d) for d in dismissals_by_match.values())} tagged dismissals "
             f"({time.time() - t0:.1f}s)")
        all_match_length.update(match_length)

        matches = json.loads(matches_path.read_text())
        for match in matches:
            match_id = match["wyId"]
            if match_id not in match_length:
                raise ValueError(f"[{league}] match {match_id}: no 2H events found to derive match_length")
            ml = match_length[match_id]
            match_dismissals = dismissals_by_match.get(match_id, {})
            for team in match["teamsData"].values():
                n_teamformations += 1
                rows.extend(parse_team_formation(team, match_id, ml, match_dismissals, clamp_log=clamp_log))

    _log(f"\n{n_teamformations:,} team-formations parsed -> {len(rows):,} player-match rows")
    return rows, all_match_length


def _quarantined_game_ids() -> set[int]:
    """Game ids build_spadl deliberately refused, or an empty set if it never ran.

    Returns empty rather than raising when the file is absent so a corpus built
    before the quarantine existed still works; the caller's own assertion then
    behaves exactly as it did before.
    """
    if not config.QUARANTINED_GAMES_JSON.exists():
        return set()
    return {int(row["game_id"]) for row in json.loads(config.QUARANTINED_GAMES_JSON.read_text())}


def main() -> int:
    started = time.time()

    if not config.GAMES_PARQUET.exists():
        raise SystemExit(f"{config.GAMES_PARQUET} not found -- run models/build_spadl.py first")

    games = pd.read_parquet(config.GAMES_PARQUET)
    club_games = games[
        (games["provider"] == "wyscout")
        & (~games["competition_name"].isin(["World Cup", "European Championship"]))
    ]
    _log(f"games.parquet: {len(games):,} total, {len(club_games):,} wyscout club-league games")

    clamp_log: list = []
    rows, all_match_length = build_all_rows(clamp_log=clamp_log)

    if not rows:
        raise ValueError("no player rows parsed -- refusing to write an empty table")

    # I2 (fix round 1): a SYSTEMATIC shift in match-length derivation could
    # push hundreds of individually-small late-entry gaps past the clamp
    # without any single one tripping _MAX_LATE_ENTRY_SLACK_MIN. Check the
    # aggregate against the measured baseline (14 rows, 1.85 min max) instead
    # of only the per-row guard.
    max_clamp_gap = max(clamp_log) if clamp_log else 0.0
    if len(clamp_log) > _MAX_CLAMPED_ROWS or max_clamp_gap > _MAX_CLAMPED_GAP_MIN:
        raise ValueError(
            f"late-entry clamp exceeded expected bounds: {len(clamp_log)} row(s) clamped "
            f"(limit {_MAX_CLAMPED_ROWS}), max gap {max_clamp_gap:.2f} min "
            f"(limit {_MAX_CLAMPED_GAP_MIN}) -- measured baseline is 14 rows / 1.85 min; "
            "investigate before trusting downstream per-90 stats (a systematic match-length "
            "shift can push many small gaps past the clamp without any one exceeding "
            "_MAX_LATE_ENTRY_SLACK_MIN)"
        )

    df = pd.DataFrame(rows)
    _log(f"({time.time() - started:.1f}s elapsed)")

    # player_id == 0 sentinel (CLAUDE.md hazard) -- must never reach the output.
    if (df["player_id"] == 0).any():
        raise ValueError("player_id == 0 (Wyscout sentinel) leaked into the output rows")

    if df.duplicated(subset=["game_id", "player_id"]).any():
        raise ValueError("duplicate (game_id, player_id) rows in wyscout_player_match_base output")

    # Join player_name / player_name_full / role_code from players.json.
    players_raw = json.loads((config.WYSCOUT_RAW / "players.json").read_text())
    players = pd.DataFrame(players_raw).rename(columns={"wyId": "player_id"})
    players["role_code"] = players["role"].apply(lambda r: r["code2"])
    # I1c (fix round 1): player_name (shortName, "L. Messi") shares almost
    # nothing with StatsBomb's full legal name ("Lionel Andrés Messi
    # Cuccittini") -- exact matching on those two alone finds only 2 players
    # across both corpora. player_name_full (decoded firstName + lastName)
    # is built specifically so Task 7's cross-era check has a name to match
    # players on; see decode_wyscout_name's docstring for the double-escaping
    # this corrects.
    players["player_name_full"] = (
        players["firstName"].apply(decode_wyscout_name).str.strip()
        + " "
        + players["lastName"].apply(decode_wyscout_name).str.strip()
    )
    players = players[["player_id", "shortName", "player_name_full", "role_code"]].rename(
        columns={"shortName": "player_name"}
    )

    unmapped_roles = set(players["role_code"].unique()) - VALID_ROLE_CODES
    if unmapped_roles:
        raise ValueError(f"players.json has role.code2 values outside {VALID_ROLE_CODES}: {unmapped_roles}")

    empty_full_names = players[players["player_name_full"].str.strip() == ""]
    if len(empty_full_names):
        raise ValueError(
            f"{len(empty_full_names)} players.json entries produced an empty "
            f"player_name_full -- player_ids: {sorted(empty_full_names['player_id'].unique())[:10]}"
        )

    df = df.merge(players, on="player_id", how="left")
    missing_players = df[df["role_code"].isna()]
    if len(missing_players):
        raise ValueError(
            f"{len(missing_players)} player-match row(s) have no players.json entry -- "
            f"player_ids: {sorted(missing_players['player_id'].unique())[:10]}"
        )

    # Join competition_name / season_name from games.parquet.
    df = df.merge(club_games[["game_id", "competition_name", "season_name"]], on="game_id", how="left")
    missing_games = df[df["competition_name"].isna()]
    if len(missing_games):
        # build_spadl quarantines games whose coordinate frame is wrong, so some
        # absences from games.parquet are deliberate. Those rows are dropped;
        # anything else is still a real defect and still raises. Loosening this
        # to "tolerate any missing game" would discard the check entirely.
        quarantined = _quarantined_game_ids()
        unexplained = missing_games[~missing_games["game_id"].isin(quarantined)]
        if len(unexplained):
            raise ValueError(
                f"{len(unexplained)} player-match row(s) have no matching club-league game in "
                f"games.parquet and are NOT quarantined -- game_ids: "
                f"{sorted(unexplained['game_id'].unique())[:10]}"
            )
        dropped = sorted(missing_games["game_id"].unique())
        _log(f"dropping {len(missing_games)} player-match row(s) from {len(dropped)} "
             f"quarantined game(s): {dropped}")
        df = df[df["competition_name"].notna()].reset_index(drop=True)

    df = df[OUTPUT_COLUMNS]
    for col in ("game_id", "player_id", "team_id", "minutes"):
        df[col] = df[col].astype("int64")
    df["is_starter"] = df["is_starter"].astype(bool)

    if df.duplicated(subset=["game_id", "player_id"]).any():
        raise ValueError("duplicate (game_id, player_id) rows after joins")

    n_games_covered = df["game_id"].nunique()
    if n_games_covered != len(club_games):
        raise ValueError(
            f"covered {n_games_covered} games, expected {len(club_games)} "
            "(the wyscout club-league subset of games.parquet)"
        )

    _summarise(df, all_match_length, clamp_log)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.WYSCOUT_PLAYER_BASE_PARQUET, engine="pyarrow", index=False)
    _log(f"\nwrote {config.WYSCOUT_PLAYER_BASE_PARQUET} "
         f"({config.WYSCOUT_PLAYER_BASE_PARQUET.stat().st_size / 1e6:.2f} MB)")
    _log(f"total wall clock: {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
