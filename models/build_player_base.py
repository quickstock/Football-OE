"""Per-player-match base table: minutes played and position groups.

Reads raw StatsBomb lineup files (data/raw/statsbomb/lineups/{match_id}.json)
plus data/processed/{games,spadl_actions}.parquet, and writes
data/processed/player_match_base.parquet -- one row per (game_id, player_id)
for every player who actually appeared in that match. This is the base table
every player-level metric in later phases (per-90 rates, role-conditioned
value added, etc.) is computed against, so two things matter more than usual
here: `position_group` must never silently misclassify a position, and
`minutes` must never be systematically wrong.

StatsBomb-only by construction
-------------------------------
Wyscout has no lineup files at all (Task 5's data-hazards note), so this task
filters games.parquet to `provider == "statsbomb"` explicitly -- 1,551 of the
3,492 total games -- rather than relying on lineup-file-not-found to skip
Wyscout rows incidentally. team_id/player_id are provider-scoped with no
crosswalk (also Task 5), which this StatsBomb-only scope sidesteps by
construction; no code path here ever mixes a Wyscout id into a StatsBomb
aggregation.

Two non-obvious properties of the raw data, confirmed empirically rather than
assumed (see task-7-report.md for the full audit) before writing any of the
logic below:

1. Lineup `positions[].from`/`.to` are CONTINUOUS whole-match elapsed time,
   not period-relative. e.g. a single spell can run `from: "00:00"` (period 1)
   `to: "63:44"` (period 2) with no reset at the 45-minute mark -- confirmed by
   sampling players with multiple position spells across period boundaries.
   So `minutes_from_spans`/`_span_seconds` below need no period arithmetic at
   all: "MM:SS" is parsed directly as match-elapsed time.

2. SPADL's `time_seconds` (in spadl_actions.parquet), by contrast, DOES reset
   to 0 at the start of every period -- confirmed empirically: period 1's max
   time_seconds clusters at ~2770s (46.2 min) and period 2's max ALSO clusters
   at ~2920s (48.7 min) per game, not at ~5700s as it would if period 2
   continued period 1's clock. A naive `actions.groupby("game_id").time_seconds
   .max()` therefore reports roughly the final period's own length (~45-50 min)
   as the "whole match length" -- silently halving every player's minutes in
   any player who was still on the pitch at full time. The fix (`_match_end_
   minutes` below) sums each period's own max time_seconds, which empirically
   clusters at 89.5-105.5 min across all 1,551 games (mean 94.8) -- exactly the
   plausible 90-minutes-plus-stoppage band.

Fix round 1 (see task-7-report.md): two more properties, confirmed empirically
against the raw data, that the initial build got wrong.

3. Every lineup entry also carries a `cards` list -- `[{"time": "MM:SS",
   "card_type": ..., "reason": ..., "period": N}, ...]` -- confirmed directly
   against real files (e.g. data/raw/statsbomb/lineups/266149.json). Exactly
   three `card_type` strings appear across the full corpus: "Yellow Card"
   (6,820), "Second Yellow" (220), "Red Card" (200); only the latter two end a
   player's involvement in the match. StatsBomb's `positions[]` does NOT
   reliably end a sent-off player's spell at the card -- in the large majority
   of the 416 matched Red Card/Second Yellow rows it instead keeps tracking
   them under a second, fictitious position with `to: null` and
   `end_reason: "Final Whistle"`, as if a vacant formation slot were
   relabelled with their name (e.g. Gorka Iraizoz Moreno, game 266149: sent
   off as a goalkeeper at 03:02, but `positions[]` shows a second spell,
   "Center Attacking Midfield", 06:09 -> null -- 92 phantom minutes, and
   because that phantom spell is also the longest one, `primary_position`
   picked it too, misclassifying a goalkeeper as CM). `cards[].time` is in the
   same continuous, whole-match-elapsed "MM:SS" clock as `positions[].from/
   .to` (point 1 above) -- confirmed directly: a card logged at time "86:56"
   in period 2 only makes sense as continuous elapsed time (a period-relative
   clock would imply an 87-minute second half). `_dismissal_seconds` /
   `_truncate_spans_at_dismissal` below truncate both the minutes sum AND the
   primary_position calculation at the card -- dropping any span that starts
   at/after the dismissal and clipping the span in progress at that instant.

4. SPADL's `time_seconds` (point 2) is the last recorded ON-BALL action in a
   period, which is always at or fractionally before the actual final
   whistle -- confirmed empirically: comparing `match_end_minutes()` against
   the raw "Half End" event's own `timestamp` field (data/raw/statsbomb/
   events/{game_id}.json; real elapsed clock within the period, independent
   of both spadl_actions.parquet and of positions[]) shows SPADL is behind the
   real final whistle in all 1,551 games, by a mean of 0.31 min and up to 3.17
   min. This is usually harmless (no one enters the pitch in that gap), but
   when a substitute IS brought on inside it (e.g. Thomas Touré, game
   3900632, on at continuous minute 96:08 while SPADL's derived match end was
   only 93.4 min) `_span_seconds` computes a negative duration. `match_end_
   minutes_from_half_end` below reads the true final whistle directly from
   the "Half End" events (NOT their `minute`/`second` fields, which use a
   different, nominal 45-minutes-per-half offset convention rather than real
   elapsed time -- confirmed noisier and not the convention `positions[]`
   uses); `main()` takes the max of it and the SPADL-derived value per game,
   which cannot understate the true final whistle and so cannot produce a
   negative span.

5. `cards[].time` IS that continuous clock (point 3) only while the minute is
   below 100. The field is rendered at a fixed two-character minute width, so a
   dismissal at minute 111 is written "11:21" and one at minute 124 is written
   "12:55" -- confirmed against the card events, which carry `minute` 111 and
   124 for exactly those two. Nothing in the string marks it as truncated, so it
   reads as a first-quarter-of-an-hour send-off and
   `_truncate_spans_at_dismissal` then discards every span the player actually
   played, emptying their spell list entirely.

   Big-5 league football never reached this: its highest dismissal minute is 98.
   It appears the moment extra time enters the corpus -- 4 of the 6 period-4
   dismissals in the men's pool are affected. `dismissal_seconds_from_events`
   below therefore reads dismissal instants from the card EVENTS, whose
   `minute`/`second` are not width-limited, and `cards[].time` survives only as
   a fallback for a card event with no player id. This is the same rule Wyscout
   already needs, and for the same reason: the lineup-level card field is a
   convenience, the event stream is the record.

Usage:
    .venv/bin/python models/build_player_base.py
        Full build from data/processed/{games,spadl_actions}.parquet and the
        raw StatsBomb lineup tree, writing data/processed/player_match_base.parquet.
    .venv/bin/python models/build_player_base.py --limit 20
        Process at most 20 StatsBomb games -- a fast smoke run over every code
        path.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

# Allow `python models/build_player_base.py` (direct execution, as the
# Makefile's `data` target and this script's own usage docstring both do) to
# resolve `data.config`. Direct execution only puts this file's own directory
# on sys.path, not the repo root, so `from data import config` would otherwise
# raise ModuleNotFoundError. Harmless no-op when already importable (e.g.
# under pytest, where conftest.py has already inserted the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models.build_spadl import SHOOTOUT_PERIOD_ID  # noqa: E402

# --- position taxonomy -------------------------------------------------------
# Derived from the DATA, not from memory: every one of the 1,551 raw lineup
# files was enumerated for its `positions[].position` strings (see
# task-7-report.md for the exact command and full counts). That scan found 24
# distinct position strings -- not the ~25 the task brief estimated -- and
# every one of the 24 is mapped below. `position_group` (further down) is a
# plain dict lookup specifically so an unmapped 25th position, should one ever
# appear in a future data pull, raises KeyError immediately instead of being
# silently absorbed into a fake "other" bucket that would corrupt every
# downstream role-conditioned metric.
POSITION_GROUPS = {
    # Goalkeeper
    "Goalkeeper": "GK",
    # Centre-backs
    "Right Center Back": "CB",
    "Left Center Back": "CB",
    "Center Back": "CB",
    # Full-backs / wing-backs
    "Right Back": "FB",
    "Left Back": "FB",
    "Right Wing Back": "FB",
    "Left Wing Back": "FB",
    # Central midfield -- defensive, central, and attacking all bucket to CM
    # per the brief ("all central midfield incl. defensive/attacking").
    "Right Defensive Midfield": "CM",
    "Left Defensive Midfield": "CM",
    "Center Defensive Midfield": "CM",
    "Right Center Midfield": "CM",
    "Left Center Midfield": "CM",
    "Center Midfield": "CM",
    "Right Attacking Midfield": "CM",
    "Left Attacking Midfield": "CM",
    "Center Attacking Midfield": "CM",
    # Wide players -- both StatsBomb's "Wing" line (more advanced) and its
    # "Midfield" wide line (Left/Right Midfield, sitting deeper in the same
    # touchline channel) are wide, not central, so both map to W per the
    # brief's "wingers/wide attacking mids".
    "Right Wing": "W",
    "Left Wing": "W",
    "Right Midfield": "W",
    "Left Midfield": "W",
    # Forwards
    "Right Center Forward": "CF",
    "Left Center Forward": "CF",
    "Center Forward": "CF",
    # The 25th position, which appeared only when the men's pool added the
    # international tournaments -- the KeyError this dict deliberately raises is
    # exactly how it was found. Mapped to CF on StatsBomb's own evidence rather
    # than by feel: their position_id ordering runs strictly back-to-front
    # (GK 1, defence 2-8, midfield 9-16, wide/attacking 17-21, forwards 22-24)
    # and Secondary Striker is 25, immediately after the forward block. The
    # players carrying it agree -- Cavani, Mario Gómez, Seferović, Gavranović,
    # Tejada. It is a withdrawn forward, not an attacking midfielder, which is
    # why it is not CM alongside "Center Attacking Midfield" (19).
    #
    # Immaterial to anything published: 16 spells, all in the World Cup, which
    # is held out of the backbone fit and is not in RANKING_TARGETS.
    "Secondary Striker": "CF",
}

PROGRESS_EVERY = 200  # games


# --- pure functions -----------------------------------------------------
# No I/O anywhere below: minutes_from_spans/position_group/parse_lineup all
# take already-loaded, in-memory data, so tests/test_player_base.py's unit
# tests run in milliseconds against a tiny fixture -- no parquet, no network.

def _parse_mmss_to_seconds(value: str) -> float:
    """'MM:SS' (minutes may exceed 90, e.g. '94:30' in stoppage time) ->
    elapsed seconds since kickoff."""
    minutes_str, seconds_str = value.split(":")
    return int(minutes_str) * 60 + float(seconds_str)


def _span_seconds(span: dict, match_end_minute: float) -> float:
    """Elapsed seconds for one position spell.

    `to: None` means the spell ran to the final whistle, i.e. `match_end_minute`
    (which the caller has already corrected for SPADL's per-period time_seconds
    reset -- see `match_end_minutes`). `from`/`to` are continuous match-elapsed
    time (module docstring point 1), so no period offset is needed here.
    """
    start = _parse_mmss_to_seconds(span["from"])
    end = match_end_minute * 60.0 if span["to"] is None else _parse_mmss_to_seconds(span["to"])
    return end - start


def _merged_span_seconds(spans: list[dict], match_end_minute: float) -> float:
    """Total seconds covered by the UNION of a player's spells.

    Minutes played is the measure of the time a player was on the pitch, which
    is the union of their intervals, not the sum of their durations. The two
    agree whenever spells are sequential -- which is every Big-5 league game, so
    this changes nothing there.

    They stop agreeing when StatsBomb emits CONCURRENT spells for one player.
    Confirmed in AFCON 2023 game 3922837, where Bright Osayi-Samuel carries both
    `00:00 -> 121:49` and `31:10 -> None` in the same position, and Victor
    Osimhen both `00:00 -> 109:14` and `31:10 -> None`. Summed, Osayi-Samuel
    plays 223 minutes of a 131-minute match and the team totals 1,778 minutes
    against the ~1,437 that eleven players can produce.

    Spans whose end precedes their start (also present in that game:
    `101:30 -> 62:01`) contribute nothing rather than a negative duration.
    """
    intervals = []
    for span in spans:
        start = _parse_mmss_to_seconds(span["from"])
        open_ended = span.get("to") is None
        end = match_end_minute * 60.0 if open_ended else _parse_mmss_to_seconds(span["to"])
        if end < start:
            # Two different failures wear the same shape, and only one is ours.
            #
            # An OPEN-ENDED span ending before it starts means match_end_minute
            # understates the true final whistle -- a substitute came on after
            # our derived end (Thomas Touré, game 3900632, on at 96:08 with a
            # derived end of 93.4). That is a bug in our own derivation and must
            # stay loud, which is what Important 4 / task-7-report.md is about.
            if open_ended:
                raise ValueError(
                    f"span {span!r} ends before it starts against "
                    f"match_end_minute={match_end_minute!r} -- match_end_minute "
                    "understates the true final whistle (Important 4; see "
                    "match_end_minutes_from_half_end). Failing loudly rather "
                    "than silently clamping to 0."
                )
            # A CLOSED span with `to` before `from` is upstream data, not our
            # arithmetic: StatsBomb emits e.g. `101:30 -> 62:01` in AFCON 2023
            # game 3922659. It contributes no time. It must not contribute
            # NEGATIVE time either, which is what summing durations used to do.
            continue
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:  # overlapping or touching -> extend
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + (current_end - current_start)


def minutes_from_spans(spans: list[dict], match_end_minute: float) -> int:
    """Minutes a player was on the pitch, from their positions list.

    Rounds once at the very end (not per-spell), so rounding error cannot
    compound across a player with several tactical repositionings.
    """
    total_seconds = _merged_span_seconds(spans, match_end_minute)
    minutes = round(total_seconds / 60.0)
    if minutes < 0:
        raise ValueError(
            f"minutes_from_spans computed a negative duration ({minutes} min) "
            f"from spans={spans!r}, match_end_minute={match_end_minute!r} -- a "
            "player cannot play negative minutes. This happens when "
            "match_end_minute understates the true final whistle (Important "
            "4 / task-7-report.md -- see match_end_minutes_from_half_end); "
            "failing loudly rather than silently clamping to 0."
        )
    return minutes


# --- dismissal (red card / second yellow) truncation ------------------------
# See module docstring point 3 (Fix round 1) for the full empirical
# background. Summary: StatsBomb's `positions[]` does not reliably end a
# sent-off player's spell at the card, so minutes/primary_position must be
# computed from spans truncated at the dismissal instant, not the raw spans.
DISMISSAL_CARD_TYPES = frozenset({"Red Card", "Second Yellow"})


def dismissal_seconds_from_events(game_id: int) -> dict[int, float]:
    """Per-player dismissal instant for one game, read from the EVENTS.

    The lineup's own ``cards[].time`` is not usable past the 99th minute. It is
    rendered at a fixed two-character minute width, so a dismissal at minute 111
    is written ``"11:21"`` and one at 124 is written ``"12:55"`` -- verified
    against the card events, which carry ``minute`` 111 and 124 respectively.
    Nothing in the string marks it as truncated, so it silently reads as an
    early-match send-off and drags the player's spans back by ~100 minutes.

    League football never exposed this: the highest dismissal minute across the
    Big-5 pool is 98. It only appears once extra time is in the corpus, where 4
    of the 6 period-4 dismissals are affected.

    This mirrors the rule Wyscout already needs, where dismissal minutes come
    from the tagged events rather than the lineup-level field for the same
    reason: the summary field is a convenience, the event stream is the record.

    Returns {player_id: seconds}, on the same nominal minute:second clock
    ``cards[].time`` was expressing, so downstream truncation is unchanged for
    every dismissal the old path already handled correctly.
    """
    path = config.STATSBOMB_RAW / "events" / f"{game_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- cannot resolve dismissal times")
    out: dict[int, float] = {}
    for event in json.loads(path.read_text()):
        card = (event.get("foul_committed") or {}).get("card", {}).get("name") or (
            event.get("bad_behaviour") or {}
        ).get("card", {}).get("name")
        if card not in DISMISSAL_CARD_TYPES:
            continue
        player = event.get("player") or {}
        player_id = player.get("id")
        if player_id is None:
            continue
        seconds = float(event["minute"]) * 60.0 + float(event["second"])
        # Defensive: first dismissal wins, matching _dismissal_seconds' min().
        if player_id not in out or seconds < out[player_id]:
            out[int(player_id)] = seconds
    return out


def _dismissal_seconds(cards: list[dict]) -> float | None:
    """Earliest Red Card / Second Yellow moment for a player, in match-elapsed
    seconds (same clock as positions[].from/.to -- see module docstring point
    3) -- or None if the player was never sent off.

    Takes the min() defensively in case a data glitch ever logs more than one
    dismissal-type card for the same player; the real send-off is whichever
    happened first. An ordinary Yellow Card is deliberately excluded by
    DISMISSAL_CARD_TYPES -- confirmed against real data (Danny Simpson, game
    3754261) that a second-yellow dismissal's own `cards` list carries both
    an earlier "Yellow Card" entry and a separate "Second Yellow" entry, and
    only the latter's time is the actual dismissal moment.
    """
    times = [
        _parse_mmss_to_seconds(card["time"])
        for card in cards
        if card["card_type"] in DISMISSAL_CARD_TYPES
    ]
    return min(times) if times else None


def _seconds_to_mmss(seconds: float) -> str:
    """Inverse of _parse_mmss_to_seconds -- re-injects a truncated dismissal
    time as a span's `to` value, so truncation is a pre-processing step over
    plain 'MM:SS'-shaped span dicts rather than a fork of the span-duration
    logic (_span_seconds/minutes_from_spans/_primary_position all stay
    untouched and keep working on ordinary span dicts)."""
    whole_minutes, secs = divmod(round(seconds, 2), 60)
    return f"{int(whole_minutes)}:{secs:05.2f}"


def _truncate_spans_at_dismissal(spans: list[dict], dismissal_seconds: float) -> list[dict]:
    """Drop/clip a sent-off player's position spans at the moment of dismissal.

    Any spell starting at or after the dismissal is entirely phantom
    (StatsBomb's fictitious post-send-off repositioning, see module docstring
    point 3) and is dropped outright. The spell actually in progress at the
    dismissal is clipped so it ends there instead of running to its recorded
    `to` (or the final whistle) -- this covers both observed shapes: a
    current spell whose own `to` already happens to equal the card time
    (Danny Simpson, game 3754261 -- the phantom content is a wholly separate
    subsequent spell) and one whose `to` runs well past it (Gorka Iraizoz
    Moreno, game 266149 -- the SAME spell's own `to` is the phantom value).

    Raises ValueError if this ever empties the list -- every dismissed player
    was necessarily on the pitch at the moment of their own card, so a spell
    covering that instant must exist; an empty result means the data violates
    that invariant and must be investigated, not silently swallowed.
    """
    truncated = []
    for span in spans:
        start = _parse_mmss_to_seconds(span["from"])
        if start >= dismissal_seconds:
            continue
        end = None if span["to"] is None else _parse_mmss_to_seconds(span["to"])
        if end is None or end > dismissal_seconds:
            span = {**span, "to": _seconds_to_mmss(dismissal_seconds)}
        truncated.append(span)
    if not truncated:
        raise ValueError(
            "_truncate_spans_at_dismissal emptied a dismissed player's spans "
            f"(dismissal_seconds={dismissal_seconds!r}, spans={spans!r}) -- "
            "every sent-off player must have a spell covering their own "
            "dismissal instant"
        )
    return truncated


def position_group(position: str) -> str:
    """Map a detailed StatsBomb position to one of six coarse role groups
    (GK, CB, FB, CM, W, CF).

    Deliberately a bare dict lookup, not `.get(position, "other")`: an
    unmapped position must raise KeyError immediately rather than silently
    landing in a fake catch-all group. Role conditioning is the core of this
    project's contribution, so a silently corrupted position_group would
    poison every later phase invisibly.
    """
    return POSITION_GROUPS[position]


def _primary_position(spans: list[dict], match_end_minute: float) -> str:
    """The position name the player spent the most (raw, unrounded-per-spell)
    minutes in.

    Ties resolve to whichever position appears first in `spans` -- Python's
    `max` keeps the first-seen maximal element on a tie -- i.e. the player's
    earliest spell at that duration, a deterministic and reasonable
    tie-break for an exact-duration repositioning.
    """
    totals: dict[str, float] = {}
    for span in spans:
        totals[span["position"]] = totals.get(span["position"], 0.0) + _span_seconds(
            span, match_end_minute
        )
    return max(totals.items(), key=lambda kv: kv[1])[0]


def parse_lineup(
    team: dict,
    game_id: int,
    match_end_minute: float,
    dismissals_from_events: dict[int, float] | None = None,
) -> list[dict]:
    """One team's lineup JSON (team_id/team_name/lineup) -> one row dict per
    player who actually featured.

    Players with an empty `positions` list are unused substitutes: listed in
    the squad but never on the pitch (confirmed against the full corpus: 15,839
    of 58,883 lineup entries, ~27%). They have zero minutes and no position to
    report, so they are excluded here rather than emitted as a zero-minute,
    position-less row -- which would break the "every row has a valid
    position_group" invariant every downstream consumer relies on.

    competition_name/season_name are NOT attached here -- the raw lineup JSON
    has no such fields. `main()` merges those in afterwards from games.parquet.
    """
    if dismissals_from_events is None:
        dismissals_from_events = {}
    rows = []
    team_id = int(team["team_id"])
    team_name = team["team_name"]
    for player in team["lineup"]:
        spans = player.get("positions") or []
        if not spans:
            continue
        # Computed from the ORIGINAL spans, before any dismissal truncation
        # below -- whether a player started the match is independent of how
        # quickly they were sent off.
        is_starter = any(s["from"] == "00:00" for s in spans)
        # The events are authoritative; the lineup's own cards[].time is a
        # fallback for the case where no card event carries a player id. See
        # dismissal_seconds_from_events for why the summary field cannot be
        # trusted on its own past minute 99.
        dismissal = dismissals_from_events.get(int(player["player_id"]))
        if dismissal is None:
            dismissal = _dismissal_seconds(player.get("cards") or [])
        if dismissal is not None:
            # Red card / second yellow: truncate at the card, discarding any
            # phantom post-dismissal span content -- applied to BOTH minutes
            # and primary_position (Critical 1 & 2 fix, module docstring
            # point 3), since a sent-off player's fictitious post-dismissal
            # spell can otherwise win primary_position too (e.g. a
            # goalkeeper misclassified as CM).
            spans = _truncate_spans_at_dismissal(spans, dismissal)
        primary = _primary_position(spans, match_end_minute)
        rows.append(
            {
                "game_id": game_id,
                "player_id": int(player["player_id"]),
                "player_name": player["player_name"],
                "team_id": team_id,
                "team_name": team_name,
                "minutes": minutes_from_spans(spans, match_end_minute),
                "primary_position": primary,
                "position_group": position_group(primary),
                "is_starter": is_starter,
            }
        )
    return rows


# --- match_end_minute: the period-offset-corrected final whistle time -------
# Public (not `_`-prefixed) because tests/test_player_base.py's build-dependent
# reconciliation test needs the exact same derivation main() uses, rather than
# duplicating the period-offset logic -- one source of truth for match length.

def match_end_minutes(game_ids: set[int]) -> pd.Series:
    """Per-game final-whistle minute, indexed by game_id.

    time_seconds resets to 0 at the start of every period (see module
    docstring point 2), so the whole match's length is NOT max(time_seconds)
    over all rows -- that would report only the final period's own length.
    Instead: take each period's own max time_seconds (that period's real
    duration including its own stoppage time) and sum across periods. Reads
    only the 3 columns needed from the 209MB/5.57M-row spadl_actions.parquet,
    not all 20.
    """
    actions = pd.read_parquet(
        config.SPADL_PARQUET, columns=["game_id", "period_id", "time_seconds"]
    )
    actions = actions[actions["game_id"].isin(game_ids)]
    per_period_end = actions.groupby(["game_id", "period_id"])["time_seconds"].max()
    match_end_seconds = per_period_end.groupby("game_id").sum()
    return match_end_seconds / 60.0


def match_end_minutes_from_half_end(game_ids: set[int]) -> pd.Series:
    """Per-game final-whistle minute, indexed by game_id, derived DIRECTLY
    from raw StatsBomb "Half End" events (data/raw/statsbomb/events/
    {game_id}.json) -- independent of spadl_actions.parquet and of
    match_end_minutes() above (see module docstring point 4 / task-7-report.md
    Fix round 1, Critical 3).

    Each period end fires a "Half End" event -- duplicated once per team,
    confirmed to carry identical timestamps -- whose `timestamp` field is the
    real elapsed clock WITHIN that period ("HH:MM:SS.ffffff", resets to 0 at
    the start of each period). Summing each period's own max `timestamp`
    across periods gives the true final whistle in the same real-elapsed,
    continuous convention positions[].to/match_end_minutes() already use --
    confirmed empirically against the built 11-a-side ratio (team_minutes /
    (11 x match_end)): this real-per-period-timestamp convention tracks
    match_end_minutes() to a std of 0.0059 (mean ratio 0.9968), while the
    event's OTHER cumulative-time fields (`minute`/`second`) use a different,
    nominal 45-minutes-per-half offset convention that is NOT the same clock
    -- substituting those drifts as far as +9 minutes off SPADL on individual
    games and gives a 2.6x noisier ratio (std 0.0135, mean 1.0109). Do not use
    event["minute"]/event["second"] here for that reason.

    Unlike match_end_minutes() (SPADL's last recorded on-ball action, which is
    always at or fractionally before the actual whistle -- confirmed: the gap
    is negative for all 1,551 games, mean -0.31 min, max -3.17 min), this is
    the referee's own final-whistle signal directly, so it never understates
    -- main() takes the max of the two per game so a late substitute brought
    on inside that gap (e.g. Thomas Touré, game 3900632, on at continuous
    minute 96:08 with SPADL's derived match end at only 93.4 min) no longer
    gets a negative duration (Important 4).
    """
    per_game: dict[int, float] = {}
    for game_id in game_ids:
        events_path = config.STATSBOMB_RAW / "events" / f"{game_id}.json"
        if not events_path.exists():
            raise FileNotFoundError(
                f"{events_path} not found -- cannot derive an independent "
                "match_end_minute from raw Half End events"
            )
        events = json.loads(events_path.read_text())
        per_period: dict[int, float] = {}
        for event in events:
            if event.get("type", {}).get("name") != "Half End":
                continue
            period = event["period"]
            # Skip the penalty shootout, which StatsBomb also closes with a
            # "Half End". This is what keeps this oracle INDEPENDENT rather than
            # merely agreeing: build_spadl drops period 5 entirely, so counting
            # it here would make both derivations wrong by the same ~7 minutes
            # on the 25 shootout matches and the cross-check would still pass.
            if period == SHOOTOUT_PERIOD_ID:
                continue
            hours, mins, secs = event["timestamp"].split(":")
            elapsed = int(hours) * 3600 + int(mins) * 60 + float(secs)
            per_period[period] = max(per_period.get(period, 0.0), elapsed)
        if not per_period:
            raise ValueError(
                f"game {game_id}: no 'Half End' events found in {events_path.name}"
            )
        per_game[game_id] = sum(per_period.values()) / 60.0
    return pd.Series(per_game, name="match_end_minute")


def _log(msg: str) -> None:
    """Print immediately -- this script may run detached with stdout
    redirected to a log, where a buffered stream would show no progress."""
    print(msg, flush=True)


def _summarise(df: pd.DataFrame) -> None:
    _log("\n" + "=" * 72)
    _log("PLAYER-MATCH BASE TABLE")
    _log("=" * 72)
    _log(f"  rows: {len(df):,}  games: {df['game_id'].nunique():,}  "
         f"players: {df['player_id'].nunique():,}")
    _log("  position_group distribution:")
    for grp, n in df["position_group"].value_counts().items():
        _log(f"    {grp:<4} {n:>7,}  ({n / len(df):.1%})")
    coverage = 1 - df["primary_position"].isna().mean()
    _log(f"  position coverage: {coverage:.4f}")
    per_team = df.groupby(["game_id", "team_id"])["minutes"].sum()
    _log("  team-minutes per game -- describe:")
    for line in per_team.describe().to_string().splitlines():
        _log(f"    {line}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the per-player-match base table (minutes + position groups) "
            "from raw StatsBomb lineup files and data/processed/{games,"
            "spadl_actions}.parquet, writing data/processed/player_match_base.parquet "
            "-- one row per (game_id, player_id) for every player who appeared."
        )
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N StatsBomb games -- a fast smoke run over every code path.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    started = time.time()

    if not config.GAMES_PARQUET.exists():
        raise SystemExit(f"{config.GAMES_PARQUET} not found -- run models/build_spadl.py first")
    if not config.SPADL_PARQUET.exists():
        raise SystemExit(f"{config.SPADL_PARQUET} not found -- run models/build_spadl.py first")

    all_games = pd.read_parquet(config.GAMES_PARQUET)
    # StatsBomb-only, explicitly: Wyscout ships no lineup files at all (Task 5's
    # data-hazards note), so this filter is the task's scope boundary, not an
    # incidental side effect of missing-file skipping below.
    games = all_games[all_games["provider"] == "statsbomb"].reset_index(drop=True)
    _log(f"games.parquet: {len(all_games):,} total, {len(games):,} provider=='statsbomb'")

    if args.limit is not None:
        games = games.head(args.limit)
        _log(f"--limit {args.limit}: restricted to {len(games)} games")

    game_ids = set(games["game_id"].astype(int))
    _log(f"deriving match_end_minute for {len(game_ids):,} games from "
         f"{config.SPADL_PARQUET.name} (period-offset corrected)...")
    spadl_match_end = match_end_minutes(game_ids)
    missing_spadl = game_ids - set(spadl_match_end.index)
    if missing_spadl:
        raise ValueError(
            f"{len(missing_spadl)} game(s) have no SPADL actions in "
            f"{config.SPADL_PARQUET.name} to derive match_end_minute from: "
            f"{sorted(missing_spadl)[:10]}"
        )

    started_half_end = time.time()
    _log("cross-checking against raw 'Half End' events (independent oracle, "
         "Important 4 fix -- SPADL's last recorded action can fall before "
         "the true final whistle)...")
    half_end_match_end = match_end_minutes_from_half_end(game_ids)
    _log(f"  derived in {time.time() - started_half_end:.0f}s")
    # SPADL's last recorded action is always at or fractionally before the
    # true final whistle (match_end_minutes_from_half_end docstring), so
    # take the max of the two -- fixes the negative-minutes bug for a late
    # substitute brought on inside that gap (Important 4).
    match_end = pd.concat([spadl_match_end, half_end_match_end], axis=1).max(axis=1)

    rows: list[dict] = []
    missing_lineups: list[int] = []
    n = 0
    started_parse = time.time()
    for game in games.itertuples(index=False):
        game_id = int(game.game_id)
        lineup_path = config.STATSBOMB_RAW / "lineups" / f"{game_id}.json"
        if not lineup_path.exists():
            missing_lineups.append(game_id)
            continue
        if game_id not in match_end.index:
            raise ValueError(
                f"game {game_id}: no SPADL actions in {config.SPADL_PARQUET.name} to "
                "derive match_end_minute from"
            )
        end_minute = float(match_end.loc[game_id])
        teams = json.loads(lineup_path.read_text())
        dismissals = dismissal_seconds_from_events(game_id)
        for team in teams:
            rows.extend(parse_lineup(team, game_id, end_minute, dismissals))

        n += 1
        if n % PROGRESS_EVERY == 0:
            _log(f"  {n:,}/{len(games):,} games ({time.time() - started_parse:.0f}s elapsed)")

    if missing_lineups:
        _log(f"WARNING: {len(missing_lineups)} game(s) had no lineup file on disk, "
             f"skipped: {missing_lineups[:10]}{' ...' if len(missing_lineups) > 10 else ''}")

    if not rows:
        raise ValueError("no player rows parsed -- refusing to write an empty table")

    df = pd.DataFrame(rows)
    df = df.merge(
        games[["game_id", "competition_name", "season_name"]], on="game_id", how="left"
    )
    if df["competition_name"].isna().any():
        raise ValueError("some rows failed to match a competition_name/season_name")

    df = df[[
        "game_id", "player_id", "player_name", "team_id", "team_name",
        "competition_name", "season_name", "minutes", "primary_position",
        "position_group", "is_starter",
    ]]
    for col in ("game_id", "player_id", "team_id", "minutes"):
        df[col] = df[col].astype("int64")
    df["is_starter"] = df["is_starter"].astype(bool)

    if df.duplicated(subset=["game_id", "player_id"]).any():
        raise ValueError("duplicate (game_id, player_id) rows in player_match_base output")

    _summarise(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PLAYER_BASE_PARQUET, engine="pyarrow", index=False)
    _log(f"\nwrote {config.PLAYER_BASE_PARQUET} "
         f"({config.PLAYER_BASE_PARQUET.stat().st_size / 1e6:.2f} MB)")
    _log(f"total wall clock: {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
