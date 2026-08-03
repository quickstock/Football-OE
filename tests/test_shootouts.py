"""Penalty shootouts must never reach the action store.

The men's pool added six international tournaments, so the corpus now contains
knockout football: extra time (periods 3-4) and penalty shootouts (period 5).
Extra time is real football and is kept. A shootout is a tiebreak procedure with
no possession, no game state and no next action, and it corrupts three things at
once -- match length, the xT surface, and the VAEP labels. See
``models/build_spadl._drop_shootouts`` for the full argument.

These tests read raw StatsBomb JSON as well as the built parquet, deliberately:
the whole point is to check the built artifact against the source it came from.
"""
import json
import re

import pandas as pd
import pytest

from data import config
from models.build_spadl import SHOOTOUT_PERIOD_ID

pytestmark = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="SPADL parquet not built yet (run: make data)",
)


@pytest.fixture(scope="module")
def actions() -> pd.DataFrame:
    return pd.read_parquet(
        config.SPADL_PARQUET, columns=["game_id", "period_id", "provider", "type_name"]
    )


@pytest.fixture(scope="module")
def statsbomb_game_ids(actions) -> set[int]:
    sb = actions[actions["provider"] == "statsbomb"]
    return set(sb["game_id"].astype(int).unique())


@pytest.fixture(scope="module")
def raw_shootout_game_ids(statsbomb_game_ids) -> set[int]:
    """Games whose RAW events contain a period-5 event.

    Byte scan rather than json.loads: this touches every event file in the
    corpus and parsing ~5.6GB of JSON would make the suite unusable.

    The pattern tolerates whitespace around the colon because StatsBomb's open
    data is pretty-printed as `"period" : 5`. A literal `'"period":5'` matches
    nothing at all -- which is precisely what
    test_corpus_actually_contains_shootouts caught when this fixture was first
    written, and why that power check is here.
    """
    pattern = re.compile(rb'"period"\s*:\s*%d' % SHOOTOUT_PERIOD_ID)
    found = set()
    for game_id in statsbomb_game_ids:
        path = config.STATSBOMB_RAW / "events" / f"{game_id}.json"
        if not path.exists():
            continue
        if pattern.search(path.read_bytes()):
            found.add(game_id)
    return found


def test_corpus_actually_contains_shootouts(raw_shootout_game_ids):
    """Power check for everything below.

    Every other test here asserts an ABSENCE, so all of them pass trivially on a
    corpus with no knockout football. This one fails loudly in that case, which
    is the only thing that makes the rest meaningful.
    """
    assert len(raw_shootout_game_ids) >= 20, (
        f"only {len(raw_shootout_game_ids)} raw shootout games found -- the "
        "shootout-exclusion tests below are vacuous. Either the tournament "
        "competitions dropped out of config.STATSBOMB_TARGETS, or the raw data "
        "is missing."
    )


def test_no_shootout_actions_in_the_store(actions):
    offending = actions[actions["period_id"] == SHOOTOUT_PERIOD_ID]
    assert offending.empty, (
        f"{len(offending)} penalty-shootout actions reached spadl_actions.parquet "
        f"across {offending['game_id'].nunique()} games"
    )


def test_extra_time_is_kept(actions, raw_shootout_game_ids):
    """Dropping the shootout must not drop the extra time that preceded it.

    A shootout only happens after 120 minutes, so every one of these games must
    still carry periods 3 and 4.
    """
    shootout_rows = actions[actions["game_id"].isin(raw_shootout_game_ids)]
    periods = set(shootout_rows["period_id"].unique())
    assert {3, 4} <= periods, (
        f"extra-time periods missing from shootout games: found {sorted(periods)}"
    )


def test_the_dropped_actions_were_all_shootout_penalties(raw_shootout_game_ids):
    """What we removed is exactly the shootout, not collateral.

    Reads the raw events for the affected games and confirms every period-5
    shot is a penalty -- if a period 5 ever carried open play, the blanket
    exclusion in build_spadl would be throwing away real football.
    """
    non_penalty = []
    for game_id in sorted(raw_shootout_game_ids):
        events = json.loads(
            (config.STATSBOMB_RAW / "events" / f"{game_id}.json").read_text()
        )
        for event in events:
            if event.get("period") != SHOOTOUT_PERIOD_ID:
                continue
            if event.get("type", {}).get("name") != "Shot":
                continue
            kind = event.get("shot", {}).get("type", {}).get("name")
            if kind != "Penalty":
                non_penalty.append((game_id, kind))
    assert not non_penalty, f"period-5 shots that are not penalties: {non_penalty[:5]}"


def test_half_end_oracle_excludes_the_shootout(raw_shootout_game_ids):
    """The independent match-length oracle must skip period 5 too.

    StatsBomb fires a "Half End" for the shootout as well, so an oracle that
    summed every period would be wrong by the shootout's own duration -- and
    would AGREE with an equally wrong SPADL-derived length, leaving the
    cross-check green. This asserts the oracle is strictly shorter than the
    naive all-periods sum on the same games, which is only true if it skips.
    """
    from models.build_player_base import match_end_minutes_from_half_end

    sample = sorted(raw_shootout_game_ids)[:5]
    oracle = match_end_minutes_from_half_end(set(sample))

    for game_id in sample:
        events = json.loads(
            (config.STATSBOMB_RAW / "events" / f"{game_id}.json").read_text()
        )
        per_period: dict[int, float] = {}
        for event in events:
            if event.get("type", {}).get("name") != "Half End":
                continue
            hours, mins, secs = event["timestamp"].split(":")
            elapsed = int(hours) * 3600 + int(mins) * 60 + float(secs)
            period = event["period"]
            per_period[period] = max(per_period.get(period, 0.0), elapsed)

        naive_all_periods = sum(per_period.values()) / 60.0
        shootout_minutes = per_period.get(SHOOTOUT_PERIOD_ID, 0.0) / 60.0

        assert shootout_minutes > 0, f"game {game_id}: expected a period-5 Half End"
        assert oracle[game_id] == pytest.approx(
            naive_all_periods - shootout_minutes, abs=1e-6
        ), (
            f"game {game_id}: oracle {oracle[game_id]:.2f} min should be the "
            f"all-periods sum {naive_all_periods:.2f} minus the {shootout_minutes:.2f} "
            "minute shootout"
        )


def test_extra_time_games_are_longer_than_regulation(raw_shootout_game_ids):
    """Sanity on the kept periods: 120 minutes plus stoppage, not 90."""
    from models.build_player_base import match_end_minutes_from_half_end

    sample = sorted(raw_shootout_game_ids)[:5]
    lengths = match_end_minutes_from_half_end(set(sample))
    assert lengths.min() > 118.0, f"extra-time games too short: {lengths.to_dict()}"
    assert lengths.max() < 140.0, f"extra-time games too long: {lengths.to_dict()}"
