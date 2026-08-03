"""Schema and invariant tests for the unified SPADL action store.

These run against the built parquet and are skipped if it is absent, so the
suite stays green on a fresh clone before `make data` has run. They are pure
parquet reads -- no network, no raw-data parsing.
"""
import pandas as pd
import pytest

from data import config

pytestmark = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="SPADL parquet not built yet (run: make data)",
)

REQUIRED_COLUMNS = {
    "game_id", "period_id", "time_seconds", "team_id", "player_id",
    "start_x", "start_y", "end_x", "end_y", "type_id", "type_name",
    "result_id", "result_name", "bodypart_id", "bodypart_name",
    "action_id", "provider", "competition_name", "season_name",
}

GAMES_REQUIRED_COLUMNS = {
    "game_id", "home_team_id", "away_team_id", "competition_name",
    "season_name", "game_date", "provider",
}


@pytest.fixture(scope="module")
def actions():
    return pd.read_parquet(config.SPADL_PARQUET)


@pytest.fixture(scope="module")
def games():
    return pd.read_parquet(config.GAMES_PARQUET)


def test_schema_has_required_columns(actions):
    assert REQUIRED_COLUMNS.issubset(set(actions.columns))


def test_coordinates_are_within_spadl_pitch(actions):
    assert actions["start_x"].between(0, 105).all()
    assert actions["start_y"].between(0, 68).all()
    finite_end = actions.dropna(subset=["end_x", "end_y"])
    assert finite_end["end_x"].between(0, 105).all()
    assert finite_end["end_y"].between(0, 68).all()


# Action density is a property of the provider's event feed, not of football, so
# one global band cannot fit both. Measured over the full build (3,492 games):
#   statsbomb: mean 2002.93, std 197.27, observed 1401-2643 (n=1551). socceraction
#              inserts a synthetic dribble between most consecutive same-team
#              actions; those are 42-44% of all rows, hence the high density.
#   wyscout:   mean 1269.50, std 111.35, observed  899-1813 (n=1941)
#
# Each bound is set ~10-15% outside that provider's OWN observed extreme. Sigma is
# reported, not targeted -- the two feeds have different tail shapes, so equal
# relative headroom lands on different sigma:
#   statsbomb 1200 = -4.07 sigma (14.3% below observed min 1401)
#   statsbomb 3000 = +5.05 sigma (13.5% above observed max 2643)
#   wyscout    800 = -4.22 sigma (11.0% below observed min  899)
#   wyscout   2000 = +6.56 sigma (10.3% above observed max 1813)
# Wide enough that real lopsided-possession games pass, tight enough to still
# catch what this test exists to catch: a one-period-only StatsBomb game (~1000)
# fails the 1200 floor, and any game inflated past its provider's densest real
# match by more than ~10% fails the ceiling.
#
# DEVIATION from the task brief, which specified a single 800-2400 band for both.
# Only the StatsBomb ceiling actually needed changing: 2400 sits at just +2.0 sigma
# of the StatsBomb distribution and rejected 47 games (3.0% of StatsBomb) that were
# verified correct -- smooth tail with no detached cluster, zero duplicate rows,
# normal period count and match length, and raw-event counts on disk that match
# (e.g. game 3900490 -> 4511 raw StatsBomb events -> 2643 actions). The band was
# wrong, not the data. Wyscout's floor stays at the brief's original 800: its
# observed range already fit the brief's band, so there was no evidence to justify
# moving it. Its ceiling is tightened to 2000 on Wyscout's own numbers -- the
# brief's 2400 would sit +32.4% above Wyscout's densest real game (+10.15 sigma),
# loose enough to wave through a 30%-inflated game.
PLAUSIBLE_ACTIONS_PER_GAME = {
    "statsbomb": (1200, 3000),
    "wyscout": (800, 2000),
}

# The bands above describe a 90-minute match. The men's pool added knockout
# football, and a game that goes to extra time plays 120 minutes plus stoppage
# -- about a third more football, and about a third more actions (observed max
# rose to 3,174 in a Euro tie and 3,086 at a World Cup). Scaling the ceiling by
# the extra time actually played is the honest correction; simply widening the
# band to 3,200 for everything would wave through a 60%-inflated 90-minute game.
EXTRA_TIME_ACTION_MULTIPLIER = 120 / 90


def test_actions_per_game_in_plausible_range(actions):
    per_game = (
        actions.groupby(["provider", "game_id"])
        .agg(n=("period_id", "size"), max_period=("period_id", "max"))
        .reset_index()
    )
    for provider, (low, high) in PLAUSIBLE_ACTIONS_PER_GAME.items():
        block = per_game[per_game["provider"] == provider]
        assert len(block) > 0, f"no games for provider {provider}"
        for went_to_extra_time in (False, True):
            group = block[(block["max_period"] >= 3) == went_to_extra_time]
            if group.empty:
                continue
            ceiling = high * EXTRA_TIME_ACTION_MULTIPLIER if went_to_extra_time else high
            label = "extra-time" if went_to_extra_time else "regulation"
            assert group["n"].between(low, ceiling).all(), (
                f"implausible {provider} {label} action counts: "
                f"min={group['n'].min()}, max={group['n'].max()}, "
                f"expected within [{low}, {ceiling:.0f}]"
            )


def test_action_types_include_core_progression_and_defensive_types(actions):
    types = set(actions["type_name"].unique())
    assert {"pass", "dribble", "shot", "tackle", "interception", "clearance"} <= types


def test_no_duplicate_actions_within_game(actions):
    assert not actions.duplicated(subset=["game_id", "action_id"]).any()


def test_both_providers_present_when_both_fetched(actions):
    """Both providers must contribute rows. A weak `"statsbomb" in providers`
    assertion would let a silently-zeroed Wyscout pass forever -- Wyscout raw data
    IS present on disk (922 MB, 1,941 matches), so its absence here is a real bug."""
    providers = set(actions["provider"].unique())
    assert providers == {"statsbomb", "wyscout"}, (
        f"expected both providers, got {providers}"
    )


def test_wyscout_contributes_the_expected_match_count(actions):
    wy = actions[actions["provider"] == "wyscout"]
    # Wyscout public dataset: 1,941 matches across Big-5 2017/18 + WC2018 + Euro2016
    assert wy["game_id"].nunique() >= 1900, (
        f"Wyscout contributed only {wy['game_id'].nunique()} games"
    )


def test_statsbomb_game_count_matches_audit(actions):
    """Both ranking leagues must be present AND have their audited game count.

    Asserted unconditionally on purpose. Guarding this with `if pl is not None`
    would make the test pass having asserted nothing in exactly the case worth
    catching: a competition-name mislabeling that makes the key disappear.
    """
    sb = actions[actions["provider"] == "statsbomb"]
    counts = sb.groupby(["competition_name", "season_name"])["game_id"].nunique()
    # Phase 0 audit: both ranking leagues are full 380-game seasons.
    for competition in ("Premier League", "La Liga"):
        key = (competition, "2015/2016")
        assert key in counts.index, (
            f"{key} missing from the action store; present keys: "
            f"{sorted(counts.index.tolist())}"
        )
        assert counts[key] == 380, f"{key} has {counts[key]} games, expected 380"


def test_acting_team_attacks_positive_x(actions):
    """play_left_to_right invariant: after orientation every team's shots point at
    the same goal, so mean shot start_x must sit in the attacking half for BOTH
    the home and the away side of a game. Without the orientation call the away
    side's shots mirror to low x and this fails."""
    shots = actions[actions["type_name"] == "shot"]
    assert len(shots) > 0
    per_team = shots.groupby(["game_id", "team_id"])["start_x"].mean()
    # Shots are taken close to the attacked goal at x=105; a mirrored team would
    # average well below the halfway line.
    assert per_team.mean() > 80, f"mean shot start_x per team only {per_team.mean():.1f}"
    assert (per_team > 52.5).mean() > 0.99, (
        f"only {(per_team > 52.5).mean():.3%} of team-games shoot toward +x"
    )


# --- games.parquet: the second artifact Tasks 6-7 consume -------------------

def test_games_has_required_columns(games):
    assert GAMES_REQUIRED_COLUMNS.issubset(set(games.columns))


def test_games_have_unique_ids_across_providers(games):
    assert not games["game_id"].duplicated().any()


def test_every_game_with_actions_has_metadata(actions, games):
    missing = set(actions["game_id"].unique()) - set(games["game_id"])
    assert not missing, f"{len(missing)} games have actions but no metadata row"


def test_games_home_and_away_teams_differ(games):
    assert (games["home_team_id"] != games["away_team_id"]).all()


# --- orientation quarantine ---------------------------------------------------

def test_no_team_period_shoots_from_its_own_half(actions):
    """Every surviving team-period is in the acting-team frame.

    Teams change ends at half time and socceraction's Wyscout converter gets
    that wrong for a few matches, leaving one team's whole period mirrored.
    Three or more shots averaging below the halfway line is not a style of
    play, it is an unflipped coordinate frame -- build_spadl quarantines those
    games, and this asserts none survived.
    """
    from models.build_spadl import MISORIENT_MAX_MEAN_X, MISORIENT_MIN_SHOTS

    shots = actions[actions["type_name"].str.startswith("shot")]
    by_team_period = shots.groupby(["game_id", "team_id", "period_id"])["start_x"].agg(
        ["size", "mean"]
    )
    offending = by_team_period[
        (by_team_period["size"] >= MISORIENT_MIN_SHOTS)
        & (by_team_period["mean"] < MISORIENT_MAX_MEAN_X)
    ]
    assert offending.empty, (
        f"{len(offending)} team-period(s) shoot from their own half:\n{offending}"
    )


def test_shots_cluster_near_the_attacking_goal(actions):
    """Power check for the test above.

    That test asserts an absence, so it would pass on an empty or shot-less
    frame. This one fails in that case, and also catches a whole-corpus frame
    inversion that a per-team-period threshold might not.
    """
    shots = actions[actions["type_name"].str.startswith("shot")]
    n_games = actions["game_id"].nunique()
    # A RATE, not an absolute count. The first version of this asserted
    # >100,000 shots, which was a guess -- the corpus has 94,387 (24.3 per game
    # over 3,884 games) and the check failed on correct data. A per-game rate
    # stays meaningful whatever the corpus size; both providers sit near 24.
    per_game = len(shots) / n_games
    assert 15 < per_game < 40, (
        f"{per_game:.1f} shots per game over {n_games:,} games is implausible; "
        "the frame assertions below would be testing very little"
    )
    assert shots["start_x"].mean() > 80, (
        f"mean shot start_x is {shots['start_x'].mean():.1f}; in the acting-team "
        "frame shots must cluster near the attacking goal"
    )
