"""Per-team-match style features: possession share, field tilt, PPDA, block height.

These are pure descriptive statistics computed per (game_id, team_id) from the
unified SPADL action store (data/processed/spadl_actions.parquet). Later phases'
PAOE/DAOE expectation models condition on these columns as this-team's "playing
style" context -- a possession-heavy, high-block side is expected to generate and
concede value differently than a low-block counter-attacking one, independent of
the specific outcome being modeled.

Frame convention -- read this before touching the PPDA zone math
-----------------------------------------------------------------
Task 5's ``spadl.play_left_to_right`` leaves every action in the *acting* team's
own attacking frame: team A's rows -- passes AND defensive actions alike -- are
recorded as if A always attacks +x (A's attacked goal at x=105) and defends x=0.
So team A's tackle at start_x=30 sits 30 units from A's OWN goal, not the
opponent's. ``block_height`` therefore needs no reorientation: it is simply the
mean start_x of the team's own defensive-action rows, already in that team's
frame.

``ppda``'s zone crosses this boundary, which is the single easiest place to get
backwards:
- The opponent's build-up zone ("opponent's own 60% of the pitch") is measured
  in the OPPONENT's own frame, since the opponent's rows are oriented with the
  opponent attacking +x: opponent start_x < 63 (60% of the 105-unit pitch).
- The team's pressing actions in that SAME physical zone of the pitch are NOT
  also `start_x < 63` on the team's own rows -- that would be the team's own
  defensive third, the opposite end of the pitch. Physically, the opponent's
  build-up zone sits close to the goal the TEAM is attacking (high up the
  pitch in the team's own frame), i.e. `start_x > 105 - 63 = 42` on the team's
  rows.

Defensive action set
---------------------
``{"tackle", "interception", "clearance", "foul", "keeper_save"}`` plus
``pressure`` if present. StatsBomb SPADL does not emit a ``pressure`` action
type at all (it is not one of the 23 types in ``socceraction.spadl.config`` --
pressures live in raw events, out of scope until Phase 4), so in this dataset
the set is exactly those five. Confirmed empirically against the built parquet:
all five are present in volume (interception 218,871 ... keeper_save 21,446)
and ``pressure`` never appears. Two other keeper actions, ``keeper_claim`` and
``keeper_punch``, are defensive in spirit but are NOT part of the brief's set
and are deliberately excluded here -- see task-6-report.md for the full audit.

team_id is provider-scoped -- checked at build time
-----------------------------------------------------
Per Task 5's finding, ``team_id`` (like ``player_id``) is assigned independently
by each provider with no crosswalk: StatsBomb and Wyscout each hand out their
own small integers, and nothing upstream guarantees the two spaces don't
collide. Today they don't (98 StatsBomb team ids, 142 Wyscout team ids, zero
overlap -- verified empirically, not assumed), but that is an empirical fact
about the current data, not a structural guarantee the way ``game_id``
uniqueness is (``build_spadl.py``'s ``_check_integrity`` asserts that one
explicitly). A silent collision here would blend two unrelated real-world
teams together in any ``groupby("team_id")`` over ``team_style.parquet`` --
including the simplest possible aggregation, e.g. a per-team-season summary
with no provider filter. ``main()`` therefore calls
``_check_team_id_provider_collisions`` on the full ``games`` table before
building anything, and fails loudly (naming the offending ids) if that ever
stops holding.

Usage:
    .venv/bin/python models/build_team_style.py
        Full build from data/processed/{spadl_actions,games}.parquet, writing
        data/processed/team_style.parquet.
    .venv/bin/python models/build_team_style.py --limit 20
        Process at most 20 games -- a fast smoke run over every code path.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Allow `python models/build_team_style.py` (direct execution) to resolve
# `data.config`. Direct execution only puts this file's own directory on
# sys.path, not the repo root, so `from data import config` would otherwise
# raise ModuleNotFoundError. Harmless no-op when already importable (e.g.
# under pytest, where conftest.py has already inserted the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402

# --- constants shared by the pure functions and the build step --------------

POSSESSION_TYPES = {"pass", "dribble"}
DEFENSIVE_TYPES = {"tackle", "interception", "clearance", "foul", "keeper_save"}
FINAL_THIRD_X = 70.0           # SPADL pitch is 105 long; final third starts at x=70
PPDA_OPPONENT_ZONE_X = 63.0     # 60% of 105, opponent's own build-up zone (opponent frame)
PPDA_TEAM_ZONE_X = 105.0 - PPDA_OPPONENT_ZONE_X  # 42.0, same physical zone, team's own frame

PROGRESS_EVERY = 500  # games


# --- pure functions -----------------------------------------------------
# No I/O anywhere below: every function takes an already-loaded, single-game
# actions frame and a team_id (plus opponent_id for ppda), so the unit tests
# in tests/test_team_style.py run in milliseconds against a synthetic fixture.

def possession_share(actions: pd.DataFrame, team_id: int) -> float:
    """Team's share of all passes+dribbles in the game (both teams combined).

    NaN if neither team recorded a single pass or dribble (never observed in
    real data, but a hard 0/0 crash would be worse than an honest NaN).
    """
    poss = actions[actions["type_name"].isin(POSSESSION_TYPES)]
    total = len(poss)
    if total == 0:
        return float("nan")
    return (poss["team_id"] == team_id).sum() / total


def field_tilt(actions: pd.DataFrame, team_id: int) -> float:
    """Team's share of both teams' final-third (start_x > 70) passes.

    NaN if neither team completed a pass starting in the final third.
    """
    final_third_passes = actions[
        (actions["type_name"] == "pass") & (actions["start_x"] > FINAL_THIRD_X)
    ]
    total = len(final_third_passes)
    if total == 0:
        return float("nan")
    return (final_third_passes["team_id"] == team_id).sum() / total


def ppda(actions: pd.DataFrame, team_id: int, opponent_id: int) -> float:
    """Passes allowed per defensive action: opponent passes in their own
    defensive 60% of the pitch, divided by the team's defensive actions in
    that same physical zone (see the module docstring for the frame note).

    Low ppda = many defensive actions high up the pitch relative to how many
    passes the opponent gets away with deep -- i.e. aggressive pressing.

    Returns NaN when the team has zero defensive actions in that zone --
    there is no meaningful rate to report, not a rate of zero.
    """
    opponent_passes = actions[
        (actions["team_id"] == opponent_id)
        & (actions["type_name"] == "pass")
        & (actions["start_x"] < PPDA_OPPONENT_ZONE_X)
    ]
    team_def_in_zone = actions[
        (actions["team_id"] == team_id)
        & (actions["type_name"].isin(DEFENSIVE_TYPES))
        & (actions["start_x"] > PPDA_TEAM_ZONE_X)
    ]
    denom = len(team_def_in_zone)
    if denom == 0:
        return float("nan")
    return len(opponent_passes) / denom


def block_height(actions: pd.DataFrame, team_id: int) -> float:
    """Mean start_x of the team's defensive actions, in that team's own
    left-to-right frame -- already oriented, no further transformation needed.

    NaN when the team recorded zero defensive actions in the game.
    """
    team_def = actions[
        (actions["team_id"] == team_id) & (actions["type_name"].isin(DEFENSIVE_TYPES))
    ]
    if len(team_def) == 0:
        return float("nan")
    return team_def["start_x"].mean()


# --- raw counts backing the ratio columns --------------------------------
# team_style.parquet also carries the counts underlying possession_share
# (partially -- passes only, not dribbles), field_tilt, and block_height, so
# downstream consumers can weight or re-aggregate rather than only ever
# averaging ratios. `def_actions` is the team's WHOLE-GAME defensive-action
# count (the same rows block_height averages), which is a broader set than
# ppda's zone-restricted denominator -- ppda's denominator is a subset of
# def_actions, not equal to it. Documented here and in task-6-report.md so a
# later reader does not assume def_actions reconstructs ppda.

def _count_passes(actions: pd.DataFrame, team_id: int) -> int:
    return int(((actions["team_id"] == team_id) & (actions["type_name"] == "pass")).sum())


def _count_final_third_passes(actions: pd.DataFrame, team_id: int) -> int:
    return int(
        (
            (actions["team_id"] == team_id)
            & (actions["type_name"] == "pass")
            & (actions["start_x"] > FINAL_THIRD_X)
        ).sum()
    )


def _count_def_actions(actions: pd.DataFrame, team_id: int) -> int:
    return int(
        ((actions["team_id"] == team_id) & (actions["type_name"].isin(DEFENSIVE_TYPES))).sum()
    )


def _team_row(
    game_actions: pd.DataFrame,
    game_id: int,
    team_id: int,
    opponent_id: int,
    competition_name: str,
    season_name: str,
) -> dict:
    return {
        "game_id": game_id,
        "team_id": team_id,
        "opponent_team_id": opponent_id,
        "competition_name": competition_name,
        "season_name": season_name,
        "possession_share": possession_share(game_actions, team_id),
        "field_tilt": field_tilt(game_actions, team_id),
        "ppda": ppda(game_actions, team_id, opponent_id),
        "block_height": block_height(game_actions, team_id),
        "passes": _count_passes(game_actions, team_id),
        "final_third_passes": _count_final_third_passes(game_actions, team_id),
        "def_actions": _count_def_actions(game_actions, team_id),
    }


def _log(msg: str) -> None:
    """Print immediately -- this script may run detached with stdout redirected
    to a log, where a buffered stream would show no progress for minutes."""
    print(msg, flush=True)


def _check_team_id_provider_collisions(games: pd.DataFrame) -> None:
    """Fail loudly if any team_id is used by more than one provider.

    `games` must carry home_team_id/away_team_id/provider (one row per game).
    team_id has no cross-provider crosswalk (see the module docstring) -- this
    is the structural guard for that hazard, mirroring build_spadl.py's
    game_id collision check. Raises ValueError naming the offending ids rather
    than warning, because a silent collision would corrupt every later
    groupby("team_id") over team_style.parquet without any visible symptom.
    """
    home = games[["home_team_id", "provider"]].rename(columns={"home_team_id": "team_id"})
    away = games[["away_team_id", "provider"]].rename(columns={"away_team_id": "team_id"})
    pairs = pd.concat([home, away], ignore_index=True).drop_duplicates()

    providers_per_team = pairs.groupby("team_id")["provider"].nunique()
    offenders = providers_per_team[providers_per_team > 1]
    if len(offenders):
        raise ValueError(
            f"{len(offenders)} team_id(s) used by more than one provider: "
            f"{sorted(offenders.index.tolist())[:10]}. team_id is provider-scoped "
            f"with no crosswalk -- this would silently blend two unrelated teams "
            f"in any groupby('team_id') over team_style.parquet."
        )


def build_team_style(actions: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Group actions by game, compute both teams' rows per game.

    `actions` need only carry game_id/team_id/type_name/start_x -- callers
    should read the parquet with `columns=` pruning for speed (see main()).
    `games` must carry game_id/home_team_id/away_team_id/competition_name/
    season_name for every game_id present in `actions`.
    """
    games_by_id = games.set_index("game_id")
    total_games = actions["game_id"].nunique()
    _log(f"grouping {len(actions):,} actions into {total_games:,} games...")

    rows: list[dict] = []
    started = time.time()
    n = 0
    for game_id, game_actions in actions.groupby("game_id", sort=False):
        if game_id not in games_by_id.index:
            raise ValueError(f"game {game_id} has actions but no games.parquet row")
        meta = games_by_id.loc[game_id]
        home_id = int(meta["home_team_id"])
        away_id = int(meta["away_team_id"])
        comp = meta["competition_name"]
        season = meta["season_name"]

        rows.append(_team_row(game_actions, game_id, home_id, away_id, comp, season))
        rows.append(_team_row(game_actions, game_id, away_id, home_id, comp, season))

        n += 1
        if n % PROGRESS_EVERY == 0:
            _log(f"  {n:,}/{total_games:,} games ({time.time() - started:.0f}s elapsed)")

    _log(f"done: {n:,} games -> {len(rows):,} team-match rows in {time.time() - started:.0f}s")
    return pd.DataFrame(rows)


def _summarise(team_style: pd.DataFrame) -> None:
    _log("\n" + "=" * 72)
    _log("TEAM STYLE FEATURES")
    _log("=" * 72)
    _log(f"  rows: {len(team_style):,}  games: {team_style['game_id'].nunique():,}  "
         f"teams: {team_style['team_id'].nunique():,}")
    for col in ("possession_share", "field_tilt", "ppda", "block_height"):
        s = team_style[col]
        n_nan = s.isna().sum()
        finite = s.dropna()
        _log(f"  {col:<18} mean={finite.mean():.3f} std={finite.std():.3f} "
             f"min={finite.min():.3f} max={finite.max():.3f} nan={n_nan}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build per-team-match style features (possession share, field tilt, "
            "PPDA, block height) from data/processed/spadl_actions.parquet and "
            "games.parquet, writing data/processed/team_style.parquet -- one row "
            "per (game_id, team_id)."
        )
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N games -- a fast smoke run over every code path.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    started = time.time()

    if not config.SPADL_PARQUET.exists():
        raise SystemExit(
            f"{config.SPADL_PARQUET} not found -- run models/build_spadl.py first"
        )
    if not config.GAMES_PARQUET.exists():
        raise SystemExit(
            f"{config.GAMES_PARQUET} not found -- run models/build_spadl.py first"
        )

    _log(f"reading {config.SPADL_PARQUET.name} (game_id, team_id, type_name, start_x only)...")
    actions = pd.read_parquet(
        config.SPADL_PARQUET, columns=["game_id", "team_id", "type_name", "start_x"]
    )
    games = pd.read_parquet(
        config.GAMES_PARQUET,
        columns=[
            "game_id", "home_team_id", "away_team_id", "competition_name", "season_name",
            "provider",
        ],
    )
    _log(f"loaded {len(actions):,} actions across {actions['game_id'].nunique():,} games, "
         f"{len(games):,} games ({time.time() - started:.0f}s elapsed)")

    # Structural guard, checked on the FULL games table regardless of --limit --
    # see the module docstring and _check_team_id_provider_collisions' docstring.
    _check_team_id_provider_collisions(games)
    games = games.drop(columns=["provider"])

    if args.limit is not None:
        keep_ids = set(games["game_id"].head(args.limit))
        games = games[games["game_id"].isin(keep_ids)]
        actions = actions[actions["game_id"].isin(keep_ids)]
        _log(f"--limit {args.limit}: restricted to {len(keep_ids):,} games")

    team_style = build_team_style(actions, games)

    expected_rows = 2 * games["game_id"].nunique()
    if len(team_style) != expected_rows:
        raise ValueError(
            f"expected {expected_rows} rows (2 per game), got {len(team_style)}"
        )
    if team_style.duplicated(subset=["game_id", "team_id"]).any():
        raise ValueError("duplicate (game_id, team_id) rows in team_style output")

    _summarise(team_style)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    team_style.to_parquet(config.TEAM_STYLE_PARQUET, engine="pyarrow", index=False)
    _log(f"\nwrote {config.TEAM_STYLE_PARQUET} "
         f"({config.TEAM_STYLE_PARQUET.stat().st_size / 1e6:.2f} MB)")
    _log(f"total wall clock: {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
