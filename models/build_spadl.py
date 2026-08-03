"""Build the unified SPADL action store from both providers' raw event data.

Reads the raw StatsBomb and Wyscout trees fetched by ``data/fetch_statsbomb.py``
and ``data/fetch_wyscout.py`` and writes two tables that every later modeling
phase consumes:

* ``data/processed/spadl_actions.parquet`` -- one row per SPADL action, with
  ``provider``/``competition_name``/``season_name`` stamped on so a single frame
  can be sliced by source.
* ``data/processed/games.parquet`` -- one row per game, carrying the home/away
  team ids and kickoff date that the action rows deliberately do not repeat.

Orientation (the load-bearing detail)
-------------------------------------
socceraction's ``convert_to_actions`` already calls ``_fix_direction_of_play``
internally, which leaves a game on a *fixed pitch*: the home team attacks +x and
the away team attacks -x. That is NOT what downstream zone/progression logic
wants. ``spadl.play_left_to_right`` mirrors the away team's rows back, so every
action ends up oriented with the *acting* team attacking +x. Verified on real
data: before the call, home shots average start_x 86.6 and away shots 14.4;
after it, both sides average ~88-90. Skipping this call silently makes every
cross-team spatial feature in later phases meaningless, which is why
``tests/test_spadl.py::test_acting_team_attacks_positive_x`` guards it.

Failures are loud on purpose
----------------------------
Neither provider is optional. Task 4 flattened the Wyscout tree specifically so
``PublicWyscoutLoader`` reads it as-is and proved it does, so a loader error here
is a real bug -- there is no warn-and-skip path that would let a zeroed-out
provider slip through to the parquet.

Usage:
    .venv/bin/python models/build_spadl.py
        Full rebuild of both tables from all configured competition-seasons.
    .venv/bin/python models/build_spadl.py --resume
        Keep the rows already in the parquets and convert only missing games.
    .venv/bin/python models/build_spadl.py --limit 3
        Convert at most 3 games per competition-season -- a fast end-to-end
        smoke run that exercises every code path without the full ~10 min cost.
        Writes to the real paths, so follow it with a full rebuild.
"""
import json
import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

# Allow `python models/build_spadl.py` (direct execution, as the Makefile's
# `data` target and this script's usage docstring both do) to resolve
# `data.config`. Direct execution only puts this file's own directory on
# sys.path, not the repo root, so `from data import config` would otherwise
# raise ModuleNotFoundError. Harmless no-op when already importable (e.g.
# under pytest, where conftest.py has already inserted the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import socceraction.spadl as spadl  # noqa: E402
from socceraction.data.statsbomb import StatsBombLoader  # noqa: E402
from socceraction.data.wyscout import PublicWyscoutLoader  # noqa: E402
from socceraction.spadl import statsbomb as statsbomb_spadl  # noqa: E402
from socceraction.spadl import wyscout as wyscout_spadl  # noqa: E402

from data import config  # noqa: E402

# Column order of the action store. The first 14 are exactly what
# convert_to_actions emits; the rest are added here.
ACTION_COLUMNS = [
    "game_id",
    "original_event_id",
    "period_id",
    "time_seconds",
    "team_id",
    "player_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "type_id",
    "type_name",
    "result_id",
    "result_name",
    "bodypart_id",
    "bodypart_name",
    "action_id",
    "provider",
    "competition_name",
    "season_name",
]

GAME_COLUMNS = [
    "game_id",
    "home_team_id",
    "away_team_id",
    "competition_name",
    "season_name",
    "game_date",
    "provider",
]

# id -> name maps straight off socceraction.spadl.config, so the names in the
# parquet can never drift from the ids the converters emit. Equivalent to
# spadl.add_names() (verified row-for-row on real data) but a cheap .map()
# instead of three full-frame merges, which matters at ~5.7M rows.
TYPE_NAMES = dict(enumerate(spadl.config.actiontypes))
RESULT_NAMES = dict(enumerate(spadl.config.results))
BODYPART_NAMES = dict(enumerate(spadl.config.bodyparts))

PROGRESS_EVERY = 50


def _silence_library_noise() -> None:
    """Mute socceraction's own deprecation/inference chatter.

    These fire once or twice per converted game (~3,500 games), which would bury
    this script's progress output. Each is a known internal-to-socceraction
    pattern, not a signal about our data:
    - "Inferred xy/shot_fidelity_version": StatsBomb converter reporting the
      coordinate fidelity it detected. Inference is what we want.
    - pandas FutureWarnings from `.fillna(inplace=True)` on a slice inside the
      loader and converter.
    """
    warnings.filterwarnings("ignore", message="Inferred .*fidelity_version")
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module=r"socceraction\..*",
    )
    warnings.filterwarnings(
        "ignore",
        message=".*Downcasting object dtype arrays on .fillna.*",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=".*chained assignment.*",
        category=FutureWarning,
    )


def _log(msg: str) -> None:
    """Print immediately.

    This script is meant to be run detached with stdout redirected to a log
    (`nohup ... > /tmp/spadl_build.log 2>&1 &`), where a buffered stream would
    show no progress for minutes at a time.
    """
    print(msg, flush=True)


def _convert_game(
    convert,
    events: pd.DataFrame,
    game_id: int,
    home_team_id: int,
) -> pd.DataFrame:
    """Convert one game's events to SPADL actions oriented acting-team-attacks-+x.

    Kept provider-agnostic: `convert` is the provider's ``convert_to_actions``,
    which both take ``(events, home_team_id)`` and both leave the game on a
    fixed pitch, so both need the same ``play_left_to_right`` correction.
    """
    actions = convert(events, home_team_id)
    actions = spadl.play_left_to_right(actions, home_team_id)
    # The converters carry game_id through from the events, but the synthetic
    # dribble rows socceraction inserts copy it from a shifted frame -- assert
    # rather than trust, because a wrong game_id here would silently mis-attribute
    # actions in every downstream join.
    if not (actions["game_id"] == game_id).all():
        raise ValueError(f"game {game_id}: converter emitted foreign game_ids")
    actions = _drop_shootouts(actions)
    return actions


# --- orientation quarantine --------------------------------------------------
# A team-period is mis-oriented if its shots come from its own half. Three or
# more shots averaging below the halfway line is not a style of play, it is a
# coordinate frame that did not get flipped.
MISORIENT_MIN_SHOTS = 3
MISORIENT_MAX_MEAN_X = 45.0
# A systemic orientation regression would quarantine the corpus rather than a
# few games, so refuse to write instead of quietly deleting most of it.
MISORIENT_MAX_SHARE = 0.005


def _drop_misoriented_games(actions: pd.DataFrame) -> tuple[pd.DataFrame, set[int]]:
    """Remove games where some team-period is in the wrong coordinate frame.

    Teams change ends at half time. socceraction's Wyscout converter gets that
    wrong for a small number of matches, leaving one team's whole period
    mirrored -- confirmed by the shape of the error rather than by the shots
    alone: in Spain v Russia (game 2058004) the away team's period-1 defensive
    actions average x 74.8 while its attacking actions average 33.4, which is
    the pitch inside out, and its successful penalty is recorded at x 11.55
    instead of ~94.

    Detected on shots because that test is physically unambiguous. `def_x >
    att_x` looks like a stronger signal but is not: it also flags StatsBomb
    team-periods where a side made 12 tackles and 300 dribbles and the two
    means differ by 2 units, which is noise.

    This is pre-existing and was NOT introduced by the shootout exclusion --
    that only removed the penalties whose x ~94 had been dragging one of these
    games' shot means back above the threshold, hiding it from the frame guard
    in models/backbone_frames.
    """
    shots = actions[actions["type_name"].str.startswith("shot")]
    if shots.empty:
        return actions, set()
    by_team_period = shots.groupby(["game_id", "team_id", "period_id"])["start_x"].agg(
        ["size", "mean"]
    )
    suspect = by_team_period[
        (by_team_period["size"] >= MISORIENT_MIN_SHOTS)
        & (by_team_period["mean"] < MISORIENT_MAX_MEAN_X)
    ]
    quarantined = {int(g) for g, _, _ in suspect.index}
    if not quarantined:
        return actions, set()

    total_games = actions["game_id"].nunique()
    share = len(quarantined) / total_games
    if share > MISORIENT_MAX_SHARE:
        raise ValueError(
            f"orientation quarantine would drop {len(quarantined)} of {total_games} "
            f"games ({share:.1%}), above the {MISORIENT_MAX_SHARE:.1%} bound. That is "
            "a systemic frame regression, not a handful of bad matches -- refusing "
            "to write. Check play_left_to_right in _convert_game."
        )
    reasons = []
    for (game_id, team_id, period_id), row in suspect.iterrows():
        detail = (f"team {int(team_id)} period {int(period_id)}: {int(row['size'])} shots "
                  f"averaging start_x {row['mean']:.1f}")
        _log(f"[quarantine] game {game_id} {detail} -- mis-oriented, dropping the whole game")
        reasons.append({"game_id": int(game_id), "reason": "misoriented_team_period",
                        "detail": detail})
    _log(f"[quarantine] dropped {len(quarantined)} of {total_games} games "
         f"({share:.2%}) for wrong-frame team-periods")

    # Persist the evidence. Downstream builds assert that every row joins a
    # game, and those assertions must stay strict -- so they need to know which
    # absences are deliberate rather than being loosened to tolerate any.
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.QUARANTINED_GAMES_JSON.write_text(json.dumps(reasons, indent=2))
    _log(f"wrote {config.QUARANTINED_GAMES_JSON}")
    return actions[~actions["game_id"].isin(quarantined)].reset_index(drop=True), quarantined


# Periods 1-2 are regulation, 3-4 extra time, 5 the penalty shootout.
SHOOTOUT_PERIOD_ID = 5


def _drop_shootouts(actions: pd.DataFrame) -> pd.DataFrame:
    """Remove penalty-shootout actions (period 5).

    A shootout is a tiebreak procedure, not football: it has no possession, no
    game state and no next action, so every layer of this project misreads it.
    The knockout rounds of the six tournaments in the pool put 241 shootout
    penalties and 25 affected matches into the corpus, which would otherwise:

      * inflate match length, because both match-length derivations sum each
        period's own duration and a shootout adds ~7 minutes of phantom clock.
        The two derivations are supposed to cross-check each other, but StatsBomb
        fires "Half End" for period 5 as well, so they would agree while both
        were wrong -- see build_player_base.match_end_minutes_from_half_end,
        which excludes the same period for the same reason.
      * poison the value backbone. Every one is a `shot_penalty`, and
        `vaep.formula` applies a fixed 0.792453 scoring prior to that type, so
        a shootout would read as a string of near-certain chances. The VAEP
        labels are worse: they look 10 actions ahead, which inside a shootout
        means "did someone score later in the shootout".

    Extra time (periods 3 and 4) is real football and is kept.
    """
    return actions[actions["period_id"] != SHOOTOUT_PERIOD_ID].reset_index(drop=True)


def _build_statsbomb(skip_game_ids: set[int], limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert every competition-season in config.STATSBOMB_TARGETS."""
    loader = StatsBombLoader(getter="local", root=str(config.STATSBOMB_RAW))
    competitions = loader.competitions()

    action_frames: list[pd.DataFrame] = []
    game_frames: list[pd.DataFrame] = []

    for target in config.STATSBOMB_TARGETS:
        matched = competitions[
            (competitions["competition_name"] == target.competition_name)
            & (competitions["season_name"] == target.season_name)
        ]
        # Resolving by name (not hardcoded ids) is config.py's contract; a name
        # that no longer matches is a broken target, not something to skip past.
        if len(matched) != 1:
            raise ValueError(
                f"{target.competition_name} {target.season_name}: expected exactly one "
                f"competition row in competitions.json, found {len(matched)}"
            )
        row = matched.iloc[0]
        games = loader.games(int(row["competition_id"]), int(row["season_id"]))
        label = f"{target.competition_name} {target.season_name}"
        _log(f"[statsbomb] {label}: {len(games)} games on disk "
             f"(audited expectation {target.expected_matches})")

        if limit is not None:
            games = games.head(limit)

        per_competition: list[pd.DataFrame] = []
        started = time.time()
        for n, game in enumerate(games.itertuples(index=False), start=1):
            if int(game.game_id) in skip_game_ids:
                continue
            events = loader.events(int(game.game_id))
            per_competition.append(
                _convert_game(
                    statsbomb_spadl.convert_to_actions,
                    events,
                    int(game.game_id),
                    int(game.home_team_id),
                )
            )
            if n % PROGRESS_EVERY == 0:
                _log(f"[statsbomb] {label}: {n}/{len(games)} games "
                     f"({time.time() - started:.0f}s elapsed)")

        kept = games[~games["game_id"].astype(int).isin(skip_game_ids)]
        if per_competition:
            actions = pd.concat(per_competition, ignore_index=True)
            # StatsBomb event ids are UUID strings; the synthetic dribble rows
            # carry NaN. Coerce to a nullable string column so this can later be
            # concatenated with Wyscout's integer ids without pyarrow choking on
            # a mixed str/int object column.
            actions["original_event_id"] = actions["original_event_id"].astype("string")
            actions["provider"] = "statsbomb"
            actions["competition_name"] = target.competition_name
            actions["season_name"] = target.season_name
            action_frames.append(actions)
            _log(f"[statsbomb] {label}: {len(kept)} games -> {len(actions):,} actions "
                 f"in {time.time() - started:.0f}s")
        else:
            _log(f"[statsbomb] {label}: all {len(games)} games already present, skipped")

        meta = kept[["game_id", "home_team_id", "away_team_id", "game_date"]].copy()
        meta["competition_name"] = target.competition_name
        meta["season_name"] = target.season_name
        meta["provider"] = "statsbomb"
        game_frames.append(meta)

    return _stack(action_frames, ACTION_COLUMNS), _stack(game_frames, GAME_COLUMNS)


def _build_wyscout(skip_game_ids: set[int], limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert every competition-season the public Wyscout dataset ships.

    ``download=False`` is mandatory: PublicWyscoutLoader.__init__ re-downloads
    the entire upstream repo when asked to, and Task 4 already put the flattened
    tree on disk.
    """
    loader = PublicWyscoutLoader(root=str(config.WYSCOUT_RAW), download=False)
    competitions = loader.competitions()

    action_frames: list[pd.DataFrame] = []
    game_frames: list[pd.DataFrame] = []

    for row in competitions.itertuples(index=False):
        games = loader.games(int(row.competition_id), int(row.season_id))
        label = f"{row.competition_name} {row.season_name}"
        _log(f"[wyscout] {label}: {len(games)} games on disk")

        if limit is not None:
            games = games.head(limit)

        per_competition: list[pd.DataFrame] = []
        started = time.time()
        # Games are processed one competition-season at a time because
        # loader.events() memoises the parsed league-wide events JSON (150-190 MB
        # each) and only keeps one at a time -- interleaving leagues would
        # re-parse those files thousands of times.
        for n, game in enumerate(games.itertuples(index=False), start=1):
            if int(game.game_id) in skip_game_ids:
                continue
            events = loader.events(int(game.game_id))
            per_competition.append(
                _convert_game(
                    wyscout_spadl.convert_to_actions,
                    events,
                    int(game.game_id),
                    int(game.home_team_id),
                )
            )
            if n % PROGRESS_EVERY == 0:
                _log(f"[wyscout] {label}: {n}/{len(games)} games "
                     f"({time.time() - started:.0f}s elapsed)")

        kept = games[~games["game_id"].astype(int).isin(skip_game_ids)]
        if per_competition:
            actions = pd.concat(per_competition, ignore_index=True)
            # Wyscout event ids are integers (NaN on synthetic dribbles). Via
            # Int64 so the string form is "253668302", not "253668302.0".
            actions["original_event_id"] = (
                pd.to_numeric(actions["original_event_id"], errors="coerce")
                .astype("Int64")
                .astype("string")
            )
            actions["provider"] = "wyscout"
            actions["competition_name"] = row.competition_name
            actions["season_name"] = row.season_name
            action_frames.append(actions)
            _log(f"[wyscout] {label}: {len(kept)} games -> {len(actions):,} actions "
                 f"in {time.time() - started:.0f}s")
        else:
            _log(f"[wyscout] {label}: all {len(games)} games already present, skipped")

        meta = games[["game_id", "home_team_id", "away_team_id", "game_date"]].copy()
        meta = meta[~meta["game_id"].astype(int).isin(skip_game_ids)]
        meta["competition_name"] = row.competition_name
        meta["season_name"] = row.season_name
        meta["provider"] = "wyscout"
        game_frames.append(meta)

    return _stack(action_frames, ACTION_COLUMNS), _stack(game_frames, GAME_COLUMNS)


def _stack(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """Concatenate provider frames, keeping the canonical column order.

    Returns an empty frame with the right columns when nothing was converted, so
    callers never have to special-case a fully-resumed run.
    """
    if not frames:
        return pd.DataFrame(columns=columns)
    stacked = pd.concat(frames, ignore_index=True)
    present = [c for c in columns if c in stacked.columns]
    return stacked[present]


def _add_names(actions: pd.DataFrame) -> pd.DataFrame:
    """Attach the human-readable type/result/bodypart names downstream code reads."""
    actions["type_name"] = actions["type_id"].map(TYPE_NAMES)
    actions["result_name"] = actions["result_id"].map(RESULT_NAMES)
    actions["bodypart_name"] = actions["bodypart_id"].map(BODYPART_NAMES)
    for col in ("type_name", "result_name", "bodypart_name"):
        unmapped = actions[col].isna().sum()
        if unmapped:
            raise ValueError(
                f"{unmapped} rows have a {col.replace('_name', '_id')} outside "
                f"socceraction.spadl.config -- id/name maps are out of sync"
            )
    return actions


def _normalise_dtypes(actions: pd.DataFrame, games: pd.DataFrame) -> None:
    """Pin the id dtypes so both providers land on one schema in the parquet.

    StatsBomb emits player_id as float64 (it has null-capable columns), Wyscout
    as int64; concatenating gives float64 and player ids read back as 3155.0.
    Nullable Int64 keeps them integers while still allowing nulls.
    """
    for col in ("game_id", "team_id", "period_id", "type_id", "result_id",
                "bodypart_id", "action_id"):
        actions[col] = actions[col].astype("int64")
    actions["player_id"] = actions["player_id"].astype("Int64")
    for col in ("time_seconds", "start_x", "start_y", "end_x", "end_y"):
        actions[col] = actions[col].astype("float64")
    for col in ("game_id", "home_team_id", "away_team_id"):
        games[col] = games[col].astype("int64")
    games["game_date"] = pd.to_datetime(games["game_date"])


def _check_integrity(actions: pd.DataFrame, games: pd.DataFrame) -> None:
    """Fail loudly on the corruption modes that would poison every later phase."""
    if actions.empty:
        raise ValueError("no actions were converted -- refusing to write an empty store")

    providers = set(actions["provider"].unique())
    if providers != {"statsbomb", "wyscout"}:
        raise ValueError(
            f"expected rows from both providers, got {providers}. Both raw trees are "
            "on disk, so a missing provider is a bug, not an acceptable partial build."
        )

    # The two providers' game_ids happen not to collide today (StatsBomb
    # 265839-3901263, Wyscout 1694390-2576338 -- overlapping ranges, zero shared
    # ids). Nothing guarantees that for future data, and a collision would fuse
    # two unrelated games in every groupby("game_id"), so assert it.
    by_provider = actions.groupby("provider")["game_id"].unique()
    sb_ids = set(by_provider.get("statsbomb", []))
    wy_ids = set(by_provider.get("wyscout", []))
    collisions = sb_ids & wy_ids
    if collisions:
        raise ValueError(
            f"{len(collisions)} game_id(s) used by both providers, e.g. "
            f"{sorted(collisions)[:5]}. game_id must be globally unique."
        )

    if games["game_id"].duplicated().any():
        raise ValueError("games.parquet has duplicate game_id rows")

    orphans = set(actions["game_id"].unique()) - set(games["game_id"])
    if orphans:
        raise ValueError(f"{len(orphans)} game(s) have actions but no metadata row")


def _summarise(actions: pd.DataFrame, games: pd.DataFrame) -> None:
    _log("\n" + "=" * 72)
    _log("SPADL ACTION STORE")
    _log("=" * 72)
    per_competition = (
        actions.groupby(["provider", "competition_name", "season_name"])
        .agg(games=("game_id", "nunique"), actions=("action_id", "size"))
        .reset_index()
    )
    for row in per_competition.itertuples(index=False):
        per_game = row.actions / row.games
        _log(f"  {row.provider:<10} {row.competition_name:<24} {row.season_name:<10} "
             f"{row.games:>5} games  {row.actions:>10,} actions  "
             f"{per_game:>7.1f}/game")

    _log("-" * 72)
    for provider, block in actions.groupby("provider"):
        _log(f"  {provider}: {block['game_id'].nunique():,} games, {len(block):,} actions")
    _log(f"  TOTAL: {actions['game_id'].nunique():,} games, {len(actions):,} actions")

    per_game = actions.groupby("game_id").size()
    _log(f"  actions per game: min={per_game.min()} max={per_game.max()} "
         f"mean={per_game.mean():.1f} median={per_game.median():.0f}")
    outliers = per_game[(per_game < 800) | (per_game > 2400)]
    if len(outliers):
        _log(f"  WARNING: {len(outliers)} game(s) outside the plausible 800-2400 band:")
        joined = outliers.to_frame("n_actions").join(games.set_index("game_id"))
        for row in joined.itertuples():
            _log(f"    game {row.Index} {row.provider} {row.competition_name} "
                 f"{row.season_name} -> {row.n_actions} actions")

    # Orientation proof, not an assumption: after play_left_to_right every team's
    # shots should point at the same goal (x=105), so BOTH sides of a game must
    # average well into the attacking half.
    shots = actions[actions["type_name"] == "shot"]
    per_team = shots.groupby(["game_id", "team_id"])["start_x"].mean()
    _log(f"  orientation check: {len(shots):,} shots, mean start_x={shots['start_x'].mean():.1f}, "
         f"{(per_team > 52.5).mean():.2%} of team-games average start_x > 52.5 "
         f"(pre-orientation this would be ~50%)")

    null_players = actions["player_id"].isna().sum()
    zero_players = (actions["player_id"] == 0).sum()
    _log(f"  player_id: {null_players:,} null, {zero_players:,} zero "
         f"(Wyscout uses 0 for player-less actions -- exclude when aggregating per player)")


def _load_existing() -> tuple[pd.DataFrame, pd.DataFrame, set[int]]:
    """Read whatever is already built, for --resume."""
    if not (config.SPADL_PARQUET.exists() and config.GAMES_PARQUET.exists()):
        _log("--resume: no complete existing build found, converting everything")
        return pd.DataFrame(), pd.DataFrame(), set()
    actions = pd.read_parquet(config.SPADL_PARQUET)
    games = pd.read_parquet(config.GAMES_PARQUET)
    done = set(actions["game_id"].astype(int))
    _log(f"--resume: {len(actions):,} actions across {len(done):,} games already built; "
         "those games will be skipped")
    return actions, games, done


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert raw StatsBomb and Wyscout event data into the unified SPADL "
            "action store at data/processed/spadl_actions.parquet, plus the game "
            "metadata table at data/processed/games.parquet. Every action is "
            "oriented so the acting team attacks +x on a 105x68 pitch."
        )
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Keep the actions already in the parquets and convert only games that "
            "are missing. Default is a full rebuild."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Convert at most N games per competition-season. A fast smoke run over "
            "every code path; writes to the real output paths, so follow it with a "
            "full rebuild."
        ),
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    _silence_library_noise()
    started = time.time()

    existing_actions, existing_games, skip_game_ids = (
        _load_existing() if args.resume else (pd.DataFrame(), pd.DataFrame(), set())
    )

    sb_actions, sb_games = _build_statsbomb(skip_game_ids, args.limit)
    wy_actions, wy_games = _build_wyscout(skip_game_ids, args.limit)

    actions = _stack(
        [f for f in (existing_actions, sb_actions, wy_actions) if not f.empty],
        ACTION_COLUMNS,
    )
    games = _stack(
        [f for f in (existing_games, sb_games, wy_games) if not f.empty],
        GAME_COLUMNS,
    )

    actions = _add_names(actions)
    actions, quarantined = _drop_misoriented_games(actions)
    if quarantined:
        games = games[~games["game_id"].isin(quarantined)].reset_index(drop=True)
    actions = actions[ACTION_COLUMNS]
    games = games[GAME_COLUMNS].drop_duplicates(subset=["game_id"]).reset_index(drop=True)
    _normalise_dtypes(actions, games)
    _check_integrity(actions, games)
    _summarise(actions, games)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    actions.to_parquet(config.SPADL_PARQUET, engine="pyarrow", index=False)
    games.to_parquet(config.GAMES_PARQUET, engine="pyarrow", index=False)

    _log(f"\nwrote {config.SPADL_PARQUET} "
         f"({config.SPADL_PARQUET.stat().st_size / 1e6:.1f} MB)")
    _log(f"wrote {config.GAMES_PARQUET} "
         f"({config.GAMES_PARQUET.stat().st_size / 1e6:.1f} MB)")
    _log(f"total wall clock: {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
