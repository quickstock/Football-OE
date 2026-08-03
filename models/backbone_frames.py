"""Coordinate-frame contract for the possession-value backbone.

`data/processed/spadl_actions.parquet` is persisted in the **acting-team frame**:
`models/build_spadl.py` applies `spadl.play_left_to_right(actions, home_team_id)`
once for both providers, so every action's coordinates sit in the attacking frame
of the team that performed it.

Layer 1's two models want different frames:

* **xT** (`socceraction.xthreat`) bins `start_x`/`end_x` directly and has no team
  logic anywhere, so it wants the acting-team frame — the stored frame, as-is.
* **VAEP features** (`socceraction.vaep.features`) want the **fixed home-team
  frame** that socceraction's own converters emit. `fs.play_left_to_right`
  re-orients a whole game-state window onto the frame of the team performing the
  most recent action, computing its away mask once from `gamestates[0]`. Handing
  it acting-team data mixes frames inside a single window and corrupts every
  delta feature (`dx_a01`, `space_delta`, ...).

`play_left_to_right` mirrors only away-team rows, so it is an involution:
applying it to stored data yields the fixed frame, and applying it again returns
the stored frame. `tests/test_backbone_frames.py` pins our implementation to
socceraction's on real games.
"""
from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from socceraction.spadl import config as spadlconfig  # noqa: E402

from data import config  # noqa: E402

FIELD_LENGTH: float = spadlconfig.field_length
FIELD_WIDTH: float = spadlconfig.field_width

ACTING_FRAME = "acting"
FIXED_FRAME = "fixed"
UNKNOWN_FRAME = "unknown"

_MIRRORED_X = ("start_x", "end_x")
_MIRRORED_Y = ("start_y", "end_y")


def mirror_away_team(actions: pd.DataFrame, home_team_id: int) -> pd.DataFrame:
    """Mirror the away team's coordinates through the pitch centre.

    This is an involution, and it is the *only* coordinate transform in the
    project. Callers must know which frame their input is in: applying it to
    acting-team data yields the fixed home frame and vice versa.
    """
    out = actions.copy()
    away = out["team_id"].to_numpy() != home_team_id
    for col in _MIRRORED_X:
        out.loc[away, col] = FIELD_LENGTH - out.loc[away, col]
    for col in _MIRRORED_Y:
        out.loc[away, col] = FIELD_WIDTH - out.loc[away, col]
    return out


def detect_frame(actions: pd.DataFrame, home_team_id: int, min_shots: int = 5) -> str:
    """Infer which frame `actions` is in from where each team shoots.

    Acting-team frame: both sides shoot at high x. Fixed frame: only the home
    side does. Returns ``"unknown"`` when either side has too few shots to call
    it. Measured separation is wide (86.6/90.6 acting vs 86.6/14.4 fixed), so the
    60/45 thresholds are not close to either case.
    """
    shots = actions[actions["type_name"].str.startswith("shot")]
    home_x = shots.loc[shots["team_id"] == home_team_id, "start_x"]
    away_x = shots.loc[shots["team_id"] != home_team_id, "start_x"]
    if len(home_x) < min_shots or len(away_x) < min_shots:
        return UNKNOWN_FRAME
    if home_x.mean() <= 60:
        return UNKNOWN_FRAME
    if away_x.mean() > 60:
        return ACTING_FRAME
    if away_x.mean() < 45:
        return FIXED_FRAME
    return UNKNOWN_FRAME


def to_fixed_frame(
    actions: pd.DataFrame, home_team_id: int, verify: bool = True
) -> pd.DataFrame:
    """Convert stored acting-team-frame actions to the fixed home-team frame.

    `verify` re-checks the output frame whenever there are enough shots to tell,
    which catches the catastrophic case of passing already-fixed data.
    """
    out = mirror_away_team(actions, home_team_id)
    if verify:
        detected = detect_frame(out, home_team_id)
        if detected == ACTING_FRAME:
            raise ValueError(
                "to_fixed_frame() produced acting-team-frame output, which means "
                "the input was already in the fixed frame. Check the caller."
            )
    return out


def load_games(
    provider: str | None = None, competitions: list[str] | None = None
) -> pd.DataFrame:
    """Game metadata, optionally filtered by provider and competition name."""
    games = pd.read_parquet(config.GAMES_PARQUET)
    if provider is not None:
        games = games[games["provider"] == provider]
    if competitions is not None:
        games = games[games["competition_name"].isin(competitions)]
    missing = games["home_team_id"].isna() | games["away_team_id"].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} games lack home/away team ids")
    return games.sort_values("game_id").reset_index(drop=True)


def backbone_train_game_ids(pool=None) -> set[int]:
    """Game ids the value backbone is allowed to FIT on.

    Everything else in the corpus is scored by a model that never saw it. The
    VAEP feature parquets carry only `game_id`, not `competition_name`, so this
    resolves the pool through games.parquet and is the single place that
    mapping lives -- xT and VAEP must agree on it or they are two backbones.

    Fails loudly on an empty result: a typo'd competition name would otherwise
    silently train on nothing and produce a model that is quietly garbage.
    """
    if pool is None:
        pool = config.BACKBONE_TRAIN_POOL
    wanted = {(t.competition_name, t.season_name) for t in pool}
    games = load_games(provider=config.BACKBONE_TRAIN_PROVIDER)
    keyed = games[
        games.apply(
            lambda r: (r["competition_name"], r["season_name"]) in wanted, axis=1
        )
    ]
    if keyed.empty:
        raise ValueError(
            f"backbone train pool {sorted(wanted)} matched no games in "
            f"{config.GAMES_PARQUET.name} -- check the competition/season strings"
        )
    missing = wanted - set(zip(keyed["competition_name"], keyed["season_name"]))
    if missing:
        raise ValueError(f"backbone train pool entries absent from the corpus: {sorted(missing)}")
    return set(keyed["game_id"].astype(int))


def load_game_actions(game_id: int, columns: list[str] | None = None) -> pd.DataFrame:
    """One game's actions, sorted by `action_id` on a clean RangeIndex.

    Sorting on `action_id` alone is deliberate: it is the converter's canonical
    sequence, unique within a game, and already consistent with period order.
    `time_seconds` has ties (up to 3 actions share a second), so sorting on it
    first could reorder simultaneous actions away from the intended sequence.

    The clean RangeIndex is load-bearing: `vaep.labels` and `vaep.formula` both
    use positional operations (`shift`, `iloc[len(y) - 1]`, `prev_x[:1]`).
    """
    actions = pd.read_parquet(
        config.SPADL_PARQUET, columns=columns, filters=[("game_id", "==", int(game_id))]
    )
    actions = actions.sort_values("action_id").reset_index(drop=True)
    if not actions["action_id"].is_unique:
        raise ValueError(f"game {game_id} has duplicate action_ids")
    return actions


def iter_games(
    provider: str | None = None,
    competitions: list[str] | None = None,
    columns: list[str] | None = None,
) -> Iterator[tuple[pd.Series, pd.DataFrame]]:
    """Yield `(game_metadata_row, actions)` per game, in game_id order.

    One game at a time by design: the per-game contract above is required by
    every socceraction function we call, and the whole corpus is only ~4 minutes
    of work this way.
    """
    for _, meta in load_games(provider, competitions).iterrows():
        yield meta, load_game_actions(int(meta["game_id"]), columns=columns)
