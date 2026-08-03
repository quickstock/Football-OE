"""Build the VAEP feature matrix and labels for the whole corpus.

One parquet per provider, one row per SPADL action, 568 canonical socceraction
features at `nb_prev_actions=3` plus the two labels.

Per-game by construction, because every socceraction function involved requires
it (see `backbone_frames`). Measured cost: 0.07 s/game, so ~4 minutes for all
3,492 games single-threaded — no parallelism needed.

Two traps this module exists to contain:

* **`fs.gamestates(actions, 3)[0] IS `actions`, and `fs.play_left_to_right`
  mutates it in place.** We therefore build labels first and hand the
  transformers a copy, so neither the caller's frame nor the labels are touched.
* **Train/serve skew.** `models/score_actions.py` reads the parquet this script
  writes rather than recomputing features, so the scoring path cannot drift from
  the training path.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import socceraction.spadl as spadl  # noqa: E402
import socceraction.vaep.features as fs  # noqa: E402

from data import config  # noqa: E402
from models import backbone_frames as bf  # noqa: E402
from models import vaep_labels  # noqa: E402

# The canonical VAEP transformer list. Kept complete on purpose: this is the
# published feature set, and fidelity matters for the methodology write-up.
XFNS = [
    fs.actiontype_onehot,
    fs.result_onehot,
    fs.actiontype_result_onehot,
    fs.bodypart_onehot,
    fs.time,
    fs.startlocation,
    fs.endlocation,
    fs.startpolar,
    fs.endpolar,
    fs.movement,
    fs.team,
    fs.time_delta,
    fs.space_delta,
    fs.goalscore,
]

KEY_COLUMNS = ["game_id", "action_id", "provider", "team_id", "player_id"]
GAMES_PER_ROWGROUP = 200


def feature_names() -> list[str]:
    return fs.feature_column_names(XFNS, config.VAEP_NB_PREV_ACTIONS)


def _downcast(frame: pd.DataFrame) -> pd.DataFrame:
    """bool stays bool (1 byte, bit-packed in parquet); floats to float32.

    Casting the bool block to float32 would *quadruple* the matrix — measured at
    12.7 GB for the corpus versus 4.0 GB when bools are preserved.
    """
    out = frame.copy()
    for column, dtype in frame.dtypes.items():
        if dtype == np.float64:
            out[column] = frame[column].astype(np.float32)
        elif dtype == np.int64 and column not in ("game_id", "action_id", "player_id",
                                                  "team_id"):
            out[column] = frame[column].astype(np.int32)
    return out


def build_game_features(actions: pd.DataFrame, home_team_id: int) -> pd.DataFrame:
    """Features + labels for one game's actions, in the input's row order.

    `actions` must be a single game in the stored acting-team frame, sorted by
    `action_id` on a clean RangeIndex. Not mutated.
    """
    named = spadl.add_names(actions)

    # Labels first: they are orientation-independent, and the feature path below
    # mutates the frame it is given.
    labels = pd.DataFrame(
        {
            "scores": vaep_labels.scores(named, config.VAEP_LABEL_HORIZON),
            "concedes": vaep_labels.concedes(named, config.VAEP_LABEL_HORIZON),
        }
    )

    fixed = bf.to_fixed_frame(named, home_team_id)
    gamestates = fs.gamestates(fixed.copy(), config.VAEP_NB_PREV_ACTIONS)
    gamestates = fs.play_left_to_right(gamestates, home_team_id)
    features = pd.concat([fn(gamestates) for fn in XFNS], axis=1)

    expected = feature_names()
    if list(features.columns) != expected:
        raise ValueError(
            f"feature schema drift: got {len(features.columns)} columns, "
            f"expected {len(expected)}"
        )

    out = pd.concat(
        [actions[KEY_COLUMNS].reset_index(drop=True), features, labels], axis=1
    )
    return _downcast(out)


def build_provider(provider: str) -> Path:
    """Build one provider's feature parquet. Returns the written path."""
    config.VAEP_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.VAEP_FEATURES_DIR / f"{provider}.parquet"
    games = bf.load_games(provider=provider)
    print(f"{provider}: {len(games):,} games -> {dest}")

    writer: pq.ParquetWriter | None = None
    schema: pa.Schema | None = None
    batch: list[pd.DataFrame] = []
    n_rows = 0
    started = time.perf_counter()
    try:
        for position, (_, meta) in enumerate(games.iterrows(), start=1):
            actions = bf.load_game_actions(int(meta["game_id"]))
            batch.append(build_game_features(actions, int(meta["home_team_id"])))
            if len(batch) >= GAMES_PER_ROWGROUP or position == len(games):
                table = pa.Table.from_pandas(pd.concat(batch, ignore_index=True),
                                             preserve_index=False)
                if writer is None:
                    schema = table.schema
                    writer = pq.ParquetWriter(dest, schema, compression="zstd")
                elif not table.schema.equals(schema):
                    raise ValueError("parquet schema drift between batches")
                writer.write_table(table)
                n_rows += table.num_rows
                batch = []
            if position % 100 == 0 or position == len(games):
                elapsed = time.perf_counter() - started
                print(f"  {position:>5}/{len(games)} games  {n_rows:>10,} rows  "
                      f"{elapsed:6.1f}s", flush=True)
    finally:
        if writer is not None:
            writer.close()
    print(f"{provider}: wrote {n_rows:,} rows, "
          f"{dest.stat().st_size / 1e6:.0f} MB")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["statsbomb", "wyscout"], default=None,
                        help="build only this provider (default: both)")
    args = parser.parse_args()

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    names = feature_names()
    config.VAEP_FEATURE_NAMES_JSON.write_text(json.dumps(names, indent=2))
    print(f"{len(names)} feature columns -> {config.VAEP_FEATURE_NAMES_JSON}")

    providers = [args.provider] if args.provider else ["statsbomb", "wyscout"]
    for provider in providers:
        build_provider(provider)


if __name__ == "__main__":
    main()
