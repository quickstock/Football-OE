"""Score every action in the corpus with both backbone models.

VAEP predictions come from the persisted feature matrix rather than a recompute,
so the scoring path cannot drift from the training path. xT is rated separately
because it needs the *stored acting-team frame*, not the fixed frame the VAEP
features were built in - the two models genuinely disagree about coordinates and
`models/backbone_frames.py` documents why.

`vaep.formula.value` is applied per game on a clean RangeIndex: it uses
positional `shift` operations, so a multi-game frame would carry each game's last
game state into the next one's first action.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import socceraction.vaep.formula as formula  # noqa: E402

from data import config  # noqa: E402
from models import backbone_frames as bf  # noqa: E402
from models import train_xt  # noqa: E402
from models.build_vaep_features import feature_names  # noqa: E402

OUTPUT_COLUMNS = [
    "game_id", "action_id", "provider", "competition_name", "season_name",
    "team_id", "player_id", "period_id", "time_seconds", "type_name", "result_name",
    "p_scores", "p_concedes", "offensive_value", "defensive_value", "vaep_value",
    "xt_value",
]
PREDICT_CHUNK_GAMES = 100


def _predict_provider_probabilities(provider: str) -> pd.DataFrame:
    """P(score)/P(concede) for every action of one provider, keyed for joining."""
    names = feature_names()
    path = config.VAEP_FEATURES_DIR / f"{provider}.parquet"
    scores_model = lgb.Booster(model_file=str(config.VAEP_SCORES_MODEL))
    concedes_model = lgb.Booster(model_file=str(config.VAEP_CONCEDES_MODEL))

    parquet = pq.ParquetFile(path)
    frames = []
    # 100k rows x 568 float32 is a ~227 MB dense spike per batch; 250k would be
    # 568 MB, which is a lot of headroom to burn on an 18 GB machine for nothing.
    for batch_number, batch in enumerate(
        parquet.iter_batches(batch_size=100_000, columns=["game_id", "action_id"] + names),
        start=1,
    ):
        chunk = batch.to_pandas()
        matrix = chunk[names].to_numpy(dtype=np.float32)
        frames.append(
            pd.DataFrame(
                {
                    "game_id": chunk["game_id"].to_numpy(),
                    "action_id": chunk["action_id"].to_numpy(),
                    "p_scores": scores_model.predict(matrix),
                    "p_concedes": concedes_model.predict(matrix),
                }
            )
        )
        print(f"  {provider}: predicted batch {batch_number} "
              f"({sum(len(f) for f in frames):,} rows)", flush=True)
        del chunk, matrix
    return pd.concat(frames, ignore_index=True)


def score_provider(provider: str, writer_state: dict) -> int:
    xt_model = train_xt.load_xt_model()
    probabilities = _predict_provider_probabilities(provider)
    probabilities = probabilities.set_index(["game_id", "action_id"])

    games = bf.load_games(provider=provider)
    written = 0
    batch: list[pd.DataFrame] = []
    started = time.perf_counter()

    for position, (_, meta) in enumerate(games.iterrows(), start=1):
        game_id = int(meta["game_id"])
        actions = bf.load_game_actions(game_id)
        keys = pd.MultiIndex.from_arrays(
            [actions["game_id"], actions["action_id"]]
        )
        probs = probabilities.reindex(keys)
        if probs["p_scores"].isna().any():
            raise ValueError(f"game {game_id}: missing feature rows for some actions")

        # xT uses the stored acting-team frame, as loaded. No transform.
        xt_value = xt_model.rate(actions, use_interpolation=False)

        p_scores = pd.Series(probs["p_scores"].to_numpy(), index=actions.index)
        p_concedes = pd.Series(probs["p_concedes"].to_numpy(), index=actions.index)
        vaep = formula.value(actions, p_scores, p_concedes)

        out = actions[
            ["game_id", "action_id", "provider", "competition_name", "season_name",
             "team_id", "player_id", "period_id", "time_seconds", "type_name",
             "result_name"]
        ].copy()
        out["p_scores"] = p_scores.astype(np.float32)
        out["p_concedes"] = p_concedes.astype(np.float32)
        out["offensive_value"] = vaep["offensive_value"].to_numpy(np.float32)
        out["defensive_value"] = vaep["defensive_value"].to_numpy(np.float32)
        out["vaep_value"] = vaep["vaep_value"].to_numpy(np.float32)
        out["xt_value"] = xt_value.astype(np.float32)
        batch.append(out[OUTPUT_COLUMNS])

        if len(batch) >= PREDICT_CHUNK_GAMES or position == len(games):
            table = pa.Table.from_pandas(pd.concat(batch, ignore_index=True),
                                         preserve_index=False)
            if writer_state["writer"] is None:
                writer_state["schema"] = table.schema
                writer_state["writer"] = pq.ParquetWriter(
                    config.ACTION_VALUES_PARQUET, table.schema, compression="zstd"
                )
            table = table.cast(writer_state["schema"])
            writer_state["writer"].write_table(table)
            written += table.num_rows
            batch = []
        if position % 200 == 0 or position == len(games):
            print(f"  {provider}: {position}/{len(games)} games, {written:,} rows, "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["statsbomb", "wyscout"], default=None)
    args = parser.parse_args()

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    providers = [args.provider] if args.provider else ["statsbomb", "wyscout"]
    writer_state: dict = {"writer": None, "schema": None}
    total = 0
    try:
        for provider in providers:
            total += score_provider(provider, writer_state)
    finally:
        if writer_state["writer"] is not None:
            writer_state["writer"].close()
    print(f"wrote {total:,} rows to {config.ACTION_VALUES_PARQUET} "
          f"({config.ACTION_VALUES_PARQUET.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
