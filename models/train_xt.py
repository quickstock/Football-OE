"""Fit the xT (expected threat) zone surface.

xT is a zone-based Markov chain: each cell's value is the fixed point of
(shoot x score-probability) + (move x destination value), solved iteratively.
It is the interpretable half of Layer 1 and an independent cross-check on VAEP.

Two things about this module are non-obvious and load-bearing:

1. **It consumes the stored acting-team frame directly.** `socceraction.xthreat`
   bins `start_x`/`end_x` with no team logic of its own, so every action must
   already sit in the attacking frame of the team performing it — which is
   exactly how `spadl_actions.parquet` is persisted. No transform here.
2. **`ExpectedThreat.interpolator()` is dead** in this environment:
   `scipy.interpolate.interp2d` was removed in SciPy 1.14 and raises
   `NotImplementedError` when called. We always pass `use_interpolation=False`
   and own our resampling in `resample_grid`.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import socceraction
import socceraction.xthreat as xthreat  # noqa: E402

from data import config  # noqa: E402
from models import backbone_frames as bf  # noqa: E402

FIT_COLUMNS = [
    "game_id", "team_id", "start_x", "start_y", "end_x", "end_y",
    "type_id", "result_id", "type_name", "result_name",
    # Needed to restrict the fit to config.BACKBONE_TRAIN_POOL.
    "season_name",
]


def _cell_centres(l: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Pitch coordinates of grid cell centres, both ascending."""
    xs = (np.arange(l) + 0.5) * bf.FIELD_LENGTH / l
    ys = (np.arange(w) + 0.5) * bf.FIELD_WIDTH / w
    return ys, xs


def resample_grid(grid: np.ndarray, l_to: int, w_to: int) -> np.ndarray:
    """Resample a `(w, l)` xT grid onto a `(w_to, l_to)` grid by bilinear interpolation.

    Row 0 of both input and output is the **highest** y band, matching
    socceraction's layout (`_get_flat_indexes` maps grid row to `(w - 1) - yj`).
    The interpolator wants ascending y, so rows are flipped in and flipped
    back out. Those flips are provably a no-op on their own — cell centres
    are reflection-symmetric about the pitch midline, so flip-interp-flip is
    identical to interpolating directly against descending y — so they don't
    protect orientation by themselves; they exist to state intent. What
    actually protects orientation is that removing exactly one of the two
    flips fails `test_resample_grid_is_identity_at_the_same_resolution` and
    `test_resample_grid_preserves_a_linear_y_ramp`.

    `bounds_error=True`: every target cell centre used in this project sits
    strictly inside the source grid's hull, so this never fires today: a
    future call with a coarser target that falls outside it should fail
    loudly rather than silently extrapolate (silent extrapolation can go
    negative, which would turn `np.log()` in `karun_comparison` into NaN
    instead of a visible error).
    """
    w_from, l_from = grid.shape
    ys, xs = _cell_centres(l_from, w_from)
    interp = RegularGridInterpolator(
        (ys, xs), grid[::-1, :], bounds_error=True, method="linear"
    )
    ys_to, xs_to = _cell_centres(l_to, w_to)
    yy, xx = np.meshgrid(ys_to, xs_to, indexing="ij")
    out = interp(np.stack([yy.ravel(), xx.ravel()], axis=-1)).reshape(w_to, l_to)
    return out[::-1, :]


def load_xt_model(path: Path | None = None) -> xthreat.ExpectedThreat:
    """Rebuild a fitted `ExpectedThreat` from our JSON artifact.

    `rate()` only reads `self.xT`, `self.l` and `self.w`, so restoring the grid
    is enough — we do not need socceraction's own `load_model`, whose format
    carries no metadata.
    """
    payload = json.loads((path or config.XT_GRID_JSON).read_text())
    model = xthreat.ExpectedThreat(l=payload["l"], w=payload["w"])
    model.xT = np.array(payload["grid"], dtype=float)
    return model


def load_backbone_actions() -> pd.DataFrame:
    """Actions the xT surface is FITTED on: Big-5 club football, 2015/16 only.

    Narrower than the corpus on purpose. The tournament and Indian Super League
    matches in config.STATSBOMB_TARGETS are scored by this surface but never
    seen by it -- see config.BACKBONE_TRAIN_POOL for the argument.
    """
    actions = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=FIT_COLUMNS,
        filters=[
            ("provider", "==", config.BACKBONE_TRAIN_PROVIDER),
            ("competition_name", "in", list(config.BACKBONE_TRAIN_COMPETITIONS)),
        ],
    )
    # The pool is one season, but competition_name alone would also admit a
    # second season of the same league if one were ever added to the corpus.
    seasons = {t.season_name for t in config.BACKBONE_TRAIN_POOL}
    actions = actions[actions["season_name"].isin(seasons)]
    if actions.empty:
        raise ValueError("backbone train pool selected no actions -- check config")
    print(f"loaded {len(actions):,} actions / {actions.game_id.nunique():,} games "
          f"(fitted pool: {', '.join(config.BACKBONE_TRAIN_COMPETITIONS)} "
          f"{'/'.join(sorted(seasons))})")
    return actions


def assert_acting_frame(actions: pd.DataFrame, provider: str | None = None) -> str:
    """Confirm `actions` sits in the acting-team frame; raise otherwise.

    Scans the first 20 games in parquet row order, each paired with *its own*
    home_team_id (not `actions`' first row in parquet file order paired with
    some other game's home team — that mismatch is Fix Round 1 finding C1: it made
    `detect_frame` compare shots against the wrong team unconditionally,
    always returning `"unknown"` and leaving the guard below dead code).

    About 1,462/1,551 StatsBomb games clear `detect_frame`'s >=5-shots-per-side
    bar; the earliest games by game_id are not guaranteed to, so this scans
    forward until a confident verdict or 20 games are exhausted. Anything that
    is not `ACTING_FRAME` — including a persistent `UNKNOWN_FRAME` — is
    rejected, not just `FIXED_FRAME`, so a scan that never reaches a
    confident verdict fails loudly instead of silently passing.
    """
    if provider is None:
        provider = config.BACKBONE_TRAIN_PROVIDER
    games = bf.load_games(provider=provider)
    home_by_game = dict(zip(games["game_id"], games["home_team_id"]))
    frame = bf.UNKNOWN_FRAME
    for gid in actions["game_id"].drop_duplicates().head(20):
        sample = actions[actions["game_id"] == gid].reset_index(drop=True)
        frame = bf.detect_frame(sample, int(home_by_game[int(gid)]))
        if frame != bf.UNKNOWN_FRAME:
            break
    print(f"input frame detected as: {frame} (xT requires '{bf.ACTING_FRAME}')")
    if frame != bf.ACTING_FRAME:
        raise ValueError(
            f"xT needs the acting-team frame; detected {frame!r}. "
            "Pass stored parquet actions, not to_fixed_frame() output."
        )
    return frame


def fit_grid(actions: pd.DataFrame) -> xthreat.ExpectedThreat:
    model = xthreat.ExpectedThreat(l=config.XT_GRID_L, w=config.XT_GRID_W)
    model.fit(actions)
    return model


def grid_diagnostics(grid: np.ndarray) -> dict:
    colmeans = grid.mean(axis=0)
    steps = np.diff(colmeans)
    centre = float(grid[[config.XT_GRID_W // 2 - 1, config.XT_GRID_W // 2], :].mean())
    wide = float(grid[[0, config.XT_GRID_W - 1], :].mean())
    return {
        "column_means": [float(v) for v in colmeans],
        "monotone_increasing_in_x": bool((steps > 0).all()),
        "n_negative_steps": int((steps <= 0).sum()),
        "spearman_colmean_vs_x": float(
            spearmanr(colmeans, np.arange(len(colmeans))).statistic
        ),
        "centre_lane_mean": centre,
        "wide_lane_mean": wide,
        "centre_over_wide_ratio": centre / wide,
        "min": float(grid.min()),
        "max": float(grid.max()),
        "mean": float(grid.mean()),
        "argmax_x_band": int(np.argmax(grid.max(axis=0))),
    }


def karun_comparison(grid: np.ndarray) -> dict | None:
    """Correlate our surface against Karun Singh's public reference grid.

    Only the shape is comparable: the level differs because the grids were fitted
    on different corpora and his carries a higher floor.
    """
    if not config.KARUN_XT_JSON.exists():
        print(f"skipping Karun cross-check: {config.KARUN_XT_JSON} absent "
              f"(run python data/fetch_reference.py)")
        return None
    karun = np.array(json.loads(config.KARUN_XT_JSON.read_text()), dtype=float)
    w_to, l_to = karun.shape
    ours = resample_grid(grid, l_to=l_to, w_to=w_to)
    a, b = ours.ravel(), karun.ravel()
    return {
        "reference_shape": [w_to, l_to],
        "pearson": float(pearsonr(a, b).statistic),
        "spearman": float(spearmanr(a, b).statistic),
        "pearson_log": float(pearsonr(np.log(a), np.log(b)).statistic),
        "level_ratio_ours_over_reference": float(a.mean() / b.mean()),
    }


def save_grid(model: xthreat.ExpectedThreat, actions: pd.DataFrame) -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "l": model.l,
        "w": model.w,
        "grid": [[float(v) for v in row] for row in model.xT],
        "n_actions": int(len(actions)),
        "n_games": int(actions.game_id.nunique()),
        "n_move_actions": int(len(xthreat.get_move_actions(actions))),
        "n_successful_move_actions": int(len(xthreat.get_successful_move_actions(actions))),
        "provider": config.BACKBONE_TRAIN_PROVIDER,
        "competitions": sorted(
            bf.load_games(provider=config.BACKBONE_TRAIN_PROVIDER)[
                "competition_name"
            ].unique().tolist()
        ),
        "socceraction_version": socceraction.__version__,
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    config.XT_GRID_JSON.write_text(json.dumps(payload, indent=2))
    print(f"wrote {config.XT_GRID_JSON}")


def save_heatmap(grid: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 7))
    image = ax.imshow(
        grid, cmap="magma", aspect="auto",
        extent=[0, bf.FIELD_LENGTH, 0, bf.FIELD_WIDTH],
    )
    for (row, col), value in np.ndenumerate(grid):
        ax.text(
            (col + 0.5) * bf.FIELD_LENGTH / grid.shape[1],
            (grid.shape[0] - row - 0.5) * bf.FIELD_WIDTH / grid.shape[0],
            f"{value:.3f}", ha="center", va="center", fontsize=6,
            color="white" if value < grid.max() * 0.6 else "black",
        )
    ax.set_title(
        f"xT surface, {grid.shape[1]}x{grid.shape[0]} — StatsBomb Big-5 2015/16\n"
        "attacking direction: left to right"
    )
    ax.set_xlabel("pitch length (m)")
    ax.set_ylabel("pitch width (m)")
    fig.colorbar(image, ax=ax, label="xT")
    fig.tight_layout()
    fig.savefig(config.XT_GRID_PNG, dpi=150)
    plt.close(fig)
    print(f"wrote {config.XT_GRID_PNG}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true", help="skip the heatmap PNG")
    args = parser.parse_args()

    actions = load_backbone_actions()
    assert_acting_frame(actions)

    model = fit_grid(actions)
    diagnostics = grid_diagnostics(model.xT)
    print(f"monotone in x: {diagnostics['monotone_increasing_in_x']} "
          f"| centre/wide {diagnostics['centre_over_wide_ratio']:.2f}x "
          f"| min {diagnostics['min']:.5f} max {diagnostics['max']:.5f}")

    reference = karun_comparison(model.xT)
    if reference is not None:
        print(f"vs Karun: pearson {reference['pearson']:.4f} "
              f"spearman {reference['spearman']:.4f} "
              f"level ratio {reference['level_ratio_ours_over_reference']:.3f}")

    save_grid(model, actions)
    config.XT_METRICS_JSON.write_text(
        json.dumps({"grid": diagnostics, "karun_reference": reference}, indent=2)
    )
    print(f"wrote {config.XT_METRICS_JSON}")
    if not args.no_plot:
        save_heatmap(model.xT)


if __name__ == "__main__":
    main()
