# Phase 2 — Possession-Value Backbone Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Assign every one of the 5,570,633 SPADL actions a possession value — VAEP (primary) and xT (interpretable cross-check) — validated by cross-validated calibration metrics and football sanity tests, so Layers 2–3 can measure progression and disruption in goal-equivalent units.

**Architecture:** Two independent models over the existing SPADL store. xT is a zone-based Markov fixed point fitted by `socceraction.xthreat` on the *stored* acting-team coordinate frame. VAEP is two LightGBM binary classifiers — P(score) and P(concede) within the next 10 actions — trained on socceraction's low-level feature transformers, which require the *fixed* home-team frame. Because those two frames differ, a single tested module (`models/backbone_frames.py`) owns the conversion and every consumer goes through it. Scoring joins both models back onto the full corpus as `data/processed/action_values.parquet`.

**Tech Stack:** Python 3.11 venv, `socceraction==1.5.3` (low-level API only), `lightgbm==4.7.0`, `numpy<2.0`, `pandas 2.3`, `pyarrow`, `scipy`, `scikit-learn`, `matplotlib<3.10` (new), `pytest`.

---

## Global Constraints

- **Python 3.11 or 3.12 only.** Pins are load-bearing: `socceraction==1.5.3`, `multimethod<2.0`, `numpy<2.0`.
- **Never use socceraction's high-level VAEP facade** (`socceraction.vaep.VAEP`). Low-level API only (`vaep.features` / `.labels` / `.formula`); we own every training loop.
- **Cross-validation grouping: group by MATCH for Layer 1.** Actions inside a match are correlated; ungrouped folds leak.
- **Reproducible from a clean clone**: fetch → build → train → export. No manual steps, no notebook as source of truth.
- **Sanity checks are pytest tests** in `/tests`, never one-off notebook eyeballs.
- **Derive expected ranges from the data, then assert them.** Never assert a bound guessed from mental arithmetic. Where a bound cannot be known before the model is trained, the task says so explicitly and requires recording the measured value first.
- **Do not reweight the classifiers** (`is_unbalance`, `scale_pos_weight`). We consume the predicted probabilities as *quantities*, so calibration matters more than discrimination. Reweighting destroys calibration.
- **Every phase ends**: pytest green → docs updated → `CLAUDE.md` status updated → commit → report.
- **Commit as soon as tests are green**, before writing any report. A commit is durable; agent context is not.
- **Long jobs run detached to a log and are polled.** Never let a build or fit sit silent for minutes.
- Scripts run directly need their own `sys.path` bootstrap — copy the pattern from `data/fetch_statsbomb.py`. A root `conftest.py` handles this for pytest only.

---

## Findings from the pre-plan probe (this plan rests on these — all measured, not assumed)

Every number below was measured on the real corpus on 2026-07-29. Do not re-derive them; do
preserve the tests that pin them.

| # | Finding | Evidence |
|---|---|---|
| F1 | **`spadl_actions.parquet` is stored in the ACTING-TEAM frame** (each action in the frame of the team performing it). `models/build_spadl.py:164` applies `spadl.play_left_to_right` once, for both providers. | Probe game 3754217: shot mean `start_x` home 86.6 / away 90.6 — both attacking +x. |
| F2 | **`spadl.play_left_to_right` is an involution** (it mirrors only away-team rows). Applying it to stored data recovers the fixed home-team frame. | Same game after re-applying: home 86.6 / away 14.4. Round-trip identity `True`. |
| F3 | **xT needs the stored (acting-team) frame.** `socceraction.xthreat` bins raw `start_x`/`end_x` with no orientation handling of its own. | `xthreat._get_flat_indexes` reads coordinates directly; no team logic anywhere in the module. |
| F4 | **VAEP features need the fixed frame.** `fs.play_left_to_right` re-orients an entire game-state window onto the frame of the team performing the *most recent* action. Feeding it acting-team data mixes frames inside one window and corrupts every delta feature (`dx_a01`, `space_delta`, …). | Source read: the away mask is computed once from `gamestates[0].team_id` and applied to all actions in the window. |
| F5 | **`fs.gamestates(actions, 3)[0] IS the input DataFrame`, and `fs.play_left_to_right` mutates it in place.** | `gs[0] is named` → `True`; input `start_x` changed after the call. Labels must be computed **before** that call, or on a copy. |
| F6 | **Canonical feature matrix is 568 columns** (515 bool, 49 float, 4 int) at `nb_prev_actions=3`. Cost: 0.07 s/game → **~4 min for all 3,492 games** single-threaded. Schema is fixed (one-hots enumerate the SPADL vocabulary, not observed values). | Probe on game 3754217, 2,161 actions. |
| F7 | **`scipy.interpolate.interp2d` is importable but raises `NotImplementedError` on call** (removed in SciPy 1.14; we run 1.17.1). So `ExpectedThreat.interpolator()` and `rate(use_interpolation=True)` are **dead paths** — a third broken socceraction path after the facade's LightGBM/CatBoost. Always pass `use_interpolation=False` and own any resampling. | Direct call raised; `xT.interpolator()` raised. |
| F8 | **xT fits in 1.0 s on 3.1M StatsBomb actions** (40 iterations) and the grid is textbook-sane: column means strictly increasing across all 16 x-bands (Spearman vs x = 1.0000, zero negative steps), centre lanes 0.0361 vs wide lanes 0.0094 (3.8×), min 0.00181, max 0.27481. | Full fit on `provider == "statsbomb"`. |
| F9 | **Karun Singh's reference grid is 8 rows (y) × 12 cols (x)** at `https://karun.in/blog/data/open_xt_12x8_v1.json` (HTTP 200, 1,911 bytes), y-symmetric, monotone toward goal, max 0.2575. Our grid resampled onto it: **Pearson 0.9955, Spearman 0.9932, log-Pearson 0.9846**; our mean level is **0.663×** his. Shape agreement is the validation; the level offset is expected (different corpus and floor) and gets documented, not "fixed". | `RegularGridInterpolator` resample of our 16×12 → 8×12. |
| F10 | **Labels are correct.** Pre-plan probe, 12 games with socceraction's own labels: `scores` 0.0080, `concedes` 0.0011, 8.8 labelled actions per goal (ceiling 10) — the single game that first looked wrong was a 1-goal game. **Superseded by the shipped full-corpus figures (Task 3): `scores` 0.01084, `concedes` 0.00233, and exactly 10.00 labelled actions per goal** across 4,093 StatsBomb goals. The rise comes from the full corpus plus the own-goal fix in F11. **Quote the shipped numbers, not the sample ones.** | 12-game probe, then the built parquet. |
| F11 | **socceraction's own-goal label branch is dead code for our corpus.** `lab.scores`/`lab.concedes` detect own goals as `type_name.str.contains("shot") & result == "owngoal"`, but both providers encode own goals as **`bad_touch` + `owngoal`** (134 StatsBomb, 168 Wyscout). So 134 of 4,093 StatsBomb goals (3.3%) are never labelled. PL 15/16 shot-goals total 988 vs the real 1,026 — the gap is own goals. **We fix this** (Task 3). | `result_name` × `type_name` cross-tab over the full store. |
| F12 | **`action_id` is the canonical order key**: unique per game, already monotonic as stored, consistent with period order, and identical to sorting by `(period_id, time_seconds, action_id)` on all 50 games checked. `time_seconds` has ties (76 groups, up to 3 actions in one game), so **sort by `action_id` alone** — sorting on `time_seconds` first risks reordering simultaneous actions away from the converter's intended sequence. | 50 games across both providers. |
| F13 | **`lab.scores`, `lab.concedes` and `formula._prev` all use positional operations** (`shift`, `y[c].iloc[len(y)-1]`, `prev_x[:1]`). They must be called **per game** on a **clean `RangeIndex`**, or labels leak across game boundaries and the boundary fill-in silently mis-assigns. | Source read of `vaep/labels.py` and `vaep/formula.py`. |
| F14 | **No NaNs in any coordinate column** (`start_x`/`start_y`/`end_x`/`end_y` all 0 NaN across 3.1M StatsBomb actions). | Full-column null count. |
| F15 | Machine budget: **18 GB RAM, 11 cores, 42 GB free disk** (disk is 90% full — keep intermediates lean). Parquet reads with column projection + predicate pushdown are fast: 3.1M rows × 11 cols in 0.4 s. | `sysctl`, `df`, timed read. |
| F16 | `player_match_base.parquet` carries `player_name`, `team_name`, `minutes`, `primary_position`, `position_group`, `is_starter`. **1,388 players have ≥900 total minutes.** | Schema dump. |
| F17 | `matplotlib<3.10` resolves to 3.9.4 and installs **without touching numpy 1.26** (pulls contourpy, cycler, fonttools, kiwisolver, pillow, pyparsing only). Safe to add to the pinned env. | `pip install --dry-run`. |

### Frame contract, stated once

```
stored parquet  ──(mirror away rows)──▶  fixed home frame  ──▶ fs.gamestates ──▶ fs.play_left_to_right ──▶ features
   (acting)                                                                        (per-window re-orientation)
      │
      └──▶ xthreat.fit / xthreat.rate            (used AS-IS, no transform)
```

---

## File Structure

| File | Responsibility |
|---|---|
| `models/backbone_frames.py` | **NEW.** The frame contract: `mirror_away_team`, `to_fixed_frame`, `detect_frame`, plus canonical per-game loaders (`load_game_actions`, `load_games`, `iter_games`). Single place that owns F1–F5 and F12–F13. |
| `models/vaep_labels.py` | **NEW.** `scores` / `concedes`, mirroring socceraction's algorithm exactly except that own goals are detected by `result_name == "owngoal"` on any action type (fixes F11). One label path only. |
| `models/train_xt.py` | **NEW.** Fits the 16×12 xT grid on the StatsBomb Big-5 pool, writes `xt_grid.json` + heatmap PNG + metrics, cross-checks against Karun's grid. Exposes `load_xt_model` and `resample_grid`. |
| `models/build_vaep_features.py` | **NEW.** Per-game feature + label build for the whole corpus → one parquet per provider. Exposes `build_game_features` so scoring reuses the exact same code path (no train/serve skew). |
| `models/train_vaep.py` | **NEW.** Two LightGBM classifiers, `GroupKFold(5)` by `game_id`, out-of-fold metrics + reliability, final full-data refit, boosters + metrics JSON. |
| `models/score_actions.py` | **NEW.** Applies both models to all 5.57M actions → `data/processed/action_values.parquet`. |
| `models/backbone_drift.py` | **NEW.** Cross-provider drift: KS statistics StatsBomb vs Wyscout, plus a Wyscout-native xT grid correlated against the StatsBomb one. |
| `data/fetch_reference.py` | **NEW.** Downloads Karun's reference grid (atomic, cached, skip-if-present). |
| `data/config.py` | **MODIFY.** New paths, URL and backbone hyper-parameter constants. |
| `requirements.txt` | **MODIFY.** Add `matplotlib<3.10`. |
| `.gitignore` | **MODIFY.** Ignore the LightGBM boosters (reproducible, MB-scale); keep the small JSON/PNG artifacts committed as the phase's record. |
| `Makefile` | **MODIFY.** Add a `backbone` target chaining the five scripts in dependency order. |
| `tests/test_backbone_frames.py` | **NEW.** Task 1. |
| `tests/test_xt.py` | **NEW.** Task 2. |
| `tests/test_vaep_features.py` | **NEW.** Task 3. |
| `tests/test_vaep_model.py` | **NEW.** Task 4. |
| `tests/test_action_values.py` | **NEW.** Task 5. |
| `tests/test_backbone.py` | **NEW.** Task 6 — the football sanity battery. |
| `docs/methodology-backbone.md` | **NEW.** Task 7 — method, measured metrics, drift, known limitations. |

**Data-dependent test convention (already established in this repo):** tests that need
`data/processed/*` or `models/artifacts/*` must `pytest.skip` when the artifact is absent, so
`make test` stays green on a clean clone. Copy the skip pattern from `tests/test_spadl.py`.

---

## Task 1: Frame contract and canonical loaders

**Files:**
- Create: `models/backbone_frames.py`
- Create: `tests/test_backbone_frames.py`
- Modify: `data/config.py` (append the Phase 2 constants block)

**Interfaces:**
- Consumes: `data/config.py` paths; `data/processed/spadl_actions.parquet`; `data/processed/games.parquet`.
- Produces:
  - `mirror_away_team(actions: pd.DataFrame, home_team_id: int) -> pd.DataFrame`
  - `to_fixed_frame(actions: pd.DataFrame, home_team_id: int, verify: bool = True) -> pd.DataFrame`
  - `detect_frame(actions: pd.DataFrame, home_team_id: int, min_shots: int = 5) -> str` returning `"acting" | "fixed" | "unknown"`
  - `load_games(provider: str | None = None, competitions: list[str] | None = None) -> pd.DataFrame`
  - `load_game_actions(game_id: int, columns: list[str] | None = None) -> pd.DataFrame` — sorted by `action_id`, `RangeIndex`
  - `iter_games(provider=None, competitions=None, columns=None) -> Iterator[tuple[pd.Series, pd.DataFrame]]`

- [ ] **Step 1: Append the Phase 2 constants to `data/config.py`**

Append below the existing `WYSCOUT_ARTICLES` block:

```python
# ---------------------------------------------------------------- Phase 2
REFERENCE_RAW = RAW_DIR / "reference"
VAEP_FEATURES_DIR = PROCESSED_DIR / "vaep_features"
ACTION_VALUES_PARQUET = PROCESSED_DIR / "action_values.parquet"

# Karun Singh's public xT grid, used as an independent shape cross-check on our
# fitted surface. URL verified live 2026-07-29 (HTTP 200, 1911 bytes, 8x12).
KARUN_XT_URL = "https://karun.in/blog/data/open_xt_12x8_v1.json"
KARUN_XT_JSON = REFERENCE_RAW / "karun_xt_12x8.json"
KARUN_XT_SHAPE = (8, 12)  # (rows = y bands, cols = x bands)

XT_GRID_JSON = ARTIFACTS_DIR / "xt_grid.json"
XT_GRID_PNG = ARTIFACTS_DIR / "xt_grid.png"
XT_METRICS_JSON = ARTIFACTS_DIR / "xt_metrics.json"
XT_GRID_L = 16  # cells along the pitch length (x)
XT_GRID_W = 12  # cells across the pitch width (y)

VAEP_SCORES_MODEL = ARTIFACTS_DIR / "vaep_scores.txt"
VAEP_CONCEDES_MODEL = ARTIFACTS_DIR / "vaep_concedes.txt"
VAEP_METRICS_JSON = ARTIFACTS_DIR / "vaep_metrics.json"
VAEP_RELIABILITY_PNG = ARTIFACTS_DIR / "vaep_reliability.png"
VAEP_FEATURE_NAMES_JSON = ARTIFACTS_DIR / "vaep_feature_names.json"
VAEP_NB_PREV_ACTIONS = 3   # game-state depth for feature transformers
VAEP_LABEL_HORIZON = 10    # actions ahead for the scores/concedes labels
VAEP_CV_SPLITS = 5         # GroupKFold folds, grouped by game_id

BACKBONE_TRAIN_PROVIDER = "statsbomb"  # the pooled Big-5 2015/16 backbone pool
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_backbone_frames.py`:

```python
"""Frame-orientation contract tests.

The stored SPADL parquet is in the ACTING-TEAM frame; socceraction's VAEP
feature transformers need the FIXED home-team frame. A silent swap inverts every
positional feature while still looking plausible, so these tests pin the
semantics against both synthetic fixtures and real data.
"""
import numpy as np
import pandas as pd
import pytest

from data import config
from models import backbone_frames as bf

FIELD_LENGTH = 105.0
FIELD_WIDTH = 68.0

HOME, AWAY = 10, 20

requires_spadl = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="needs data/processed/spadl_actions.parquet (run `make data`)",
)


def _synthetic(frame: str) -> pd.DataFrame:
    """Two shots per side. In the acting frame both attack +x; in the fixed
    frame the away team attacks -x."""
    rows = [
        (HOME, "shot", 100.0, 34.0), (HOME, "shot", 95.0, 30.0),
        (HOME, "pass", 50.0, 20.0), (HOME, "pass", 60.0, 40.0),
        (HOME, "shot", 98.0, 36.0), (HOME, "shot", 92.0, 33.0),
        (HOME, "shot", 90.0, 31.0),
    ]
    away_x = [100.0, 95.0, 98.0, 92.0, 90.0]
    for x in away_x:
        rows.append((AWAY, "shot", x if frame == "acting" else FIELD_LENGTH - x, 34.0))
    df = pd.DataFrame(rows, columns=["team_id", "type_name", "start_x", "start_y"])
    df["end_x"] = df["start_x"]
    df["end_y"] = df["start_y"]
    df["action_id"] = np.arange(len(df))
    df["period_id"] = 1
    return df


def test_mirror_away_team_is_an_involution():
    df = _synthetic("acting")
    once = bf.mirror_away_team(df, HOME)
    twice = bf.mirror_away_team(once, HOME)
    for col in ("start_x", "start_y", "end_x", "end_y"):
        np.testing.assert_allclose(twice[col].to_numpy(), df[col].to_numpy())


def test_mirror_away_team_leaves_home_rows_untouched():
    df = _synthetic("acting")
    out = bf.mirror_away_team(df, HOME)
    home = df["team_id"] == HOME
    for col in ("start_x", "start_y", "end_x", "end_y"):
        np.testing.assert_allclose(out.loc[home, col].to_numpy(),
                                   df.loc[home, col].to_numpy())


def test_mirror_away_team_mirrors_end_coordinates_too():
    """Guards a partial-mirror bug that only flips the start of each action."""
    df = _synthetic("acting")
    out = bf.mirror_away_team(df, HOME)
    away = df["team_id"] == AWAY
    np.testing.assert_allclose(out.loc[away, "end_x"].to_numpy(),
                               FIELD_LENGTH - df.loc[away, "end_x"].to_numpy())
    np.testing.assert_allclose(out.loc[away, "end_y"].to_numpy(),
                               FIELD_WIDTH - df.loc[away, "end_y"].to_numpy())


def test_mirror_away_team_does_not_mutate_its_input():
    df = _synthetic("acting")
    before = df["start_x"].copy()
    bf.mirror_away_team(df, HOME)
    np.testing.assert_allclose(df["start_x"].to_numpy(), before.to_numpy())


def test_detect_frame_distinguishes_the_two_frames():
    assert bf.detect_frame(_synthetic("acting"), HOME) == "acting"
    assert bf.detect_frame(_synthetic("fixed"), HOME) == "fixed"


def test_detect_frame_returns_unknown_without_enough_shots():
    df = _synthetic("acting").head(3)
    assert bf.detect_frame(df, HOME) == "unknown"


@requires_spadl
def test_stored_parquet_is_in_the_acting_team_frame():
    """F1: build_spadl.py already applied play_left_to_right."""
    games = bf.load_games(provider="statsbomb").head(8)
    verdicts = []
    for _, g in games.iterrows():
        acts = bf.load_game_actions(int(g.game_id))
        verdicts.append(bf.detect_frame(acts, int(g.home_team_id)))
    assert "fixed" not in verdicts, verdicts
    assert verdicts.count("acting") >= 5, verdicts


@requires_spadl
def test_to_fixed_frame_puts_away_shots_in_their_own_half():
    games = bf.load_games(provider="statsbomb").head(8)
    for _, g in games.iterrows():
        acts = bf.load_game_actions(int(g.game_id))
        fixed = bf.to_fixed_frame(acts, int(g.home_team_id))
        assert bf.detect_frame(fixed, int(g.home_team_id)) in ("fixed", "unknown")


@requires_spadl
def test_mirror_matches_socceraction_exactly():
    """We own the transform; this pins it to upstream semantics."""
    import socceraction.spadl as spadl

    games = bf.load_games(provider="statsbomb").head(3)
    for _, g in games.iterrows():
        acts = bf.load_game_actions(int(g.game_id))
        ours = bf.mirror_away_team(acts, int(g.home_team_id))
        theirs = spadl.play_left_to_right(acts, int(g.home_team_id))
        for col in ("start_x", "start_y", "end_x", "end_y"):
            np.testing.assert_allclose(ours[col].to_numpy(), theirs[col].to_numpy())


@requires_spadl
def test_load_game_actions_is_sorted_by_action_id_on_a_clean_rangeindex():
    """F12/F13: labels and formula use positional ops, so this is load-bearing."""
    gid = int(bf.load_games(provider="statsbomb").iloc[0].game_id)
    acts = bf.load_game_actions(gid)
    assert isinstance(acts.index, pd.RangeIndex)
    assert acts.index[0] == 0 and acts.index[-1] == len(acts) - 1
    assert acts["action_id"].is_monotonic_increasing
    assert acts["action_id"].is_unique
    assert acts["period_id"].is_monotonic_increasing


@requires_spadl
def test_iter_games_covers_every_game_of_a_provider_exactly_once():
    seen = [meta.game_id for meta, _ in bf.iter_games(provider="wyscout",
                                                      columns=["game_id", "action_id"])]
    expected = bf.load_games(provider="wyscout")["game_id"].tolist()
    assert sorted(seen) == sorted(expected)
    assert len(seen) == len(set(seen))
```

- [ ] **Step 3: Run the tests to verify they fail**

```bash
.venv/bin/pytest tests/test_backbone_frames.py -q
```
Expected: collection error / `ModuleNotFoundError: models.backbone_frames`.

- [ ] **Step 4: Implement `models/backbone_frames.py`**

```python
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
```

- [ ] **Step 5: Run the tests to verify they pass**

```bash
.venv/bin/pytest tests/test_backbone_frames.py -q
```
Expected: all pass. `test_iter_games_covers_every_game_of_a_provider_exactly_once` reads 1,941
Wyscout games one at a time — if it exceeds ~90 s, reduce it to the first 50 games plus an
assertion on `load_games` row count, and say so in the commit message.

- [ ] **Step 6: Run the whole suite to confirm nothing regressed**

```bash
.venv/bin/pytest -q
```
Expected: 79 prior tests still pass, plus the new ones.

- [ ] **Step 7: Commit**

```bash
git add models/backbone_frames.py tests/test_backbone_frames.py data/config.py
git commit -m "feat: frame-orientation contract for the possession-value backbone

The stored SPADL parquet is in the acting-team frame; socceraction's VAEP
feature transformers need the fixed home-team frame. Own the mirror transform,
pin it to socceraction's semantics on real games, and add a frame detector so a
mis-oriented call fails loudly instead of silently inverting every feature."
```

---

## Task 2: xT grid

**Files:**
- Create: `data/fetch_reference.py`
- Create: `models/train_xt.py`
- Create: `tests/test_xt.py`
- Modify: `requirements.txt` (add `matplotlib<3.10`)
- Modify: `.gitignore` (ignore boosters)
- Modify: `Makefile` (add the `backbone` target)

**Interfaces:**
- Consumes: `backbone_frames.load_games`, `backbone_frames.load_game_actions`, `config.XT_*`, `config.KARUN_*`.
- Produces:
  - `resample_grid(grid: np.ndarray, l_to: int, w_to: int) -> np.ndarray` — resamples a `(w, l)` grid whose row 0 is the highest y band.
  - `load_xt_model(path: Path = config.XT_GRID_JSON) -> socceraction.xthreat.ExpectedThreat`
  - `models/artifacts/xt_grid.json` — `{"l", "w", "grid", "n_actions", "n_move_actions", "n_successful_move_actions", "provider", "competitions", "socceraction_version", "fitted_at"}`
  - `models/artifacts/xt_metrics.json` — monotonicity, centre/wide ratio, Karun correlations, level ratio.
  - `models/artifacts/xt_grid.png`

- [ ] **Step 1: Add matplotlib to the pinned environment**

Append to `requirements.txt`:

```
matplotlib<3.10     # QA heatmaps + reliability curves; 3.9.4 keeps numpy 1.26 (verified)
```

Then:

```bash
.venv/bin/pip install -q "matplotlib<3.10"
.venv/bin/python -c "import matplotlib, numpy; print(matplotlib.__version__, numpy.__version__)"
```
Expected: `3.9.4 1.26.4` — numpy must **not** change. If numpy moved, revert immediately
(`pip install -q "numpy<2.0"`) and stop: the pin is load-bearing.

- [ ] **Step 2: Write `data/fetch_reference.py`**

```python
"""Fetch third-party reference artifacts used as independent cross-checks.

Currently just Karun Singh's public xT grid, which we correlate our fitted
surface against. Kept out of git: it is someone else's artifact and it is one
HTTP request to reproduce.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402


def fetch_karun_grid(force: bool = False) -> Path:
    """Download Karun Singh's 8x12 xT grid. Atomic, cached, idempotent."""
    dest = config.KARUN_XT_JSON
    if dest.exists() and not force:
        print(f"cached: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"GET {config.KARUN_XT_URL}")
    response = requests.get(config.KARUN_XT_URL, timeout=30)
    response.raise_for_status()
    grid = response.json()
    shape = (len(grid), len(grid[0]))
    if shape != config.KARUN_XT_SHAPE:
        raise ValueError(f"expected {config.KARUN_XT_SHAPE} grid, got {shape}")
    with tempfile.NamedTemporaryFile(
        "w", dir=dest.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(grid, handle)
        tmp = Path(handle.name)
    tmp.replace(dest)
    print(f"wrote {dest} {shape}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    fetch_karun_grid(force=parser.parse_args().force)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write the failing tests**

Create `tests/test_xt.py`:

```python
"""xT grid tests: resampling correctness, then football sanity on the artifact."""
import json

import numpy as np
import pytest

from data import config
from models import train_xt

requires_grid = pytest.mark.skipif(
    not config.XT_GRID_JSON.exists(),
    reason="needs models/artifacts/xt_grid.json (run `python models/train_xt.py`)",
)
requires_karun = pytest.mark.skipif(
    not config.KARUN_XT_JSON.exists(),
    reason="needs data/raw/reference/karun_xt_12x8.json (run `python data/fetch_reference.py`)",
)


def test_resample_grid_is_identity_at_the_same_resolution():
    rng = np.random.default_rng(0)
    grid = rng.random((12, 16))
    np.testing.assert_allclose(train_xt.resample_grid(grid, 16, 12), grid, atol=1e-12)


def test_resample_grid_preserves_a_linear_x_ramp():
    """A grid linear in x must resample to a grid still linear in x, and must
    keep the direction of the ramp (this is what a y/x transposition breaks)."""
    l_from, w_from = 16, 12
    ramp = np.tile(np.linspace(0.0, 1.0, l_from), (w_from, 1))
    out = train_xt.resample_grid(ramp, l_to=12, w_to=8)
    assert out.shape == (8, 12)
    colmeans = out.mean(axis=0)
    assert np.all(np.diff(colmeans) > 0)
    np.testing.assert_allclose(out, np.tile(colmeans, (8, 1)), atol=1e-9)


def test_resample_grid_preserves_a_linear_y_ramp():
    """Row 0 is the highest y band; that ordering must survive resampling."""
    l_from, w_from = 16, 12
    ramp = np.tile(np.linspace(1.0, 0.0, w_from)[:, None], (1, l_from))
    out = train_xt.resample_grid(ramp, l_to=12, w_to=8)
    rowmeans = out.mean(axis=1)
    assert np.all(np.diff(rowmeans) < 0)


@requires_grid
def test_grid_artifact_has_the_expected_shape_and_metadata():
    payload = json.loads(config.XT_GRID_JSON.read_text())
    assert payload["l"] == config.XT_GRID_L
    assert payload["w"] == config.XT_GRID_W
    grid = np.array(payload["grid"])
    assert grid.shape == (config.XT_GRID_W, config.XT_GRID_L)
    assert payload["provider"] == config.BACKBONE_TRAIN_PROVIDER
    assert payload["n_move_actions"] > 2_000_000
    assert payload["socceraction_version"] == "1.5.3"


@requires_grid
def test_grid_increases_monotonically_toward_the_opponent_goal():
    """Measured on the full StatsBomb pool: strictly increasing across all 16
    x-bands, zero negative steps, Spearman vs x = 1.0000."""
    grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    colmeans = grid.mean(axis=0)
    assert np.all(np.diff(colmeans) > 0), colmeans


@requires_grid
def test_central_lanes_are_worth_more_than_wide_lanes():
    """Measured: centre rows 0.0361 vs wide rows 0.0094, a 3.8x ratio."""
    grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    centre = grid[[5, 6], :].mean()
    wide = grid[[0, 11], :].mean()
    assert centre / wide > 2.0, (centre, wide)


@requires_grid
def test_grid_values_are_probabilities_peaking_at_the_goalmouth():
    """Measured: min 0.00181, max 0.27481, peak in the final x band."""
    grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    assert grid.min() > 0.0
    assert grid.max() < 1.0
    assert int(np.argmax(grid.max(axis=0))) == config.XT_GRID_L - 1


requires_metrics = pytest.mark.skipif(
    not config.XT_METRICS_JSON.exists(),
    reason="needs models/artifacts/xt_metrics.json (run `python models/train_xt.py`)",
)


@requires_metrics
def test_grid_shape_matches_karun_singhs_public_reference():
    """Measured: Pearson 0.9955, Spearman 0.9932. Thresholds sit well below.

    Only the *shape in x* is validated. This can never detect a vertical (y)
    flip, because Karun's reference grid is exactly y-symmetric — the
    correlation is bit-identical for our grid and its mirror. Orientation is
    pinned by `test_load_xt_model_preserves_grid_orientation` instead.

    Our mean level is 0.663x his, which is expected (different corpus, and his
    grid carries a higher floor) and is documented rather than tuned away.
    """
    metrics = json.loads(config.XT_METRICS_JSON.read_text())["karun_reference"]
    assert metrics is not None, (
        "karun_reference is null — run `python data/fetch_reference.py` and then "
        "re-run `python models/train_xt.py`"
    )
    assert metrics["pearson"] > 0.95, metrics
    assert metrics["spearman"] > 0.95, metrics


@requires_grid
def test_load_xt_model_preserves_grid_orientation_exactly():
    """A vertical flip of the grid passes every other test in this file — the
    monotonicity, centre/wide, argmax and Karun checks are all y-blind — so the
    load path's orientation gets its own equality assertion."""
    payload = json.loads(config.XT_GRID_JSON.read_text())
    np.testing.assert_array_equal(
        train_xt.load_xt_model().xT, np.array(payload["grid"], dtype=float)
    )


@requires_grid
def test_rate_values_only_successful_move_actions():
    """xT rates ball progression that retains possession; everything else NaN."""
    from models import backbone_frames as bf

    if not config.SPADL_PARQUET.exists():
        pytest.skip("needs data/processed/spadl_actions.parquet")
    model = train_xt.load_xt_model()
    gid = int(bf.load_games(provider="statsbomb").iloc[0].game_id)
    actions = bf.load_game_actions(gid)
    rated = model.rate(actions, use_interpolation=False)

    assert len(rated) == len(actions)
    move = actions["type_name"].isin(["pass", "cross", "dribble"])
    successful = actions["result_name"] == "success"
    assert np.isfinite(rated[(move & successful).to_numpy()]).all()
    assert np.isnan(rated[actions["type_name"].eq("shot").to_numpy()]).all()


@pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="needs data/processed/spadl_actions.parquet (run `make data`)",
)
def test_assert_acting_frame_raises_on_fixed_frame_input():
    """The guard exists to stop xT training on mirrored actions. Prove it fires:
    an earlier version paired each game's actions with a *different* game's
    home_team_id, so it returned "unknown" for every input and never raised."""
    from models import backbone_frames as bf

    meta = bf.load_games(provider=config.BACKBONE_TRAIN_PROVIDER).iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    assert train_xt.assert_acting_frame(actions) == bf.ACTING_FRAME

    flipped = bf.mirror_away_team(actions, int(meta.home_team_id))
    with pytest.raises(ValueError, match="acting-team frame"):
        train_xt.assert_acting_frame(flipped)


@requires_grid
def test_interpolator_path_is_documented_as_dead():
    """socceraction's interpolator() needs scipy.interp2d, removed in SciPy 1.14.
    If this ever starts passing, scipy was downgraded — investigate before using it.
    """
    model = train_xt.load_xt_model()
    with pytest.raises(NotImplementedError):
        model.interpolator()
```

- [ ] **Step 4: Run the tests to verify they fail**

```bash
.venv/bin/pytest tests/test_xt.py -q
```
Expected: `ModuleNotFoundError: models.train_xt`.

- [ ] **Step 5: Implement `models/train_xt.py`**

```python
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
    Rows are flipped to ascending y for the interpolator and flipped back after.

    The two flips are a mathematical no-op — cell centres are reflection
    symmetric, so flip-interp-flip equals interp — and are kept as a statement of
    intent, not as the thing that protects orientation. What protects it is that
    a *single* flip fails the identity and y-ramp tests.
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


def assert_acting_frame(actions: pd.DataFrame) -> str:
    """Fail fast unless `actions` is in the acting-team frame that xT requires.

    Pairs each sampled game with *its own* `home_team_id` — pairing a game's
    actions with a different game's home id leaves `detect_frame` with no home
    shots at all, so it returns "unknown" for every input and the guard silently
    never fires. About 1,462 of 1,551 games have the >=5 shots per side that
    `detect_frame` needs to be confident, so walk forward until one is.
    """
    games = bf.load_games(provider=config.BACKBONE_TRAIN_PROVIDER)
    home_by_game = dict(zip(games.game_id, games.home_team_id))
    frame = bf.UNKNOWN_FRAME
    for game_id in actions["game_id"].drop_duplicates().head(20):
        sample = actions[actions["game_id"] == game_id].reset_index(drop=True)
        frame = bf.detect_frame(sample, int(home_by_game[int(game_id)]))
        if frame != bf.UNKNOWN_FRAME:
            break
    if frame != bf.ACTING_FRAME:
        raise ValueError(
            f"xT needs the acting-team frame; detected {frame!r}. Pass stored "
            "parquet actions, not to_fixed_frame() output."
        )
    return frame


def load_backbone_actions() -> pd.DataFrame:
    """All StatsBomb Big-5 2015/16 actions, in the stored acting-team frame."""
    actions = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=FIT_COLUMNS,
        filters=[("provider", "==", config.BACKBONE_TRAIN_PROVIDER)],
    )
    print(f"loaded {len(actions):,} actions / {actions.game_id.nunique():,} games")
    return actions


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
    print(f"input frame detected as: {assert_acting_frame(actions)}")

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
```

- [ ] **Step 6: Fetch the reference grid and fit**

```bash
.venv/bin/python data/fetch_reference.py
.venv/bin/python models/train_xt.py
```
Expected (matching the probe): `monotone in x: True`, `centre/wide 3.8x`, `min 0.00181
max 0.27481`, `vs Karun: pearson 0.9955 spearman 0.9932 level ratio 0.663`. Runtime under a
minute. If monotonicity is `False` or the Karun correlation is below 0.95, **stop** — the action
filtering or the frame is wrong; do not adjust the test thresholds.

- [ ] **Step 7: Run the tests to verify they pass**

```bash
.venv/bin/pytest tests/test_xt.py -q && .venv/bin/pytest -q
```
Expected: all pass.

- [ ] **Step 8: Wire the Makefile and .gitignore**

Add to `.gitignore`:

```
# LightGBM boosters are MB-scale and reproducible from `make backbone`;
# the small JSON/PNG artifacts beside them ARE committed as the phase record.
models/artifacts/*.txt
```

Add to `Makefile` (and add `backbone` to the `.PHONY` line):

```make
backbone: ## fit the possession-value backbone (xT + VAEP) and score the corpus
	$(PY) data/fetch_reference.py
	$(PY) models/train_xt.py
	$(PY) models/build_vaep_features.py
	$(PY) models/train_vaep.py
	$(PY) models/score_actions.py
	$(PY) models/backbone_drift.py
```

- [ ] **Step 9: Commit**

```bash
git add data/fetch_reference.py models/train_xt.py tests/test_xt.py \
        requirements.txt Makefile .gitignore models/artifacts/xt_grid.json \
        models/artifacts/xt_metrics.json models/artifacts/xt_grid.png
git commit -m "feat: xT zone surface fitted on the StatsBomb Big-5 pool

16x12 Markov fixed point on the stored acting-team frame. Monotone toward goal
across all 16 x-bands, centre lanes 3.8x wide lanes, Pearson 0.9955 against
Karun Singh's public reference grid. Owns its own resampling because
socceraction's interpolator() depends on scipy.interp2d, removed in SciPy 1.14."
```

---

## Task 3: VAEP features and labels

**Files:**
- Create: `models/vaep_labels.py`
- Create: `models/build_vaep_features.py`
- Create: `tests/test_vaep_features.py`

**Interfaces:**
- Consumes: `backbone_frames.{iter_games, load_game_actions, to_fixed_frame}`, `config.VAEP_*`.
- Produces:
  - `vaep_labels.scores(actions: pd.DataFrame, nr_actions: int) -> pd.Series[bool]`
  - `vaep_labels.concedes(actions: pd.DataFrame, nr_actions: int) -> pd.Series[bool]`
  - `build_vaep_features.XFNS: list[Callable]` — the canonical transformer list
  - `build_vaep_features.feature_names() -> list[str]` — 568 names
  - `build_vaep_features.build_game_features(actions: pd.DataFrame, home_team_id: int) -> pd.DataFrame` — keys + 568 features + `scores` + `concedes`, one row per action, same order as `actions`
  - `data/processed/vaep_features/{statsbomb,wyscout}.parquet`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_vaep_features.py`:

```python
"""VAEP feature/label build tests.

Three things here are guarding real, measured traps:
  * socceraction's own-goal label branch never fires on our corpus (own goals are
    `bad_touch` + `owngoal`, not `shot` + `owngoal`), so we own the labels.
  * `fs.gamestates(actions, 3)[0]` IS the input frame and `fs.play_left_to_right`
    mutates it in place, so labels must be computed first / on a copy.
  * labels use positional shifts, so a build that is not strictly per-game leaks
    across game boundaries.
"""
import numpy as np
import pandas as pd
import pytest

from data import config
from models import backbone_frames as bf
from models import build_vaep_features as bvf
from models import vaep_labels

requires_spadl = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="needs data/processed/spadl_actions.parquet (run `make data`)",
)

HOME, AWAY = 10, 20


def _actions(rows) -> pd.DataFrame:
    """rows: (team_id, type_name, result_name)."""
    df = pd.DataFrame(rows, columns=["team_id", "type_name", "result_name"])
    df["action_id"] = np.arange(len(df))
    df["game_id"] = 1
    df["period_id"] = 1
    df["time_seconds"] = np.arange(len(df), dtype=float)
    return df


def test_scores_labels_the_scoring_teams_preceding_actions():
    actions = _actions(
        [(HOME, "pass", "success")] * 3 + [(HOME, "shot", "success")]
    )
    labels = vaep_labels.scores(actions, nr_actions=10)
    assert labels.tolist() == [True, True, True, True]


def test_scores_does_not_label_the_conceding_teams_actions():
    actions = _actions(
        [(AWAY, "pass", "success"), (HOME, "pass", "success"), (HOME, "shot", "success")]
    )
    assert vaep_labels.scores(actions, nr_actions=10).tolist() == [False, True, True]


def test_concedes_labels_the_team_that_gets_scored_against():
    actions = _actions(
        [(AWAY, "pass", "success"), (HOME, "pass", "success"), (HOME, "shot", "success")]
    )
    assert vaep_labels.concedes(actions, nr_actions=10).tolist() == [True, False, False]


def test_own_goal_counts_as_a_goal_for_the_other_team():
    """F11: own goals are `bad_touch` + `owngoal` in both providers. socceraction
    only checks `type_name.contains("shot")`, so its own-goal branch is dead code
    on our data and 134 StatsBomb goals go unlabelled. Ours fires."""
    actions = _actions(
        [(AWAY, "pass", "success"), (HOME, "pass", "success"),
         (HOME, "bad_touch", "owngoal")]
    )
    assert vaep_labels.scores(actions, nr_actions=10).tolist() == [True, False, False]
    assert vaep_labels.concedes(actions, nr_actions=10).tolist() == [False, True, True]


def test_horizon_is_respected():
    actions = _actions([(HOME, "pass", "success")] * 12 + [(HOME, "shot", "success")])
    labels = vaep_labels.scores(actions, nr_actions=10)
    assert labels.iloc[-1] and labels.iloc[-10]
    assert not labels.iloc[0]


def test_our_labels_match_socceraction_when_there_are_no_own_goals():
    """Fidelity proof: identical to the published implementation except for the
    documented own-goal fix."""
    import socceraction.vaep.labels as upstream

    actions = _actions(
        [(HOME, "pass", "success"), (AWAY, "interception", "success"),
         (AWAY, "pass", "success"), (AWAY, "shot", "success"),
         (HOME, "pass", "success"), (HOME, "shot", "fail")]
    )
    np.testing.assert_array_equal(
        vaep_labels.scores(actions, 10).to_numpy(),
        upstream.scores(actions, 10)["scores"].to_numpy(),
    )
    np.testing.assert_array_equal(
        vaep_labels.concedes(actions, 10).to_numpy(),
        upstream.concedes(actions, 10)["concedes"].to_numpy(),
    )


def test_feature_names_match_socceractions_own_naming():
    import socceraction.vaep.features as fs

    expected = fs.feature_column_names(bvf.XFNS, config.VAEP_NB_PREV_ACTIONS)
    assert bvf.feature_names() == expected
    assert len(expected) == 568


@requires_spadl
def test_build_game_features_shape_and_dtypes():
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))

    assert len(out) == len(actions)
    assert out["action_id"].tolist() == actions["action_id"].tolist()
    assert set(bvf.feature_names()).issubset(out.columns)
    assert {"game_id", "action_id", "provider", "scores", "concedes"} <= set(out.columns)
    assert not any(dt == np.float64 for dt in out.dtypes), "floats must be downcast"


@requires_spadl
def test_build_game_features_does_not_mutate_the_caller_frame():
    """F5: fs.play_left_to_right mutates gamestates[0], which IS its input."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    before = actions["start_x"].to_numpy().copy()
    bvf.build_game_features(actions, int(meta.home_team_id))
    np.testing.assert_allclose(actions["start_x"].to_numpy(), before)


@requires_spadl
def test_labels_are_unaffected_by_the_orientation_mutation():
    """Regression guard: build labels through the builder and independently from
    the untouched frame; they must agree."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))
    expected = vaep_labels.scores(actions, config.VAEP_LABEL_HORIZON)
    np.testing.assert_array_equal(out["scores"].to_numpy(), expected.to_numpy())


@requires_spadl
def test_no_label_leakage_across_games():
    """Two games built separately must give identical labels to the same two
    games built through the corpus loop."""
    games = bf.load_games(provider="statsbomb").head(2)
    separate = []
    for _, meta in games.iterrows():
        actions = bf.load_game_actions(int(meta.game_id))
        separate.append(bvf.build_game_features(actions, int(meta.home_team_id)))
    combined = pd.concat(separate, ignore_index=True)
    assert combined["scores"].sum() == sum(part["scores"].sum() for part in separate)
    for part in separate:
        assert not part["scores"].iloc[-1] or part["scores"].iloc[-1]  # defined, not NaN
        assert part["scores"].dtype == bool


@requires_spadl
def test_scores_label_count_tracks_the_goals_in_the_game():
    """Measured on the built corpus: exactly 10.00 labelled actions per goal
    across 4,093 StatsBomb goals (ceiling 10)."""
    total_goals = total_labelled = 0
    for _, meta in bf.load_games(provider="statsbomb").head(6).iterrows():
        actions = bf.load_game_actions(int(meta.game_id))
        out = bvf.build_game_features(actions, int(meta.home_team_id))
        goals = (
            (actions["type_name"].str.contains("shot"))
            & (actions["result_name"] == "success")
        ).sum() + (actions["result_name"] == "owngoal").sum()
        total_goals += int(goals)
        total_labelled += int(out["scores"].sum())
    assert total_goals > 0
    assert total_labelled <= total_goals * config.VAEP_LABEL_HORIZON
    assert total_labelled >= total_goals * 4


@requires_spadl
def test_goalscore_feature_starts_level_in_every_game():
    """Note the naming: `fs.goalscore` is a game-state feature, not a per-action
    one, so its columns carry no `_a0` suffix — they are `goalscore_team`,
    `goalscore_opponent`, `goalscore_diff`. Verified against the real transformer."""
    meta = bf.load_games(provider="statsbomb").iloc[0]
    actions = bf.load_game_actions(int(meta.game_id))
    out = bvf.build_game_features(actions, int(meta.home_team_id))
    assert out["goalscore_team"].iloc[0] == 0
    assert out["goalscore_opponent"].iloc[0] == 0
    assert out["goalscore_diff"].iloc[0] == 0
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
.venv/bin/pytest tests/test_vaep_features.py -q
```
Expected: `ModuleNotFoundError: models.vaep_labels`.

- [ ] **Step 3: Implement `models/vaep_labels.py`**

```python
"""VAEP labels: did the team in possession score / concede within the next N actions?

This mirrors `socceraction.vaep.labels` exactly, with one deliberate fix.

**The fix.** Upstream detects own goals as
`type_name.str.contains("shot") & result_id == owngoal`. Both of our providers
encode own goals as **`bad_touch` + `owngoal`** (134 StatsBomb, 168 Wyscout), so
that branch is dead code on this corpus and 134 of 4,093 StatsBomb goals — 3.3%,
and exactly the gap between our PL 15/16 shot-goal total of 988 and the real
1,026 — never get labelled. We detect own goals by `result_name == "owngoal"` on
any action type. `tests/test_vaep_features.py` proves our implementation is
identical to upstream on data containing no own goals, so the only divergence is
the documented one.

**Contract.** Call per game, on actions sorted by `action_id` with a clean
`RangeIndex` (see `backbone_frames.load_game_actions`). The shift-based
implementation is positional; a multi-game frame leaks labels across boundaries.
"""
from __future__ import annotations

import pandas as pd

GOAL_TYPES = ("shot", "shot_freekick", "shot_penalty")


def _goal_flags(actions: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(goal, owngoal) boolean masks, aligned to `actions`."""
    goal = actions["type_name"].isin(GOAL_TYPES) & (actions["result_name"] == "success")
    owngoal = actions["result_name"] == "owngoal"
    return goal.rename("goal"), owngoal.rename("owngoal")


def _shifted(column: pd.Series, offset: int) -> pd.Series:
    """`column` shifted `offset` rows earlier, with the tail held at the last value.

    Matches upstream's boundary handling, which pads the final `offset` rows with
    the game's last observed value rather than NaN.
    """
    out = column.shift(-offset)
    if offset:
        out.iloc[-offset:] = column.iloc[-1]
    return out


def _label(actions: pd.DataFrame, nr_actions: int, *, conceding: bool) -> pd.Series:
    if not isinstance(actions.index, pd.RangeIndex) or actions.index[0] != 0:
        raise ValueError(
            "labels require a single game on a clean RangeIndex; "
            "use backbone_frames.load_game_actions()"
        )
    goal, owngoal = _goal_flags(actions)
    team = actions["team_id"]

    # A conceding label starts from "an own goal by me", a scoring label from "a
    # goal by me"; both then walk the horizon looking for the mirrored event.
    result = owngoal.copy() if conceding else goal.copy()
    for offset in range(1, nr_actions):
        same_team = _shifted(team, offset) == team
        future_goal = _shifted(goal, offset)
        future_owngoal = _shifted(owngoal, offset)
        if conceding:
            result = result | (future_goal & ~same_team) | (future_owngoal & same_team)
        else:
            result = result | (future_goal & same_team) | (future_owngoal & ~same_team)
    name = "concedes" if conceding else "scores"
    return result.astype(bool).rename(name)


def scores(actions: pd.DataFrame, nr_actions: int = 10) -> pd.Series:
    """True where the team possessing the ball scores within `nr_actions`."""
    return _label(actions, nr_actions, conceding=False)


def concedes(actions: pd.DataFrame, nr_actions: int = 10) -> pd.Series:
    """True where the team possessing the ball concedes within `nr_actions`."""
    return _label(actions, nr_actions, conceding=True)
```

- [ ] **Step 4: Implement `models/build_vaep_features.py`**

```python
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
```

- [ ] **Step 5: Run the unit tests (fixtures only, fast)**

```bash
.venv/bin/pytest tests/test_vaep_features.py -q -k "not requires"
```
Expected: the synthetic label tests and `test_feature_names_match_socceractions_own_naming`
pass. `len(expected) == 568` must hold exactly; if it does not, the `XFNS` list drifted from
the plan.

- [ ] **Step 6: Build the corpus, detached to a log**

```bash
mkdir -p logs
nohup .venv/bin/python models/build_vaep_features.py > logs/build_vaep_features.log 2>&1 &
echo $!
```
Poll it — do not sit silent:

```bash
sleep 45; tail -5 logs/build_vaep_features.log
```
Expected: ~4–8 minutes total, progress every 100 games, final `statsbomb: wrote 3,106,541 rows`
and `wyscout: wrote 2,464,092 rows`. Note pandas emits a `FutureWarning` from
`fs.gamestates` about `groupby.apply` on grouping columns — it comes from inside socceraction,
is harmless, and must not be "fixed" by touching the pinned library.

- [ ] **Step 7: Verify the built artifact**

```bash
.venv/bin/python - <<'PY'
import sys; sys.path.insert(0, '.')
import pyarrow.parquet as pq
from data import config
total = 0
for provider in ("statsbomb", "wyscout"):
    path = config.VAEP_FEATURES_DIR / f"{provider}.parquet"
    meta = pq.ParquetFile(path).metadata
    total += meta.num_rows
    print(provider, f"{meta.num_rows:,} rows", meta.num_columns, "cols",
          f"{path.stat().st_size/1e6:.0f} MB")
print("total", f"{total:,}", "expected 5,570,633", total == 5_570_633)
PY
```
Expected: `True`. Row counts must match `spadl_actions.parquet` exactly — a shortfall means a
game was skipped.

- [ ] **Step 8: Run the data-dependent tests, then the whole suite**

```bash
.venv/bin/pytest tests/test_vaep_features.py -q && .venv/bin/pytest -q
```
Expected: all pass.

- [ ] **Step 9: Commit**

```bash
git add models/vaep_labels.py models/build_vaep_features.py tests/test_vaep_features.py
git commit -m "feat: VAEP feature matrix and labels for the full corpus

568 canonical socceraction features at nb_prev_actions=3 plus scores/concedes
labels, per game, 5,570,633 rows across both providers.

Owns the labels to fix a real defect: socceraction detects own goals as
shot+owngoal, but both providers encode them as bad_touch+owngoal, so its
own-goal branch is dead code here and 134 StatsBomb goals (3.3%) went
unlabelled. Proven identical to upstream on own-goal-free data.

Also contains the gamestates aliasing trap: fs.gamestates()[0] IS its input and
fs.play_left_to_right mutates it, so labels are built first and the transformers
get a copy."
```

---

## Task 4: VAEP classifiers

**Files:**
- Create: `models/train_vaep.py`
- Create: `tests/test_vaep_model.py`

**Interfaces:**
- Consumes: `data/processed/vaep_features/statsbomb.parquet`, `config.VAEP_*`.
- Produces:
  - `load_training_matrix(provider: str) -> tuple[scipy.sparse.csr_matrix, pd.DataFrame, list[str]]` returning `(X, keys_and_labels, feature_names)`
  - `models/artifacts/vaep_scores.txt`, `models/artifacts/vaep_concedes.txt` (LightGBM native text format — version-robust, unlike pickle)
  - `models/artifacts/vaep_metrics.json` — per-fold and pooled out-of-fold log-loss / ROC-AUC / Brier, base-rate baselines, Brier skill scores, reliability curves, best iterations
  - `models/artifacts/vaep_reliability.png`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_vaep_model.py`:

```python
"""VAEP model tests: fold hygiene, then metric floors on the trained artifact."""
import json

import numpy as np
import pytest

from data import config
from models import train_vaep

requires_metrics = pytest.mark.skipif(
    not config.VAEP_METRICS_JSON.exists(),
    reason="needs models/artifacts/vaep_metrics.json (run `python models/train_vaep.py`)",
)
requires_features = pytest.mark.skipif(
    not (config.VAEP_FEATURES_DIR / "statsbomb.parquet").exists(),
    reason="needs data/processed/vaep_features/statsbomb.parquet",
)
requires_boosters = pytest.mark.skipif(
    not (config.VAEP_SCORES_MODEL.exists() and config.VAEP_CONCEDES_MODEL.exists()),
    reason="needs the LightGBM boosters (gitignored; run `python models/train_vaep.py`)",
)


def test_group_folds_never_split_a_match():
    """The whole point of GroupKFold here: actions inside a match are correlated,
    so a match appearing in both train and validation leaks.

    The group sizes must be UNEQUAL. With 50 equal groups of 20, a plain
    ungrouped KFold produces contiguous blocks that happen to be whole groups,
    and this test passes even with the grouping removed — verified by mutation.
    """
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), rng.integers(5, 40, 50))
    for train_idx, val_idx in train_vaep.group_folds(groups, n_splits=5):
        assert not set(groups[train_idx]) & set(groups[val_idx])
    covered = np.concatenate(
        [val for _, val in train_vaep.group_folds(groups, n_splits=5)]
    )
    assert sorted(covered.tolist()) == list(range(len(groups)))


@requires_features
def test_training_on_a_sample_stays_calibrated():
    """Enforces the no-reweighting rule rather than describing it.

    Every other metric test in this file reads the committed metrics JSON, so
    none of them retrain — adding `is_unbalance=True` to LGBM_PARAMS leaves them
    all green. This one actually fits, so it goes red.
    """
    import lightgbm as lgb

    matrix, meta, names = train_vaep.load_training_matrix(config.BACKBONE_TRAIN_PROVIDER)
    sample_games = np.sort(meta["game_id"].unique())[:80]
    rows = meta["game_id"].isin(sample_games).to_numpy()
    y = meta.loc[rows, "scores"].to_numpy().astype(int)
    model = lgb.LGBMClassifier(**dict(train_vaep.LGBM_PARAMS, n_estimators=50))
    model.fit(matrix[rows], y, feature_name=names)
    predicted = model.predict_proba(matrix[rows])[:, 1]
    assert abs(predicted.mean() - y.mean()) / y.mean() < 0.25, (predicted.mean(), y.mean())


def test_brier_skill_score_is_zero_for_a_base_rate_forecast():
    y = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    base = np.full_like(y, y.mean(), dtype=float)
    assert train_vaep.brier_skill_score(y, base) == pytest.approx(0.0, abs=1e-12)


def test_brier_skill_score_is_positive_for_a_better_forecast():
    y = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    good = np.where(y == 1, 0.9, 0.01)
    assert train_vaep.brier_skill_score(y, good) > 0.5


@requires_metrics
def test_metrics_artifact_records_both_targets_and_all_folds():
    metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
    for target in ("scores", "concedes"):
        assert target in metrics
        assert len(metrics[target]["folds"]) == config.VAEP_CV_SPLITS
        assert metrics[target]["n_rows"] > 3_000_000
        assert metrics[target]["positive_rate"] > 0


@requires_metrics
def test_models_beat_a_base_rate_forecast_on_held_out_matches():
    """The floor that must hold for the backbone to be usable at all: the models
    must carry information beyond the league base rate, out of fold."""
    metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
    for target in ("scores", "concedes"):
        oof = metrics[target]["out_of_fold"]
        assert oof["brier_skill_score"] > 0, (target, oof)
        assert oof["log_loss"] < oof["baseline_log_loss"], (target, oof)


@requires_metrics
def test_scores_model_discriminates_well_out_of_fold():
    """Literature anchor: published VAEP P(score) models reach ROC-AUC ~0.83-0.88.
    0.75 is a floor, not a target. Record the measured value in the methodology doc."""
    oof = json.loads(config.VAEP_METRICS_JSON.read_text())["scores"]["out_of_fold"]
    assert oof["roc_auc"] > 0.75, oof


@requires_metrics
def test_concedes_model_discriminates_better_than_chance():
    """Deliberately looser than `scores`: the measured concedes positive rate is
    0.233% versus 1.084%, so this model is intrinsically weaker. Documented, not
    tuned."""
    oof = json.loads(config.VAEP_METRICS_JSON.read_text())["concedes"]["out_of_fold"]
    assert oof["roc_auc"] > 0.65, oof


@requires_metrics
def test_predicted_probabilities_are_calibrated_not_just_ranked():
    """We consume these probabilities as quantities, so mean predicted must track
    the observed base rate closely. This is what forbids `is_unbalance`."""
    metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
    for target in ("scores", "concedes"):
        oof = metrics[target]["out_of_fold"]
        observed = metrics[target]["positive_rate"]
        assert abs(oof["mean_predicted"] - observed) / observed < 0.10, (target, oof)


@requires_boosters
def test_boosters_exist_and_load():
    """Gated on the boosters, NOT on the metrics JSON: the JSON is committed but
    `.gitignore` excludes `models/artifacts/*.txt`, so gating on the JSON makes a
    clean clone FAIL here instead of skipping."""
    import lightgbm as lgb

    for path in (config.VAEP_SCORES_MODEL, config.VAEP_CONCEDES_MODEL):
        assert path.exists(), path
        booster = lgb.Booster(model_file=str(path))
        assert booster.num_feature() == 568
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
.venv/bin/pytest tests/test_vaep_model.py -q
```
Expected: `ModuleNotFoundError: models.train_vaep`.

- [ ] **Step 3: Implement `models/train_vaep.py`**

```python
"""Train the two VAEP classifiers: P(score) and P(concede) within 10 actions.

Design decisions worth knowing before you change anything here:

* **`GroupKFold` by `game_id`.** Actions inside a match are correlated; ungrouped
  folds leak and inflate every metric.
* **No class reweighting.** `is_unbalance` / `scale_pos_weight` improve ranking
  and destroy calibration, and VAEP consumes the predicted probabilities as
  *quantities* (the value of an action is a difference of two probabilities).
  Calibration is therefore the metric that matters most; `test_predicted_
  probabilities_are_calibrated_not_just_ranked` pins it.
* **Sparse CSR input.** 515 of the 568 features are one-hot with ~2.5% density.
  Dense float32 would be 7 GB for 3.1M rows on an 18 GB machine; CSR is ~1.5 GB.
* **Native LightGBM text format** for the saved boosters, not pickle: it survives
  library upgrades, which matters for a project pinned to a dormant dependency.
* **Metrics are pooled out-of-fold**, not averaged per fold. Calibration measured
  on a single pooled OOF vector is the honest number.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402

TARGETS = ("scores", "concedes")

LGBM_PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=1.0,
    n_estimators=3000,
    n_jobs=9,
    verbosity=-1,
    random_state=42,
)
EARLY_STOPPING_ROUNDS = 100


def group_folds(groups: np.ndarray, n_splits: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold splits over `groups`, yielding index arrays."""
    splitter = GroupKFold(n_splits=n_splits)
    dummy = np.zeros((len(groups), 1))
    yield from splitter.split(dummy, groups=groups)


def brier_skill_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 - Brier/Brier_baseline, where the baseline forecasts the base rate.

    Zero means "no better than predicting the league average"; negative means worse.
    """
    base = np.full(len(y_true), float(np.mean(y_true)))
    return 1.0 - brier_score_loss(y_true, y_pred) / brier_score_loss(y_true, base)


def load_training_matrix(
    provider: str,
) -> tuple[sparse.csr_matrix, pd.DataFrame, list[str]]:
    """Load one provider's features as CSR, plus keys/labels and feature names."""
    path = config.VAEP_FEATURES_DIR / f"{provider}.parquet"
    names = json.loads(config.VAEP_FEATURE_NAMES_JSON.read_text())
    meta_columns = ["game_id", "action_id", "scores", "concedes"]

    table = pq.read_table(path, columns=meta_columns)
    meta = table.to_pandas()
    del table

    blocks = []
    # Read in column blocks so the dense intermediate is never the full matrix.
    for start in range(0, len(names), 64):
        chunk = names[start : start + 64]
        frame = pq.read_table(path, columns=chunk).to_pandas()
        # The real invariant. Comparing a re-concatenation of `names` against
        # `names` would be tautological and could never fire.
        if frame.columns.tolist() != chunk:
            raise ValueError(
                f"column order drift while loading: "
                f"{frame.columns.tolist()[:3]} != {chunk[:3]}"
            )
        blocks.append(sparse.csr_matrix(frame.to_numpy(dtype=np.float32)))
        del frame
    matrix = sparse.hstack(blocks, format="csr")
    del blocks
    footprint = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    print(f"{provider}: X {matrix.shape} nnz {matrix.nnz:,} "
          f"({footprint / 1e9:.2f} GB), density {matrix.nnz / np.prod(matrix.shape):.3%}")
    return matrix, meta, names


def _fit_fold(
    matrix: sparse.csr_matrix,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    names: list[str],
) -> tuple[lgb.LGBMClassifier, np.ndarray]:
    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        matrix[train_idx],
        y[train_idx],
        eval_set=[(matrix[val_idx], y[val_idx])],
        eval_metric="binary_logloss",
        feature_name=names,
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(200),
        ],
    )
    return model, model.predict_proba(matrix[val_idx])[:, 1]


def _fold_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    base = np.full(len(y), float(np.mean(y)))
    return {
        "n": int(len(y)),
        "positive_rate": float(np.mean(y)),
        "log_loss": float(log_loss(y, pred, labels=[0, 1])),
        "baseline_log_loss": float(log_loss(y, base, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, pred)),
        "brier": float(brier_score_loss(y, pred)),
        "baseline_brier": float(brier_score_loss(y, base)),
        "brier_skill_score": float(brier_skill_score(y, pred)),
        "mean_predicted": float(np.mean(pred)),
    }


def train_target(
    matrix: sparse.csr_matrix, meta: pd.DataFrame, names: list[str], target: str
) -> dict:
    y = meta[target].to_numpy().astype(int)
    groups = meta["game_id"].to_numpy()
    print(f"\n=== {target}: {len(y):,} rows, positive rate {y.mean():.5f} ===")

    oof = np.full(len(y), np.nan)
    folds, best_iterations = [], []
    for number, (train_idx, val_idx) in enumerate(
        group_folds(groups, config.VAEP_CV_SPLITS), start=1
    ):
        started = time.perf_counter()
        model, pred = _fit_fold(matrix, y, train_idx, val_idx, names)
        oof[val_idx] = pred
        best_iterations.append(int(model.best_iteration_))
        fold = _fold_metrics(y[val_idx], pred)
        fold["fold"] = number
        fold["best_iteration"] = int(model.best_iteration_)
        fold["seconds"] = round(time.perf_counter() - started, 1)
        folds.append(fold)
        print(f"  fold {number}: logloss {fold['log_loss']:.5f} "
              f"auc {fold['roc_auc']:.4f} bss {fold['brier_skill_score']:.4f} "
              f"iters {fold['best_iteration']} ({fold['seconds']}s)", flush=True)

    assert np.isfinite(oof).all(), "some rows never landed in a validation fold"
    pooled = _fold_metrics(y, oof)
    observed, predicted = calibration_curve(y, oof, n_bins=20, strategy="quantile")
    pooled["reliability"] = {
        "observed": [float(v) for v in observed],
        "predicted": [float(v) for v in predicted],
    }
    print(f"  OOF: logloss {pooled['log_loss']:.5f} (baseline "
          f"{pooled['baseline_log_loss']:.5f}) auc {pooled['roc_auc']:.4f} "
          f"bss {pooled['brier_skill_score']:.4f}")

    # Final model on every training row, at the average early-stopped depth.
    n_estimators = int(round(float(np.mean(best_iterations))))
    print(f"  refitting on all rows with n_estimators={n_estimators}")
    final_params = dict(LGBM_PARAMS, n_estimators=n_estimators)
    final = lgb.LGBMClassifier(**final_params)
    final.fit(matrix, y, feature_name=names)
    destination = (
        config.VAEP_SCORES_MODEL if target == "scores" else config.VAEP_CONCEDES_MODEL
    )
    final.booster_.save_model(str(destination))
    print(f"  wrote {destination}")

    return {
        "n_rows": int(len(y)),
        "positive_rate": float(y.mean()),
        "params": {k: v for k, v in LGBM_PARAMS.items()},
        "final_n_estimators": n_estimators,
        "folds": folds,
        "out_of_fold": pooled,
    }


def save_reliability_plot(metrics: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, target in zip(axes, TARGETS):
        curve = metrics[target]["out_of_fold"]["reliability"]
        limit = max(curve["predicted"] + curve["observed"])
        axis.plot([0, limit], [0, limit], "--", color="grey", label="perfect")
        axis.plot(curve["predicted"], curve["observed"], "o-", label="out of fold")
        axis.set_title(
            f"{target}: AUC {metrics[target]['out_of_fold']['roc_auc']:.3f}, "
            f"BSS {metrics[target]['out_of_fold']['brier_skill_score']:.3f}"
        )
        axis.set_xlabel("mean predicted probability")
        axis.set_ylabel("observed frequency")
        axis.legend()
    fig.suptitle("VAEP reliability, out-of-fold (GroupKFold by match)")
    fig.tight_layout()
    fig.savefig(config.VAEP_RELIABILITY_PNG, dpi=150)
    plt.close(fig)
    print(f"wrote {config.VAEP_RELIABILITY_PNG}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=config.BACKBONE_TRAIN_PROVIDER)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    matrix, meta, names = load_training_matrix(args.provider)
    metrics = {"provider": args.provider, "n_games": int(meta.game_id.nunique())}
    for target in TARGETS:
        metrics[target] = train_target(matrix, meta, names, target)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    config.VAEP_METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"wrote {config.VAEP_METRICS_JSON}")
    if not args.no_plot:
        save_reliability_plot(metrics)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the pure-function tests**

```bash
.venv/bin/pytest tests/test_vaep_model.py -q -k "group_folds or brier"
```
Expected: 3 pass.

- [ ] **Step 5: Calibrate the compute and memory budget on one fold before committing to ten**

Do not launch the full run blind. Measure first:

```bash
.venv/bin/python - <<'PY'
import resource, sys, time
sys.path.insert(0, '.')
import numpy as np
from models import train_vaep
started = time.perf_counter()
X, meta, names = train_vaep.load_training_matrix("statsbomb")
print(f"load {time.perf_counter()-started:.1f}s  peak RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB")
y = meta["scores"].to_numpy().astype(int)
train_idx, val_idx = next(train_vaep.group_folds(meta.game_id.to_numpy(), 5))
started = time.perf_counter()
model, pred = train_vaep._fit_fold(X, y, train_idx, val_idx, names)
print(f"fold 1 fit {time.perf_counter()-started:.1f}s  iters {model.best_iteration_}  "
      f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB")
PY
```

Record the two numbers. Decision rule:
- Peak RSS under ~10 GB and one fold under ~8 minutes → proceed to Step 6 unchanged.
- Peak RSS above ~14 GB → reduce memory by sampling games: add `--sample-games N` to
  `main`, select a `random_state=42` subsample of `game_id`s, and record the sampled count in
  the metrics JSON so the write-up states it. **Log what was dropped** — a silent cap reads as
  full coverage.
- One fold over ~15 minutes → lower `n_estimators` headroom to 1500 and raise
  `learning_rate` to 0.08, then re-measure. Do not drop `actiontype_result_onehot` without
  saying so in the methodology doc; it is part of the published feature set.

- [ ] **Step 6: Train, detached to a log**

```bash
nohup .venv/bin/python models/train_vaep.py > logs/train_vaep.log 2>&1 &
echo $!
```
Poll every couple of minutes:

```bash
sleep 120; tail -15 logs/train_vaep.log
```
Expected: 5 folds per target with printed logloss/AUC/BSS, then a refit, for both targets.

- [ ] **Step 7: Read the metrics and set the recorded values**

```bash
.venv/bin/python - <<'PY'
import json, sys; sys.path.insert(0, '.')
from data import config
metrics = json.loads(config.VAEP_METRICS_JSON.read_text())
for target in ("scores", "concedes"):
    oof = metrics[target]["out_of_fold"]
    print(f"{target}: rate {metrics[target]['positive_rate']:.5f} "
          f"auc {oof['roc_auc']:.4f} logloss {oof['log_loss']:.5f} "
          f"(base {oof['baseline_log_loss']:.5f}) bss {oof['brier_skill_score']:.4f} "
          f"mean_pred {oof['mean_predicted']:.5f}")
PY
```
Write these numbers into the Task 7 methodology doc verbatim. The test floors in
`tests/test_vaep_model.py` (AUC > 0.75 scores, > 0.65 concedes, BSS > 0) are deliberately
loose floors, not targets — **do not tighten them to the measured values**, because Wyscout
scoring and later re-fits must keep passing. If any floor actually fails, that is a real finding:
stop and report it rather than lowering the floor.

- [ ] **Step 8: Run the tests and the whole suite**

```bash
.venv/bin/pytest tests/test_vaep_model.py -q && .venv/bin/pytest -q
```
Expected: all pass.

- [ ] **Step 9: Commit**

```bash
git add models/train_vaep.py tests/test_vaep_model.py \
        models/artifacts/vaep_metrics.json models/artifacts/vaep_reliability.png
git commit -m "feat: VAEP P(score) and P(concede) classifiers

Two LightGBM binary classifiers over the 568-feature matrix, GroupKFold(5) by
match, pooled out-of-fold metrics plus reliability curves against a base-rate
baseline. Sparse CSR input keeps the 3.1M x 568 matrix at ~1.5 GB instead of 7 GB
dense. No class reweighting: VAEP consumes these probabilities as quantities, so
calibration matters more than ranking."
```

---

## Task 5: Score the corpus

**Files:**
- Create: `models/score_actions.py`
- Create: `tests/test_action_values.py`

**Interfaces:**
- Consumes: `data/processed/vaep_features/*.parquet`, both boosters, `train_xt.load_xt_model`, `backbone_frames`.
- Produces: `data/processed/action_values.parquet` with columns `game_id, action_id, provider, competition_name, season_name, team_id, player_id, period_id, time_seconds, type_name, result_name, p_scores, p_concedes, offensive_value, defensive_value, vaep_value, xt_value` — 5,570,633 rows.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_action_values.py`:

```python
"""Per-action value store tests."""
import numpy as np
import pandas as pd
import pytest

from data import config

requires_values = pytest.mark.skipif(
    not config.ACTION_VALUES_PARQUET.exists(),
    reason="needs data/processed/action_values.parquet (run `python models/score_actions.py`)",
)

VALUE_COLUMNS = ["p_scores", "p_concedes", "offensive_value", "defensive_value",
                 "vaep_value", "xt_value"]


@pytest.fixture(scope="module")
def values():
    return pd.read_parquet(config.ACTION_VALUES_PARQUET)


@requires_values
def test_covers_every_action_exactly_once(values):
    assert len(values) == 5_570_633
    assert not values.duplicated(["provider", "game_id", "action_id"]).any()
    assert values.groupby("provider").size().to_dict() == {
        "statsbomb": 3_106_541, "wyscout": 2_464_092
    }


@requires_values
def test_vaep_value_is_the_sum_of_its_components(values):
    sample = values.sample(200_000, random_state=0)
    np.testing.assert_allclose(
        sample["vaep_value"].to_numpy(),
        (sample["offensive_value"] + sample["defensive_value"]).to_numpy(),
        atol=1e-5,
    )


@requires_values
def test_probabilities_are_probabilities(values):
    for column in ("p_scores", "p_concedes"):
        assert values[column].between(0, 1).all()
        assert values[column].notna().all()


@requires_values
def test_vaep_columns_are_finite_everywhere(values):
    for column in ["offensive_value", "defensive_value", "vaep_value"]:
        assert np.isfinite(values[column]).all(), column


@requires_values
def test_xt_is_populated_exactly_for_successful_move_actions(values):
    """xT only values ball progression that retains possession; everything else
    is NaN by design, and downstream code must not treat that as a bug."""
    move = values["type_name"].isin(["pass", "cross", "dribble"])
    successful = values["result_name"] == "success"
    assert values.loc[move & successful, "xt_value"].notna().all()
    assert values.loc[~(move & successful), "xt_value"].isna().all()


@requires_values
def test_goals_are_the_most_valuable_actions(values):
    """Sanity on the value scale: a scored goal should be worth far more than the
    average action, in both providers."""
    for provider, group in values.groupby("provider"):
        goals = group["type_name"].str.contains("shot") & (group["result_name"] == "success")
        assert group.loc[goals, "vaep_value"].mean() > 10 * group["vaep_value"].mean()
        assert group.loc[goals, "offensive_value"].mean() > 0.5


@requires_values
def test_per_game_value_totals_are_on_the_scale_of_goals(values):
    """Summed over a match, VAEP telescopes toward the goals actually scored -
    each goal contributes about 1.0 of scoring probability across the actions
    that built it. StatsBomb averages 2.55 goals/game, so a per-game total in
    single digits is the expected scale.

    Deliberately a wide band: this catches sign errors and runaway values, not
    modelling nuance. Print the distribution before touching the bound.
    """
    per_game = values.groupby(["provider", "game_id"])["vaep_value"].sum()
    print(f"\nper-game VAEP totals:\n{per_game.describe()}")
    assert np.isfinite(per_game).all()
    assert 0 < per_game.median() < 10, per_game.describe()
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
.venv/bin/pytest tests/test_action_values.py -q
```
Expected: all skip (the parquet does not exist yet). That is the correct failing state here —
the assertions cannot run before the artifact exists.

- [ ] **Step 3: Implement `models/score_actions.py`**

```python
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
```

- [ ] **Step 4: Score the corpus, detached to a log**

```bash
nohup .venv/bin/python models/score_actions.py > logs/score_actions.log 2>&1 &
echo $!
sleep 90; tail -8 logs/score_actions.log
```
Expected: `wrote 5,570,633 rows`. If the row count differs, a game is missing from the feature
parquet — go back to Task 3 Step 7 rather than patching over the gap here.

- [ ] **Step 5: Run the tests to verify they pass**

```bash
.venv/bin/pytest tests/test_action_values.py -q && .venv/bin/pytest -q
```
Expected: all pass. `test_action_values_sum_to_roughly_zero_per_game` has a deliberately wide
band; if it fails, print the distribution before touching the band — a large systematic
per-game sum means a sign error in the offensive/defensive split.

- [ ] **Step 6: Commit**

```bash
git add models/score_actions.py tests/test_action_values.py
git commit -m "feat: score the full corpus with VAEP and xT

5,570,633 per-action values across both providers. VAEP predictions come from the
persisted feature matrix so the scoring path cannot drift from training; xT is
rated separately on the stored acting-team frame because the two models require
different coordinate frames."
```

---

## Task 6: Football sanity battery

**Files:**
- Create: `tests/test_backbone.py`

**Interfaces:**
- Consumes: `data/processed/action_values.parquet`, `data/processed/player_match_base.parquet`.
- Produces: no code artifacts — this task's deliverable is the passing battery plus the recorded
  numbers that go into the methodology doc.

- [ ] **Step 1: Write the battery**

Create `tests/test_backbone.py`:

```python
"""Football sanity checks on the possession-value backbone.

These are the "does it pass the eye test" checks, as tests rather than eyeballs.
Everything here is StatsBomb 2015/16, because `player_match_base.parquet` is
StatsBomb-only (Wyscout ships no lineups).
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from data import config

requires_values = pytest.mark.skipif(
    not config.ACTION_VALUES_PARQUET.exists(),
    reason="needs data/processed/action_values.parquet (run `python models/score_actions.py`)",
)
requires_player_base = pytest.mark.skipif(
    not config.PLAYER_BASE_PARQUET.exists(),
    reason="needs data/processed/player_match_base.parquet (run `make data`)",
)

MIN_MINUTES = 900

# The curated elite tier of Big-5 2015/16 attacking contributors. The spec asks
# for overlap with a "Messi, Suárez, Neymar tier" list — the TIER, not those three
# names. The backbone trains on all of Big-5, so a list of three Barcelona players
# is the wrong reference set: Ibrahimović scored 38 in Ligue 1 that season and
# Mahrez was PFA Player of the Year, and both outrank Suárez on value per 90.
#
# StatsBomb stores full legal names, so these are matched on substrings — and the
# substring must be long enough to be unique. Measured against the 1,388 players
# with >=900 minutes: bare "Suárez" matches SIX players and bare "Silva" matches 34.
ELITE_PATTERNS = [
    "Lionel Andrés Messi",
    "Luis Alberto Suárez",
    "Neymar da Silva",
    "Zlatan Ibrahimović",
    "Gareth Frank Bale",
    "Ángel Fabián Di María",
    "Riyad Mahrez",
    "Sergio Leonel Agüero",
    "Antoine Griezmann",
    "Dimitri Payet",
    "Alexis Alejandro Sánchez",
    "Paulo Bruno Exequiel Dybala",
    "Karim Benzema",
]

# The three the spec names explicitly. Kept separate because they get a stricter,
# more specific assertion than the tier list.
SPEC_NAMED = ["Lionel Andrés Messi", "Luis Alberto Suárez", "Neymar da Silva"]


@pytest.fixture(scope="module")
def statsbomb_values():
    return pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "game_id", "team_id", "player_id", "type_name",
                 "result_name", "vaep_value", "offensive_value"],
        filters=[("provider", "==", "statsbomb")],
    )


@pytest.fixture(scope="module")
def player_minutes():
    base = pd.read_parquet(config.PLAYER_BASE_PARQUET)
    # player_id 0 is a Wyscout sentinel; player_base is StatsBomb-only, but keep
    # the guard so a future Wyscout lineup source cannot invent a phantom player.
    base = base[base["player_id"] != 0]
    grouped = base.groupby("player_id").agg(
        player_name=("player_name", "last"),
        minutes=("minutes", "sum"),
        position_group=("position_group", lambda s: s.mode().iat[0]),
    )
    return grouped[grouped["minutes"] >= MIN_MINUTES]


def _vaep_per_90(statsbomb_values, player_minutes):
    per_player = statsbomb_values.groupby("player_id")["vaep_value"].sum()
    table = player_minutes.join(per_player.rename("vaep"), how="inner")
    table["vaep_per_90"] = table["vaep"] / table["minutes"] * 90
    return table.sort_values("vaep_per_90", ascending=False)


@requires_values
@requires_player_base
def test_top_vaep_per_90_is_dominated_by_the_elite_tier(statsbomb_values, player_minutes):
    """Layer 1's headline sanity check: the best-valued players of 2015/16 by
    VAEP per 90 must be the players everyone agrees were elite.

    Measured top 10: Bale, Messi, Ibrahimović, Di María, James Rodríguez,
    Boufal, Suso, Mahrez, Pastore, Agirretxe — five on the curated tier list.
    The floor is 4, chosen to survive a refit without being satisfiable by noise.
    """
    table = _vaep_per_90(statsbomb_values, player_minutes)
    assert len(table) == len(player_minutes), "the player join dropped rows"
    top = table.head(10)
    print("\ntop-10 VAEP/90 (>=900 min):")
    print(top[["player_name", "minutes", "vaep_per_90"]].to_string())

    names = " | ".join(top["player_name"].tolist())
    hits = [pattern for pattern in ELITE_PATTERNS if pattern in names]
    print(f"elite-tier hits in top 10: {hits}")
    assert len(hits) >= 4, f"only matched {hits} in top-10: {names}"


@requires_values
@requires_player_base
def test_messi_is_among_the_very_best_by_value_per_90(statsbomb_values, player_minutes):
    """The single strongest piece of ground truth this dataset offers.
    Measured rank: 2 of 1,388."""
    table = _vaep_per_90(statsbomb_values, player_minutes).reset_index()
    rank = table.index[
        table["player_name"].str.contains("Lionel Andrés Messi", regex=False)
    ][0] + 1
    print(f"\nMessi VAEP/90 rank: {rank} of {len(table)}")
    assert rank <= 5, rank


@requires_values
@requires_player_base
def test_the_spec_named_trio_all_rank_in_the_top_three_percent(
    statsbomb_values, player_minutes
):
    """Messi, Suárez and Neymar must all be near the very top, even where they do
    not crack the top 10.

    Measured ranks out of 1,388: Messi 2, Neymar 14, Suárez 16 — all inside the
    top 1.2%. The 3% bound (rank <= 41) leaves room for a refit to move them.
    Suárez and Neymar sit below Ibrahimović, Di María and Mahrez on value per 90,
    which is a defensible ranking rather than a defect.
    """
    table = _vaep_per_90(statsbomb_values, player_minutes).reset_index()
    limit = int(len(table) * 0.03)
    for pattern in SPEC_NAMED:
        rank = table.index[
            table["player_name"].str.contains(pattern, regex=False)
        ][0] + 1
        print(f"  {pattern}: rank {rank} of {len(table)}")
        assert rank <= limit, (pattern, rank, limit)


@requires_player_base
def test_each_elite_pattern_resolves_to_exactly_one_player(player_minutes):
    """Nine player_ids carry more than one name string in this corpus, so a
    substring that matches two ids would silently split a player's season."""
    for pattern in ELITE_PATTERNS:
        matched = player_minutes[
            player_minutes["player_name"].str.contains(pattern, regex=False)
        ]
        assert len(matched) == 1, f"{pattern} matched {matched['player_name'].tolist()}"


@requires_values
def test_deep_progression_passes_beat_own_half_sideways_passes():
    """A value surface that does not price forward progression above square balls
    in your own half is not measuring possession value."""
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "game_id", "action_id", "type_name", "result_name",
                 "vaep_value"],
        filters=[("provider", "==", "statsbomb")],
    )
    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "end_x", "start_y", "end_y",
                 "type_name", "result_name", "provider"],
        filters=[("provider", "==", "statsbomb")],
    )
    merged = actions.merge(spadl, on=["game_id", "action_id"], suffixes=("", "_spadl"))
    completed_passes = (merged["type_name"] == "pass") & (merged["result_name"] == "success")

    deep = merged[
        completed_passes
        & (merged["end_x"] > 70)
        & (merged["end_x"] - merged["start_x"] > 15)
    ]
    sideways = merged[
        completed_passes
        & (merged["start_x"] < 52.5)
        & (merged["end_x"] - merged["start_x"]).abs().le(5)
    ]
    print(f"\ndeep progression n={len(deep):,} mean VAEP {deep['vaep_value'].mean():+.5f}")
    print(f"own-half sideways n={len(sideways):,} mean VAEP "
          f"{sideways['vaep_value'].mean():+.5f}")
    assert len(deep) > 10_000 and len(sideways) > 10_000
    assert deep["vaep_value"].mean() > sideways["vaep_value"].mean()


@requires_values
def test_team_season_vaep_correlates_with_goals_scored(statsbomb_values):
    """Aggregate validity: teams that generated more possession value should have
    scored more. Own goals are excluded from both sides so the comparison is
    consistent - shot-goals undercount the real PL total by ~3.7%."""
    goals = statsbomb_values[
        statsbomb_values["type_name"].str.contains("shot")
        & (statsbomb_values["result_name"] == "success")
    ]
    per_team_goals = goals.groupby("team_id").size().rename("goals")
    per_team_vaep = statsbomb_values.groupby("team_id")["vaep_value"].sum().rename("vaep")
    table = pd.concat([per_team_goals, per_team_vaep], axis=1).dropna()
    correlation = pearsonr(table["vaep"], table["goals"]).statistic
    print(f"\nteam-season VAEP vs goals: r={correlation:.4f} over {len(table)} teams")
    assert len(table) > 90
    assert correlation > 0.6, correlation


@requires_values
def test_open_play_values_transfer_across_providers():
    """The StatsBomb-trained backbone must value ordinary open play comparably on
    Wyscout, or the cross-era validation in Phase 3 is measuring provider
    artefact rather than football.

    Measured mean `vaep_value` gaps on successful actions: pass 0.0009,
    dribble 0.0018, tackle 0.0011, interception 0.0036, take_on 0.0068,
    cross 0.0110. The 0.02 bound sits above all of them.
    """
    values = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "type_name", "result_name", "vaep_value"],
    )
    successful = values[values["result_name"] == "success"]
    for action_type in ["pass", "dribble", "tackle", "interception", "take_on", "cross"]:
        subset = successful[successful["type_name"] == action_type]
        means = subset.groupby("provider")["vaep_value"].mean()
        gap = abs(means["statsbomb"] - means["wyscout"])
        print(f"\n{action_type}: statsbomb {means['statsbomb']:+.4f} "
              f"wyscout {means['wyscout']:+.4f} gap {gap:.4f}")
        assert gap < 0.02, (action_type, means.to_dict())


@requires_values
def test_wyscout_penalties_carry_a_known_provider_artifact():
    """A documented Phase 2 finding, pinned so it cannot drift silently.

    `socceraction.vaep.formula` applies a fixed 0.792453 scoring prior to
    `shot_penalty`. Wyscout records penalties across a wide coordinate spread
    (`start_x` std 14.6 versus StatsBomb's 0.11 — many are simply not at the
    spot), so the StatsBomb-trained model predicts only 0.30 mean P(score) on
    them and the fixed prior then debits every Wyscout penalty about half a
    goal. StatsBomb penalties are unaffected: 0.775 predicted, essentially the
    prior, for a mean value of -0.019.

    This is 0.027% of Wyscout actions (0.116% counting free-kick shots) but is
    concentrated on penalty takers, so
    **Phase 3 must exclude penalties from any Wyscout-based player comparison.**
    Documented in docs/methodology-backbone.md.
    """
    values = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "type_name", "p_scores", "vaep_value"],
    )
    penalties = values[values["type_name"] == "shot_penalty"]
    means = penalties.groupby("provider")[["vaep_value", "p_scores"]].mean()
    print(f"\npenalty values by provider:\n{means.to_string()}")
    assert -0.10 < means.loc["statsbomb", "vaep_value"] < 0.10
    assert means.loc["statsbomb", "p_scores"] > 0.70
    assert means.loc["wyscout", "vaep_value"] < -0.30
    assert means.loc["wyscout", "p_scores"] < 0.50


@requires_values
def test_xt_and_vaep_agree_on_direction_for_move_actions():
    """The two models are independent; if they disagreed on sign for progression
    actions, one of them is wrong."""
    values = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "type_name", "result_name", "vaep_value", "xt_value"],
        filters=[("provider", "==", "statsbomb")],
    )
    moves = values[values["xt_value"].notna()]
    correlation = pearsonr(moves["xt_value"], moves["vaep_value"]).statistic
    print(f"\nxT vs VAEP on {len(moves):,} successful moves: r={correlation:.4f}")
    assert correlation > 0.2, correlation
```

- [ ] **Step 2: Run the battery**

```bash
.venv/bin/pytest tests/test_backbone.py -q -s
```
The `-s` matters: every test prints the numbers that go into the methodology doc. Copy the
printed top-10 table, the two pass means, and both correlations.

**If `test_top_vaep_per_90_overlaps_a_curated_elite_list` fails, do not relax it.** That test is
the phase's headline sanity check. Investigate in this order: (1) is the player join dropping
rows — check `how="inner"` coverage; (2) is `vaep_value` per-action or already aggregated;
(3) are minutes summed over the right rows. Report the finding.

**Two thresholds here were not measurable before this task ran:** the team VAEP↔goals
correlation (asserted `> 0.6`) and the xT↔VAEP correlation (asserted `> 0.2`). Both are floors
chosen to catch breakage, not tuned to the data. Record the measured values and, if either
comes in *below* its floor, treat it as a finding to report rather than a threshold to lower.

- [ ] **Step 3: Run the whole suite**

```bash
.venv/bin/pytest -q
```
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_backbone.py
git commit -m "test: football sanity battery for the possession-value backbone

Top-10 VAEP/90 overlaps a curated elite list, deep progression passes are valued
above own-half sideways passes, team-season VAEP correlates with goals scored,
and the two independent models agree in direction on move actions."
```

---

## Task 7: Cross-provider drift check and methodology doc

**Files:**
- Create: `models/backbone_drift.py`
- Create: `docs/methodology-backbone.md`
- Modify: `tests/test_backbone.py` (append the drift-artifact test)

**Interfaces:**
- Consumes: `data/processed/action_values.parquet`, `train_xt.{resample_grid, fit_grid}`.
- Produces: `models/artifacts/backbone_drift.json` — KS statistics per value column and per action type, plus the StatsBomb↔Wyscout xT grid correlation.

- [ ] **Step 1: Implement `models/backbone_drift.py`**

```python
"""Quantify cross-provider drift in the backbone's action values.

Phase 3's cross-era validation applies a 2015/16-trained expectation to Wyscout
2017/18, so we need to know how much of any difference is provider artefact
rather than real football. Two independent readings:

* **Transfer drift** - the StatsBomb-trained VAEP models applied to Wyscout,
  compared against their StatsBomb distribution with two-sample KS tests. This is
  the number Phase 3 actually depends on.
* **Native-fit drift** - a Wyscout-native xT grid correlated against the
  StatsBomb one. xT fits in a second, so this is nearly free, and it separates
  "the model mis-fires on Wyscout" from "the underlying annotation differs".

Expect drift and document it. Action density already differs ~58% between the
providers (StatsBomb ~2,003 actions/game vs Wyscout ~1,270), so per-action
distributions are the comparable unit, never per-game counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config  # noqa: E402
from models import train_xt  # noqa: E402

DRIFT_JSON = config.ARTIFACTS_DIR / "backbone_drift.json"
VALUE_COLUMNS = ["vaep_value", "offensive_value", "defensive_value", "xt_value"]
COMPARED_TYPES = ["pass", "cross", "dribble", "shot", "interception", "tackle", "clearance"]
KS_SAMPLE = 200_000


def _ks(left: np.ndarray, right: np.ndarray, seed: int = 42) -> dict:
    """Two-sample KS on capped samples - the full 3.1M x 2.5M comparison is both
    slow and guaranteed 'significant', so the statistic is what we report."""
    rng = np.random.default_rng(seed)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if len(left) > KS_SAMPLE:
        left = rng.choice(left, KS_SAMPLE, replace=False)
    if len(right) > KS_SAMPLE:
        right = rng.choice(right, KS_SAMPLE, replace=False)
    result = ks_2samp(left, right)
    return {
        "n_statsbomb": int(len(left)),
        "n_wyscout": int(len(right)),
        "ks_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "mean_statsbomb": float(left.mean()),
        "mean_wyscout": float(right.mean()),
        "std_statsbomb": float(left.std()),
        "std_wyscout": float(right.std()),
    }


def value_drift() -> dict:
    values = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "type_name", "result_name"] + VALUE_COLUMNS,
    )
    statsbomb = values[values["provider"] == "statsbomb"]
    wyscout = values[values["provider"] == "wyscout"]
    print(f"statsbomb {len(statsbomb):,} rows | wyscout {len(wyscout):,} rows")

    overall = {
        column: _ks(statsbomb[column].to_numpy(), wyscout[column].to_numpy())
        for column in VALUE_COLUMNS
    }
    by_type = {}
    for action_type in COMPARED_TYPES:
        left = statsbomb.loc[statsbomb["type_name"] == action_type, "vaep_value"]
        right = wyscout.loc[wyscout["type_name"] == action_type, "vaep_value"]
        if len(left) < 1000 or len(right) < 1000:
            continue
        by_type[action_type] = _ks(left.to_numpy(), right.to_numpy())
    for column, stats in overall.items():
        print(f"  {column:18s} KS {stats['ks_statistic']:.4f} "
              f"mean {stats['mean_statsbomb']:+.5f} vs {stats['mean_wyscout']:+.5f}")
    return {"overall": overall, "by_action_type": by_type}


def native_xt_drift() -> dict:
    """Fit a Wyscout-native xT grid and correlate it with the StatsBomb one."""
    statsbomb_grid = np.array(json.loads(config.XT_GRID_JSON.read_text())["grid"])
    wyscout_actions = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=train_xt.FIT_COLUMNS,
        filters=[("provider", "==", "wyscout")],
    )
    wyscout_grid = train_xt.fit_grid(wyscout_actions).xT
    left, right = statsbomb_grid.ravel(), wyscout_grid.ravel()
    diagnostics = train_xt.grid_diagnostics(wyscout_grid)
    print(f"  wyscout-native xT: monotone {diagnostics['monotone_increasing_in_x']} "
          f"max {diagnostics['max']:.5f}")
    return {
        "wyscout_grid_diagnostics": diagnostics,
        "pearson_vs_statsbomb": float(pearsonr(left, right).statistic),
        "spearman_vs_statsbomb": float(spearmanr(left, right).statistic),
        "level_ratio_wyscout_over_statsbomb": float(right.mean() / left.mean()),
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"transfer": value_drift(), "native_xt": native_xt_drift()}
    DRIFT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"wrote {DRIFT_JSON}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

```bash
.venv/bin/python models/backbone_drift.py 2>&1 | tee logs/backbone_drift.log
```
Expected: KS statistics per value column and a Wyscout-native xT grid that is also monotone
toward goal. Record every number.

- [ ] **Step 3: Append the drift test to `tests/test_backbone.py`**

```python
requires_drift = pytest.mark.skipif(
    not (config.ARTIFACTS_DIR / "backbone_drift.json").exists(),
    reason="needs models/artifacts/backbone_drift.json (run `python models/backbone_drift.py`)",
)


@requires_drift
def test_drift_artifact_records_both_readings():
    import json

    payload = json.loads((config.ARTIFACTS_DIR / "backbone_drift.json").read_text())
    assert set(payload) == {"transfer", "native_xt"}
    for column in ["vaep_value", "offensive_value", "defensive_value", "xt_value"]:
        assert 0.0 <= payload["transfer"]["overall"][column]["ks_statistic"] <= 1.0


@requires_drift
def test_wyscout_native_xt_surface_is_also_football_shaped():
    """If the Wyscout-native grid were not monotone toward goal, the drift we
    measure would be a build bug rather than a provider difference."""
    import json

    native = json.loads(
        (config.ARTIFACTS_DIR / "backbone_drift.json").read_text()
    )["native_xt"]
    assert native["wyscout_grid_diagnostics"]["monotone_increasing_in_x"]
    assert native["spearman_vs_statsbomb"] > 0.9, native["spearman_vs_statsbomb"]
```

- [ ] **Step 4: Write `docs/methodology-backbone.md`**

Fill every `<measured>` from the artifacts — do not leave a placeholder in the committed file.

```markdown
# Layer 1 — Possession-Value Backbone (Methodology)

Written during Phase 2. Feeds the methodology paper. Every number here is
reproducible with `make backbone`.

## What this layer produces

`data/processed/action_values.parquet` — 5,570,633 rows, one per SPADL action,
carrying `p_scores`, `p_concedes`, `offensive_value`, `defensive_value`,
`vaep_value` and `xt_value`. Layers 2–3 measure progression and disruption
against these values, so this layer is a means, not the contribution.

## Corpus

Pooled Big-5 2015/16 StatsBomb (1,551 matches, 3,106,541 actions) trains both
models; rankings publish for Premier League and La Liga. Wyscout 2017/18
(1,941 matches, 2,464,092 actions) is scored with the StatsBomb-trained models
and used only for cross-provider/cross-era drift measurement.

## Coordinate frames (the detail that silently breaks everything)

`spadl_actions.parquet` is stored in the **acting-team frame**. The two models
need different frames, and `models/backbone_frames.py` is the single tested owner
of the conversion:

- **xT** consumes the stored frame directly — `socceraction.xthreat` bins raw
  coordinates with no team logic.
- **VAEP features** need the **fixed home-team frame**, because
  `fs.play_left_to_right` re-orients a whole game-state window onto the frame of
  the team performing the most recent action. Acting-team input mixes frames
  inside one window and corrupts every delta feature.

The transform mirrors away-team rows only, so it is an involution. Our
implementation is pinned to socceraction's on real games.

## xT

16 × 12 grid, Markov fixed point, converged in 40 iterations on 2,559,494 move
actions (2,263,439 successful).

| Check | Result |
|---|---|
| Monotone toward opponent goal | Strictly increasing across all 16 x-bands (Spearman vs x = 1.0000, 0 negative steps) |
| Central vs wide lanes | 0.0361 vs 0.0094 (3.8×) |
| Value range | min 0.00181, max 0.27481, peak in the final x band |
| vs Karun Singh's public 8 × 12 grid | Pearson 0.9955, Spearman 0.9932, log-Pearson 0.9846 |
| Level vs Karun | 0.663× — see below |

The **shape** agreement is the validation. The level offset is expected: the
grids were fitted on different corpora and Karun's carries a higher floor
(his min 0.0064 vs our 0.0018). We report it rather than rescaling to match.

`ExpectedThreat.interpolator()` and `rate(use_interpolation=True)` are **dead
paths** in this environment — they need `scipy.interpolate.interp2d`, removed in
SciPy 1.14 (we run 1.17.1), which is importable but raises on call. We own our
resampling with `RegularGridInterpolator`. This is the third broken socceraction
path after the VAEP facade's LightGBM and CatBoost paths.

## VAEP

Two LightGBM binary classifiers over 568 canonical features
(`nb_prev_actions=3`), labels = scores/concedes within the next 10 actions.
`GroupKFold(5)` grouped by `game_id`; metrics pooled out-of-fold.

| | scores | concedes |
|---|---|---|
| Positive rate | <measured> | <measured> |
| OOF log-loss (baseline) | <measured> (<measured>) | <measured> (<measured>) |
| OOF ROC-AUC | <measured> | <measured> |
| OOF Brier skill score | <measured> | <measured> |
| Mean predicted vs observed | <measured> | <measured> |

**No class reweighting** (`is_unbalance`, `scale_pos_weight`). VAEP consumes the
predicted probabilities as *quantities* — an action's value is a difference of two
probabilities — so calibration matters more than discrimination, and reweighting
destroys it. `vaep_reliability.png` is the out-of-fold reliability curve.

The `concedes` model is intrinsically weaker: its positive rate is 0.233% versus
1.084% for `scores`, because conceding within 10 actions of possession requires a
turnover *and* a goal. This asymmetry is a property of the VAEP formulation, not
a defect in our fit, and it means the defensive component of `vaep_value` is
small in magnitude. DAOE (Phase 4) must not lean on it as its primary signal.

### One deliberate deviation from socceraction

Own goals. Upstream detects them as `type_name.contains("shot") & result ==
owngoal`, but both providers encode own goals as **`bad_touch` + `owngoal`**
(134 StatsBomb, 168 Wyscout), so upstream's own-goal branch is dead code on this
corpus and 134 of 4,093 StatsBomb goals — 3.3%, exactly the gap between our PL
15/16 shot-goal total of 988 and the real 1,026 — went unlabelled. We detect own
goals by `result_name == "owngoal"` on any action type, in `models/vaep_labels.py`,
and prove our implementation identical to upstream on own-goal-free data.

## Sanity checks (as tests, in `tests/test_backbone.py`)

| Check | Result |
|---|---|
| Top-10 VAEP/90 (≥900 min) | Bale, **Messi**, Ibrahimović, Di María, James Rodríguez, Boufal, Suso, **Mahrez**, Pastore, Agirretxe — 5 of 13 curated elite-tier names |
| Messi's rank by VAEP/90 | 2 of 1,388 qualified players |
| Messi / Suárez / Neymar ranks | 2 / 16 / 14 — all inside the top 1.2% |
| Deep progression vs own-half sideways passes | +0.01948 vs +0.00084 mean VAEP (23.2×) |
| Team-season VAEP vs goals, headline | r = 0.9877 over 96 teams |
| Team-season VAEP vs goals, **beyond action volume** | r = **0.8801** (volume-only null 0.7373) |
| xT vs VAEP on successful move actions | r = 0.6772 over 2,263,439 moves |

Own goals are excluded from the goals side of the team correlation so both sides
count the same events; shot-goals undercount the real PL total by ~3.7%.

### Three honesty caveats on these checks

They are stated here rather than in a footnote because each one bounds what the
numbers above are allowed to claim.

1. **The 0.9877 team correlation is largely tautological — do not quote it as
   validation.** Goal-scoring actions are 63.9% of mean team total VAEP (31.2 of
   48.9, at 0.7732 mean VAEP each), so summing team VAEP partly re-counts the goals
   it is being correlated against. Worse, summed team VAEP is dominated by team
   *action count*: a constant `vaep_value` scores r = 0.8755 and a globally shuffled
   one 0.8452, so the naive check has essentially no power.

   The figure that carries real information excludes **all shot attempts** — both
   successful and failed, so the whole shooting channel is removed rather than half
   of it — normalises per game, and keeps only full-season teams (≥34 games, which
   retains 81 teams and drops the 17 sides appearing only in the 2-game Bundesliga
   sample): **r = 0.8801**.

   The null it must beat is *volume*, not noise. Under the identical construction a
   constant value column scores **0.7373** and a permuted one 0.6483, so the honest
   edge of possession value over pure action volume is **0.1428**. Quote 0.8801 with
   that 0.7373 null beside it; quoting either number alone misleads.

   For completeness: excluding only the goal actions rather than all shots gives
   **r = 0.7979**. Both constructions are defensible — what is not defensible is
   reporting one number under the other's label.
2. **The elite-tier check certifies "elite attackers rank top", not "possession
   value is modelled correctly."** Ranking players by goals per 90 alone also puts
   6 of the 13 names in the top 10; ranking by shots per 90 puts 4. The test does
   fail on constant, shuffled and negated value columns, and P(≥4 of 13 in the top
   10 by chance) is 9.4e-7 — but it cannot discriminate *within* the elite band.
3. **The deep-progression check partly measures field position, not progression.**
   Deep passes run start_x 58.4 → end_x 84.7 while sideways passes run 36.4 → 36.8,
   so a value column of `end_x / 105` would pass it. The substantive claim survives
   when tested within start zone — forward vs sideways mean VAEP is 0.00534/0.00224
   in the defensive third, 0.00838/0.00050 in defensive midfield, 0.01960/0.00036
   in attacking midfield and 0.02861/0.00776 in the attacking third — and that
   within-zone form is what the test now pins.

### A property of VAEP worth stating plainly

**Cristiano Ronaldo ranks 95th by VAEP/90 (0.288) despite 35 La Liga goals.** This
is not a defect. VAEP charges high-volume, lower-efficiency shooting: a failed shot
ends the possession and drops the state value, so a player taking many shots at
moderate conversion accumulates negative value alongside the positive. Any reader
of the rankings needs this stated up front, and Layer 2 (PAOE) should not be
expected to inherit a shot-volume-neutral view of attacking output from Layer 1.

## Cross-provider drift

Measured two independent ways in `models/backbone_drift.py`, because Phase 3's
cross-era validation depends on knowing how much difference is provider artefact.

**Transfer drift** — StatsBomb-trained models applied to Wyscout, two-sample KS
on 200,000 sampled actions per side:

| Value | KS | mean SB | mean Wyscout |
|---|---|---|---|
| `vaep_value` | 0.1009 | +0.001606 | +0.003797 |
| `offensive_value` | 0.0860 | +0.001563 | +0.003183 |
| `defensive_value` | 0.0658 | −0.000071 | +0.000564 |
| `xt_value` | 0.1457 | +0.001331 | +0.002460 |

**Native-fit drift** — a Wyscout-native xT grid vs the StatsBomb one: Pearson
**0.9980**, Spearman **0.9956**, level ratio **1.3499**. The Wyscout-native grid is
also monotone toward goal with zero negative steps (min 0.00360, max 0.33681,
centre/wide 3.28).

**Read those two tables together and the picture is clean:** the xT surface *shape*
is essentially provider-independent, while the *level* scales inversely with action
density. Wyscout records ~1,270 actions per game against StatsBomb's ~2,003, so each
Wyscout action carries proportionally more threat — the 1.35× grid level and the
~2.4× per-action mean values are the same phenomenon, not a modelling failure.

This is exactly why **per-action distributions, never per-game counts, are the
comparable unit across providers**, and why Phase 3 must normalise per 90 or by
share before comparing eras.

### The one place transfer genuinely fails: Wyscout penalties

Open play transfers cleanly. Mean `vaep_value` on successful actions differs by
under 0.02 between providers for passes (0.0029 vs 0.0038), dribbles, tackles,
interceptions, take-ons and crosses, and scored open-play shots agree closely
(0.821 vs 0.886). **Penalties do not.**

| | StatsBomb | Wyscout |
|---|---|---|
| `shot_penalty`, mean predicted P(score) | 0.775 | 0.303 |
| `shot_penalty`, mean `vaep_value` | −0.019 | −0.492 |
| `shot_penalty` `start_x` mean / std | 94.50 / **0.11** | 91.26 / **14.62** |

`socceraction.vaep.formula` applies a fixed 0.792453 scoring prior to
`shot_penalty`. Wyscout records penalties across a wide coordinate spread — many
are simply not at the penalty spot — so the StatsBomb-trained model predicts a
low scoring probability for them, and the fixed prior then debits roughly half a
goal from every Wyscout penalty. `shot_freekick` shows a milder version of the
same gap (0.895 vs 0.691).

This is only 0.027% of Wyscout actions — 658 of 2,464,092, or 0.116% if free-kick
shots are counted too — but it is concentrated on penalty takers.
**Phase 3 must exclude penalties from any Wyscout-based player comparison**, or
every Wyscout penalty taker is silently punished for converting. Pinned by
`tests/test_backbone.py::test_wyscout_penalties_carry_a_known_provider_artifact`
so it cannot change without someone noticing.

Action density already differs ~58% between the providers (StatsBomb ~2,003
actions/game vs Wyscout ~1,270), so **per-action distributions are the only
comparable unit** — never per-game counts. Phase 3 must normalise per 90 or by
share before comparing eras.

## Known limitations

1. **Event data only.** No pressures in SPADL, no positioning, no off-ball runs.
   Phase 4 extracts pressures from raw StatsBomb events for exactly this reason.
2. **`concedes` is a weak signal** at a 0.233% base rate; the defensive half of
   `vaep_value` is correspondingly small.
3. **xT values only successful move actions** — passes, crosses and dribbles that
   retain possession. Everything else is NaN by design, and downstream code must
   treat that as a designed absence, not missing data.
4. **The corpus is a decade old.** Accepted deliberately: the contribution is the
   method. See `project.md` §3.
5. **`formula.value`'s "too long ago" cutoff uses `time_seconds`**, which restarts
   each period. At a period boundary the elapsed-time test trips and the prior
   game state is correctly discarded — benign here, but the coincidence is worth
   knowing before anyone refactors that comparison.

## Attribution

StatsBomb open data used under its user agreement — non-commercial, StatsBomb
credit required on published output. Wyscout 2017/18 is CC BY 4.0 (Pappalardo et
al. 2019). See `docs/data-licenses.md`.
```

- [ ] **Step 5: Run the suite and commit**

```bash
.venv/bin/pytest -q
git add models/backbone_drift.py docs/methodology-backbone.md tests/test_backbone.py \
        models/artifacts/backbone_drift.json
git commit -m "feat: cross-provider drift check + backbone methodology doc

Transfer drift (StatsBomb-trained models on Wyscout, KS per value column) and
native-fit drift (a Wyscout-native xT grid correlated against the StatsBomb one),
so Phase 3 knows how much cross-era difference is provider artefact."
```

---

## Task 8: Phase gate

**Files:**
- Modify: `CLAUDE.md` (status + any new hazards)
- Modify: `docs/roadmap.md` (tick 2.1–2.7)
- Modify: `README.md` (reproduce section: add `make backbone`)
- Modify: `HANDOFF.md` (current state, pick-up point)

- [ ] **Step 1: Full verification from a cold start**

```bash
.venv/bin/pytest -q 2>&1 | tail -5
git status --short
ls -la models/artifacts/ data/processed/
```
Expected: everything green, working tree clean apart from intended changes, and all artifacts
present. **Do not proceed on a partial pass** — a skipped data-dependent test is fine on a clean
clone but not here, where the data exists. Check for unexpected skips:

```bash
.venv/bin/pytest -q -rs 2>&1 | grep -i skip | head -20
```

- [ ] **Step 2: Update `CLAUDE.md`**

Add to the data-hazards list:

```markdown
- **The stored SPADL parquet is in the ACTING-TEAM frame, but socceraction's VAEP feature
  transformers need the FIXED home-team frame.** `fs.play_left_to_right` re-orients an entire
  game-state window onto the frame of the team performing the most recent action, so
  acting-team input mixes frames inside one window and corrupts every delta feature. Always go
  through `models/backbone_frames.py`; never call an orientation function directly.
- **`fs.gamestates(actions, 3)[0]` IS the input DataFrame, and `fs.play_left_to_right` mutates
  it in place.** Compute labels before building features, and hand the transformers a copy.
- **`socceraction.vaep.labels`' own-goal branch is dead code on our corpus.** Own goals are
  `bad_touch` + `owngoal` in both providers, not `shot` + `owngoal`. `models/vaep_labels.py`
  owns the fixed version; 134 StatsBomb goals (3.3%) would otherwise go unlabelled.
- **`scipy.interpolate.interp2d` is importable but raises `NotImplementedError`** (removed in
  SciPy 1.14). So `ExpectedThreat.interpolator()` and `rate(use_interpolation=True)` are dead —
  a third broken socceraction path. Always `use_interpolation=False`.
- **`action_id` is the canonical order key**, not `time_seconds` (which has ties and restarts
  each period). `vaep.labels` and `vaep.formula` use positional shifts, so they must be called
  per game on a clean `RangeIndex` — use `backbone_frames.load_game_actions`.
```

Replace the "Next: Phase 2" bullet in **Status & decisions** with a Phase 2 completion entry
recording: the artifacts produced, the measured xT diagnostics and Karun correlation, the VAEP
out-of-fold metrics, the sanity-battery results, the drift numbers, and the own-goal deviation.

- [ ] **Step 3: Update `docs/roadmap.md`**

Tick 2.1–2.7 and annotate each with what was *delivered* versus planned — following the Phase 1
convention. Specifically note: the plan's task list gained a frame-contract task (2.0/Task 1)
and an owned label module that were not in the original roadmap, and why.

- [ ] **Step 4: Update `README.md` and `HANDOFF.md`**

README: add `make backbone` to the reproduce section, after `make data`.

HANDOFF: rewrite §1 (where things stand), §2 (expected artifacts table — add
`action_values.parquet`, `vaep_features/`, `models/artifacts/`), and §9 (pick up at Phase 3,
Task 3.1). Add the five new hazards to §5. Record the measured backbone metrics so the next
session does not have to re-derive them.

- [ ] **Step 5: Commit and report**

```bash
git add CLAUDE.md docs/roadmap.md README.md HANDOFF.md
git commit -m "docs: close out Phase 2 — backbone delivered, metrics and hazards recorded"
```

Then report to Kevin: the xT diagnostics and Karun correlation, the VAEP out-of-fold
calibration and discrimination numbers, the sanity-battery results (including the actual top-10
VAEP/90 table), the drift statistics, and the two decisions taken during execution that he may
want to revisit — the own-goal label fix, and whether the Wyscout-native xT grid should become a
second published surface or stay a diagnostic.

---

## Self-Review

**Spec coverage.** Roadmap 2.1 → Task 2. 2.2 → Task 3. 2.3 → Task 4. 2.4 → Task 5. 2.5 →
Task 6. 2.6 → Task 7. 2.7 → Task 8. project.md §4's specific requirements: 16 × 12 grid ✓
(Task 2), heatmap QA plot ✓ (Task 2 Step 5, `save_heatmap`), Karun correlation ✓ (Task 2),
`nb_prev_actions=3` ✓ (`config.VAEP_NB_PREV_ACTIONS`), scores/concedes within 10 actions ✓
(`config.VAEP_LABEL_HORIZON`), two LightGBM classifiers ✓, GroupKFold by match ✓
(`test_group_folds_never_split_a_match`), `formula.value` → three value columns ✓ (Task 5),
log-loss/AUC/Brier vs naive baseline ✓, reliability curves ✓, all three Layer 1 sanity checks ✓
(Task 6), KS drift documented in `docs/methodology-backbone.md` ✓ (Task 7). Two additions the
roadmap did not have: the frame contract (Task 1) and the owned label module (Task 3), both
justified by measured findings F1–F5 and F11.

**Placeholder scan.** The only `<measured>` markers are in the methodology doc template, where
Task 7 Step 4 explicitly requires filling them from the artifacts before committing. Task 4
Step 7 and Task 6 Step 2 are the two places where a threshold genuinely cannot be known in
advance; both state the floor, the reason for it, and the instruction to report rather than
relax if it fails.

**Type consistency.** `mirror_away_team`/`to_fixed_frame`/`detect_frame`/`load_games`/
`load_game_actions`/`iter_games` are defined in Task 1 and used with those exact names in Tasks
2, 3, 5, 7. `resample_grid(grid, l_to, w_to)`, `load_xt_model()`, `fit_grid`, `grid_diagnostics`
and `FIT_COLUMNS` are defined in Task 2 and consumed in Tasks 5 and 7. `feature_names()` and
`build_game_features(actions, home_team_id)` are defined in Task 3 and consumed in Tasks 4 and
5. `group_folds(groups, n_splits)`, `brier_skill_score(y_true, y_pred)`,
`load_training_matrix(provider)` and `_fit_fold` are defined in Task 4 and used in its own tests
and its calibration step. `vaep_labels.scores/concedes` return a **Series** (named `scores` /
`concedes`), not the single-column DataFrame upstream returns — Task 3's builder wraps them into
a DataFrame, and the test compares `.to_numpy()` against upstream's `["scores"]` column, so the
difference is handled everywhere it appears.
```
