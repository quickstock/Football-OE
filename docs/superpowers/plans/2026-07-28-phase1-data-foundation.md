# Phase 1: Environment + Data Foundation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pinned Python environment plus reproducible fetch/build scripts that turn StatsBomb and Wyscout raw data into a unified SPADL action store with team-style and player-match context tables.

**Architecture:** Raw JSON is downloaded to `data/raw/` by provider-specific fetch scripts (resumable, cached, never re-downloading an existing file). Build scripts convert raw → `data/processed/*.parquet` via socceraction's SPADL converters. Everything is driven by a config module listing target competitions so no competition IDs are hardcoded in logic. A Makefile chains the steps.

**Tech Stack:** Python 3.11 (`/opt/homebrew/bin/python3.11`), socceraction 1.5.3, statsbombpy, pandas 2.x, numpy<2, pyarrow, pytest.

## Global Constraints

- Python 3.11 only. Create the venv with `/opt/homebrew/bin/python3.11`. Never use system `python3` (3.9.6 — too old for our stack).
- Exact pins, non-negotiable (each verified in the Phase 0 audit): `socceraction==1.5.3`, `multimethod<2.0`, `numpy<2.0`. Without the `multimethod` pin, `import socceraction.spadl` raises `ImportError: cannot import name 'overload' from 'multimethod'`.
- Never use socceraction's high-level VAEP facade (`socceraction.vaep.VAEP`). Its lightgbm and catboost paths are broken with current library versions. Only the low-level API (`socceraction.vaep.features`, `.labels`, `.formula`) is permitted. This phase does not touch VAEP at all, but do not add facade imports.
- All scripts run from the repo root and must be idempotent: re-running never re-downloads an existing valid file and never corrupts existing output.
- `data/raw/` and `data/processed/` are gitignored. Never commit data files. Commit only code, tests, and docs.
- Every script takes `--help` and runs with zero required arguments (sensible defaults for the v1 target set).
- Tests must never hit the network. Network-dependent tests are marked `@pytest.mark.network` and excluded from the default run via `pytest.ini`.
- Attribution: StatsBomb data requires crediting StatsBomb on public output; Wyscout data is CC BY 4.0 (cite Pappalardo et al.). Record both in `docs/data-licenses.md`.

### Data hazards discovered in Task 5 (bind Tasks 6-7 and every later phase)

- **`team_id` and `player_id` are provider-scoped with no crosswalk.** Never group or aggregate
  across providers on an id. `game_id` ranges happen not to overlap (StatsBomb 265839-3901263,
  Wyscout 1694390-2576338) and Task 5 asserts that, but ids still mean different entities per
  provider. Always filter by `provider` first.
- **Wyscout uses `player_id == 0` as a sentinel** (16,154 rows, no nulls). A naive
  `groupby("player_id")` invents a phantom player. Filter it out explicitly wherever players are
  aggregated.
- **Action density differs ~58% between providers** (StatsBomb mean 2003 actions/game, Wyscout
  1270). Raw per-game *count* features are therefore not comparable across providers; per-90 or
  share-based normalisation is required before any cross-provider comparison.
- Use `config.GAMES_PARQUET` for the games table (added in Task 5), not a hardcoded path.

## File Structure

| File | Responsibility |
|---|---|
| `requirements.txt` | Exact dependency pins |
| `Makefile` | `venv`, `data`, `test`, `clean` targets chaining everything |
| `pytest.ini` | Test config, registers the `network` marker, default `-m "not network"` |
| `data/config.py` | Single source of truth for target competitions/seasons and all data paths |
| `data/fetch_statsbomb.py` | Downloads StatsBomb matches/events/lineups for target competitions |
| `data/fetch_wyscout.py` | Downloads + unzips the Wyscout figshare dataset |
| `models/build_spadl.py` | Raw (both providers) → unified SPADL parquet |
| `models/build_team_style.py` | SPADL → per-team-match style features |
| `models/build_player_base.py` | Raw lineups + SPADL → per-player-match minutes and positions |
| `tests/test_environment.py` | Pins and imports are correct |
| `tests/test_config.py` | Config targets match the audited coverage numbers |
| `tests/test_fetch_statsbomb.py` | Path/URL/resume logic (no network) |
| `tests/test_fetch_wyscout.py` | figshare article resolution logic (no network) |
| `tests/test_spadl.py` | SPADL schema and value-range invariants |
| `tests/test_team_style.py` | Team-style feature correctness on fixtures |
| `tests/test_player_base.py` | Minutes/position correctness on fixtures |
| `tests/fixtures/` | Small hand-built JSON fixtures for offline tests |
| `docs/data-licenses.md` | Attribution and license obligations |

---

### Task 1: Pinned environment + Makefile + test config

**Files:**
- Create: `requirements.txt`, `Makefile`, `pytest.ini`, `tests/test_environment.py`, `docs/data-licenses.md`

**Interfaces:**
- Consumes: nothing (first task).
- Produces: a `.venv` at repo root created from Python 3.11; `make test` runs pytest excluding network tests. Later tasks assume `.venv/bin/python` exists and all packages import.

- [ ] **Step 1: Write `requirements.txt`**

```
# Verified working together on Python 3.11 in the Phase 0 audit (2026-07-27).
# socceraction is dormant upstream (last release 2024-08); these pins are load-bearing.
socceraction==1.5.3
multimethod<2.0      # 2.x removed `overload`; socceraction's pandera<0.18 needs it (upstream issue #914)
numpy<2.0            # socceraction uses np.string_, removed in numpy 2 (upstream issue #898)
pandas>=2.1,<3
statsbombpy==1.21.0
pyarrow>=15
lightgbm>=4.5        # used from Phase 2 on, via the low-level VAEP API only
scikit-learn>=1.4
pytest>=8
requests>=2.31
tqdm>=4.66
```

- [ ] **Step 2: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
addopts = -m "not network" -q
markers =
    network: test requires network access (excluded by default; run with -m network)
```

- [ ] **Step 3: Write the failing environment test**

Create `tests/test_environment.py`:

```python
"""Guards the pins that Phase 0 proved load-bearing."""
import numpy as np
import pandas as pd
import pytest


def test_numpy_is_below_2():
    assert np.__version__.startswith("1."), (
        f"numpy {np.__version__} breaks socceraction (np.string_ removed in 2.x)"
    )


def test_multimethod_is_below_2():
    import multimethod
    major = int(multimethod.__version__.split(".")[0])
    assert major < 2, (
        f"multimethod {multimethod.__version__} removed `overload`; "
        "socceraction's pandera<0.18 requires it"
    )


def test_socceraction_spadl_imports():
    import socceraction.spadl as spadl
    assert hasattr(spadl, "config")


def test_socceraction_vaep_low_level_api_available():
    import socceraction.vaep.features as fs
    import socceraction.vaep.labels as lab
    import socceraction.vaep.formula as form
    assert callable(fs.gamestates)
    assert callable(lab.scores)
    assert callable(form.value)


def test_socceraction_version_is_pinned():
    import socceraction
    assert socceraction.__version__ == "1.5.3"


def test_pandas_is_2x():
    assert pd.__version__.startswith("2.")
```

- [ ] **Step 4: Write the `Makefile`**

Use tabs for recipe indentation (Make requires it).

```makefile
PYTHON := /opt/homebrew/bin/python3.11
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: venv test data clean-processed help

help:
	@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

venv: ## create the pinned virtualenv
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -r requirements.txt
	$(PY) -c "import socceraction.spadl; print('socceraction OK')"

test: ## run the offline test suite
	$(VENV)/bin/pytest

data: ## fetch raw data and build all processed tables
	$(PY) data/fetch_statsbomb.py
	$(PY) data/fetch_wyscout.py
	$(PY) models/build_spadl.py
	$(PY) models/build_team_style.py
	$(PY) models/build_player_base.py

clean-processed: ## delete derived tables, keep raw downloads
	rm -rf data/processed
```

- [ ] **Step 5: Create the venv and verify the tests pass**

Run:
```bash
make venv
make test
```
Expected: `socceraction OK` from the venv step, then all `tests/test_environment.py` tests pass. If `import socceraction.spadl` fails with the `multimethod` ImportError, the pin in `requirements.txt` is wrong — fix it, do not work around it in code.

- [ ] **Step 6: Write `docs/data-licenses.md`**

```markdown
# Data licenses and attribution

## StatsBomb open data
Source: https://github.com/hudl/open-data (formerly statsbomb/open-data; the old URL redirects).
Governed by the "StatsBomb Public Data User Agreement" (`LICENSE.pdf` in that repo).

Binding obligations:
- **Clause 1.2.2 — no commercial exploitation** of the data or of any analysis derived from it.
- **Clause 1.4 — attribution**: any published analysis must credit the StatsBomb brand logo.
- Public sharing of analysis IS permitted ("may be shared publicly").

Consequence for this project: Football OE ships as a free public research tool with StatsBomb
attribution displayed. If it is ever monetized, the StatsBomb-derived portion must be retrained
on non-restrictive data or covered by a commercial license.

## Wyscout public dataset (2017/18 Big-5 + WC2018 + Euro2016)
Source: figshare collection 4415000. License: **CC BY 4.0** (verified on the `Events` article,
id 7770599, `events.zip`) — commercial use permitted with attribution.

Citation:
> Pappalardo, L., Cintia, P., Rossi, A., Massucco, E., Ferragina, P., Pedreschi, D., &
> Giannotti, F. (2019). A public data set of spatio-temporal match events in soccer competitions.
> Scientific Data, 6(1), 236.
```

- [ ] **Step 7: Commit**

```bash
git add requirements.txt Makefile pytest.ini tests/test_environment.py docs/data-licenses.md
git commit -m "build: pinned python 3.11 environment, make targets, license docs"
```

---

### Task 2: Data config module

**Files:**
- Create: `data/config.py`, `tests/test_config.py`, `data/__init__.py` (empty), `models/__init__.py` (empty)

**Interfaces:**
- Consumes: nothing.
- Produces — every later task imports these:
  - `RAW_DIR`, `PROCESSED_DIR`, `STATSBOMB_RAW`, `WYSCOUT_RAW`, `ARTIFACTS_DIR`: `pathlib.Path`
  - `STATSBOMB_TARGETS: list[CompetitionTarget]` where `CompetitionTarget` is a dataclass with fields `competition_name: str`, `season_name: str`, `expected_matches: int`
  - `WYSCOUT_ARTICLES: dict[str, int]` mapping name → figshare article id
  - `SPADL_PARQUET`, `TEAM_STYLE_PARQUET`, `PLAYER_BASE_PARQUET`: `pathlib.Path`
  - `BACKBONE_POOL: list[CompetitionTarget]` — the subset used to train the Layer-1 backbone

- [ ] **Step 1: Write the failing config test**

Create `tests/test_config.py`. Expected match counts come from the Phase 0 audit
(`data/audit_output/statsbomb_audit.json`) and are load-bearing regression guards:

```python
from data import config


def test_backbone_pool_is_big5_201516():
    seasons = {t.season_name for t in config.BACKBONE_POOL}
    assert seasons == {"2015/2016"}
    names = {t.competition_name for t in config.BACKBONE_POOL}
    assert names == {
        "Premier League", "La Liga", "Serie A", "Ligue 1", "1. Bundesliga",
    }


def test_backbone_pool_expected_size_matches_audit():
    # Audited 2026-07-27: PL 380 + La Liga 380 + Serie A 380 + Ligue 1 377 + Bundesliga 34
    assert sum(t.expected_matches for t in config.BACKBONE_POOL) == 1551


def test_ranking_leagues_are_full_seasons():
    pl = [t for t in config.STATSBOMB_TARGETS
          if t.competition_name == "Premier League" and t.season_name == "2015/2016"]
    ll = [t for t in config.STATSBOMB_TARGETS
          if t.competition_name == "La Liga" and t.season_name == "2015/2016"]
    assert pl[0].expected_matches == 380
    assert ll[0].expected_matches == 380


def test_wyscout_articles_include_events_and_matches():
    assert config.WYSCOUT_ARTICLES["events"] == 7770599
    assert config.WYSCOUT_ARTICLES["matches"] == 7770422


def test_paths_are_under_repo_data_dir():
    assert config.STATSBOMB_RAW.parts[-3:] == ("data", "raw", "statsbomb")
    assert config.SPADL_PARQUET.suffix == ".parquet"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'data.config'` (or ImportError).

- [ ] **Step 3: Write `data/config.py`**

```python
"""Single source of truth for data targets and paths.

Competition/season names are matched against StatsBomb's competitions.json rather
than hardcoding numeric ids, so a repo-side id change cannot silently break us.
Expected match counts are the Phase 0 audited values and act as fetch assertions.
"""
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
STATSBOMB_RAW = RAW_DIR / "statsbomb"
WYSCOUT_RAW = RAW_DIR / "wyscout"

SPADL_PARQUET = PROCESSED_DIR / "spadl_actions.parquet"
TEAM_STYLE_PARQUET = PROCESSED_DIR / "team_style.parquet"
PLAYER_BASE_PARQUET = PROCESSED_DIR / "player_match_base.parquet"

STATSBOMB_OPEN_DATA_BASE = (
    "https://raw.githubusercontent.com/hudl/open-data/master/data"
)


@dataclass(frozen=True)
class CompetitionTarget:
    competition_name: str
    season_name: str
    expected_matches: int


# Big-5 2015/16: the balanced pool the possession-value backbone trains on.
BACKBONE_POOL = [
    CompetitionTarget("Premier League", "2015/2016", 380),
    CompetitionTarget("La Liga", "2015/2016", 380),
    CompetitionTarget("Serie A", "2015/2016", 380),
    CompetitionTarget("Ligue 1", "2015/2016", 377),
    CompetitionTarget("1. Bundesliga", "2015/2016", 34),
]

# Everything we download. Currently identical to the backbone pool: PL and La Liga
# 2015/16 are also the two leagues we publish rankings for. The Barcelona-heavy
# La Liga 2004-2021 archive is deliberately NOT fetched for v1 — it would bias the
# value surface toward one team's style.
STATSBOMB_TARGETS = list(BACKBONE_POOL)

# Leagues we publish player rankings for.
RANKING_TARGETS = [
    CompetitionTarget("Premier League", "2015/2016", 380),
    CompetitionTarget("La Liga", "2015/2016", 380),
]

# figshare article ids, verified live 2026-07-28 (collection 4415000, CC BY 4.0).
WYSCOUT_ARTICLES = {
    "events": 7770599,
    "matches": 7770422,
    "players": 7765196,
    "teams": 7765310,
    "competitions": 7765316,
    "event_id_mapping": 11743836,
    "tag_id_mapping": 11743818,
}
```

- [ ] **Step 4: Create the empty package markers**

```bash
touch data/__init__.py models/__init__.py
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add data/__init__.py data/config.py models/__init__.py tests/test_config.py
git commit -m "feat: data config module with audited competition targets"
```

---

### Task 3: StatsBomb fetch script

**Files:**
- Create: `data/fetch_statsbomb.py`, `tests/test_fetch_statsbomb.py`

**Interfaces:**
- Consumes: `data.config` (`STATSBOMB_TARGETS`, `STATSBOMB_RAW`, `STATSBOMB_OPEN_DATA_BASE`, `CompetitionTarget`).
- Produces:
  - `resolve_targets(competitions: list[dict], targets: list[CompetitionTarget]) -> list[dict]` — pure function, returns the matching competition dicts from competitions.json. Raises `ValueError` naming the target if one is not found.
  - `local_path(kind: str, ident) -> Path` where `kind` in `{"competitions", "matches", "events", "lineups"}`.
  - On-disk layout after a run: `data/raw/statsbomb/competitions.json`, `matches/{competition_id}/{season_id}.json`, `events/{match_id}.json`, `lineups/{match_id}.json` — mirroring the upstream repo so socceraction's local loader can read it directly.

- [ ] **Step 1: Write the failing test**

Create `tests/test_fetch_statsbomb.py`:

```python
import json
import pytest
from data import config
from data import fetch_statsbomb as fs

COMPETITIONS_FIXTURE = [
    {"competition_id": 2, "season_id": 27, "competition_name": "Premier League",
     "season_name": "2015/2016"},
    {"competition_id": 11, "season_id": 27, "competition_name": "La Liga",
     "season_name": "2015/2016"},
    {"competition_id": 11, "season_id": 90, "competition_name": "La Liga",
     "season_name": "2020/2021"},
]


def test_resolve_targets_picks_exact_competition_and_season():
    targets = [config.CompetitionTarget("La Liga", "2015/2016", 380)]
    got = fs.resolve_targets(COMPETITIONS_FIXTURE, targets)
    assert len(got) == 1
    assert got[0]["competition_id"] == 11
    assert got[0]["season_id"] == 27


def test_resolve_targets_raises_naming_the_missing_target():
    targets = [config.CompetitionTarget("Eredivisie", "2015/2016", 306)]
    with pytest.raises(ValueError, match="Eredivisie"):
        fs.resolve_targets(COMPETITIONS_FIXTURE, targets)


def test_local_path_mirrors_upstream_layout():
    assert fs.local_path("events", 12345).name == "12345.json"
    assert fs.local_path("events", 12345).parent.name == "events"
    p = fs.local_path("matches", (11, 27))
    assert p.name == "27.json" and p.parent.name == "11"


def test_is_complete_rejects_empty_and_truncated_files(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{"a": 1}]))
    empty = tmp_path / "empty.json"
    empty.write_text("")
    truncated = tmp_path / "truncated.json"
    truncated.write_text('[{"a": 1}')
    assert fs.is_complete(good)
    assert not fs.is_complete(empty)
    assert not fs.is_complete(truncated)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_fetch_statsbomb.py -v`
Expected: FAIL — `No module named 'data.fetch_statsbomb'`.

- [ ] **Step 3: Implement `data/fetch_statsbomb.py`**

Requirements the code must satisfy:
- `is_complete(path)` returns True only if the file exists, is non-empty, and parses as JSON. This is what makes the script resumable and safe after an interrupted run.
- Download with `requests`, `timeout=120`, and a descriptive `User-Agent`. Retry up to 3 times with backoff on network errors; raise after that.
- Write atomically: download to `path.with_suffix(".tmp")`, then `os.replace`. A killed process must never leave a half-written JSON that `is_complete` would accept.
- Parallelise per-match downloads with `ThreadPoolExecutor(max_workers=8)` and a `tqdm` progress bar. Do not exceed 8 — be a good citizen.
- After fetching each competition-season, assert the match count equals `target.expected_matches`; on mismatch, print a loud warning naming the target with both numbers (do not raise — upstream may legitimately add matches, and the test suite guards the audited values).
- `main()` parses `--targets-all` (default: use `config.STATSBOMB_TARGETS`) and `--dry-run` (print what would be downloaded and exit). Print a final summary: matches, events files, lineups files, total MB.

```python
def resolve_targets(competitions, targets):
    """Map (competition_name, season_name) pairs onto competitions.json entries."""
    index = {(c["competition_name"], c["season_name"]): c for c in competitions}
    resolved = []
    for t in targets:
        key = (t.competition_name, t.season_name)
        if key not in index:
            raise ValueError(
                f"target not found in competitions.json: {t.competition_name} {t.season_name}"
            )
        resolved.append(index[key])
    return resolved
```

- [ ] **Step 4: Run the offline tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fetch_statsbomb.py -v`
Expected: 4 PASS.

- [ ] **Step 5: Verify the real fetch works on a small slice**

Run:
```bash
.venv/bin/python data/fetch_statsbomb.py --dry-run
```
Expected: lists 5 competition-seasons totalling 1551 expected matches, downloads nothing.

Then fetch the Bundesliga slice only (34 matches — the cheapest real end-to-end proof). Add a
temporary `--only "1. Bundesliga"` filter if the script does not already support one, and keep it:
it is genuinely useful.

```bash
.venv/bin/python data/fetch_statsbomb.py --only "1. Bundesliga"
ls data/raw/statsbomb/events | wc -l
```
Expected: 34 event files, and re-running the command re-downloads nothing (all skipped).

- [ ] **Step 6: Commit**

```bash
git add data/fetch_statsbomb.py tests/test_fetch_statsbomb.py
git commit -m "feat: resumable StatsBomb open-data fetch script"
```

- [ ] **Step 7: Kick off the full fetch in the background**

Run (it takes a while; later tasks need the data):
```bash
nohup .venv/bin/python data/fetch_statsbomb.py > /tmp/sb_fetch.log 2>&1 &
```
Report in your task report that the full fetch is running and that `tail /tmp/sb_fetch.log`
shows progress. Do not block on it.

---

### Task 4: Wyscout fetch script

**Files:**
- Create: `data/fetch_wyscout.py`, `tests/test_fetch_wyscout.py`

**Interfaces:**
- Consumes: `data.config` (`WYSCOUT_ARTICLES`, `WYSCOUT_RAW`).
- Produces:
  - `figshare_files(article_id: int) -> list[dict]` — hits `https://api.figshare.com/v2/articles/{id}`, returns the `files` list (each has `name`, `download_url`, `size`).
  - `download_article(article_id: int, dest_dir: Path) -> list[Path]` — downloads every file, unzipping any `.zip` in place and removing the archive afterwards.
  - On-disk result: `data/raw/wyscout/events/events_England.json` etc. (the zip expands to per-competition JSON files), plus `matches_*.json`, `players.json`, `teams.json`, `competitions.json`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_fetch_wyscout.py`:

```python
import json
import zipfile
import pytest
from data import fetch_wyscout as fw


def test_parse_files_response_extracts_name_and_url():
    payload = {
        "title": "Events",
        "license": {"name": "CC BY 4.0"},
        "files": [{"name": "events.zip", "download_url": "https://x/events.zip",
                   "size": 77000000}],
    }
    files = fw.parse_files_response(payload)
    assert files[0]["name"] == "events.zip"
    assert files[0]["download_url"] == "https://x/events.zip"


def test_parse_files_response_rejects_non_cc_by_license():
    payload = {"title": "Events", "license": {"name": "All rights reserved"},
               "files": [{"name": "e.zip", "download_url": "u", "size": 1}]}
    with pytest.raises(ValueError, match="license"):
        fw.parse_files_response(payload)


def test_unzip_in_place_expands_and_removes_archive(tmp_path):
    inner = tmp_path / "events_England.json"
    inner.write_text(json.dumps([{"eventId": 8}]))
    archive = tmp_path / "events.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(inner, arcname="events_England.json")
    inner.unlink()

    fw.unzip_in_place(archive)

    assert (tmp_path / "events_England.json").exists()
    assert not archive.exists()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_fetch_wyscout.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `data/fetch_wyscout.py`**

Requirements:
- `parse_files_response(payload)` asserts the license name contains `"CC BY"` and raises `ValueError` mentioning "license" otherwise. This is a real guard: if figshare's terms ever change, we must not silently ingest data we cannot use commercially.
- Skip any file already present on disk with the expected size (resumable).
- Stream downloads in 1 MB chunks with a `tqdm` bar (events.zip is 77 MB).
- `unzip_in_place(archive)` extracts into the archive's parent directory then deletes the archive.
- `main()` iterates `config.WYSCOUT_ARTICLES`, writes into `config.WYSCOUT_RAW`, and prints a summary listing each downloaded file with its size.

- [ ] **Step 4: Run the offline tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fetch_wyscout.py -v`
Expected: 3 PASS.

- [ ] **Step 5: Run the real fetch and verify**

Run:
```bash
.venv/bin/python data/fetch_wyscout.py
ls data/raw/wyscout/
.venv/bin/python -c "
import json, glob
for f in sorted(glob.glob('data/raw/wyscout/events*.json')):
    print(f, len(json.load(open(f))))
"
```
Expected: per-competition event files present; England should have roughly 640k events across
380 matches. Record the actual counts in your report.

- [ ] **Step 6: Commit**

```bash
git add data/fetch_wyscout.py tests/test_fetch_wyscout.py
git commit -m "feat: Wyscout figshare fetch script with license guard"
```

---

### Task 5: SPADL build

**Files:**
- Create: `models/build_spadl.py`, `tests/test_spadl.py`

**Interfaces:**
- Consumes: `data.config`; raw data from Tasks 3-4; socceraction's loaders.
- Produces: `data/processed/spadl_actions.parquet` with one row per action and these columns —
  `game_id`, `original_event_id`, `period_id`, `time_seconds`, `team_id`, `player_id`,
  `start_x`, `start_y`, `end_x`, `end_y`, `type_id`, `type_name`, `result_id`, `result_name`,
  `bodypart_id`, `bodypart_name`, `action_id`, plus `provider` (`"statsbomb"` | `"wyscout"`),
  `competition_name`, `season_name`.
  Also produces `games` metadata parquet at `data/processed/games.parquet` with `game_id`,
  `home_team_id`, `away_team_id`, `competition_name`, `season_name`, `game_date`, `provider`.
- Later tasks read `SPADL_PARQUET` and `data/processed/games.parquet`. Coordinates are SPADL
  standard: pitch 105×68, `start_x` in [0, 105] with the acting team always attacking +x.

- [ ] **Step 1: Write the failing schema/invariant test**

Create `tests/test_spadl.py`. These run against the built parquet and are skipped if it is
absent, so the suite stays green before the build has run:

```python
import pytest
import pandas as pd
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


@pytest.fixture(scope="module")
def actions():
    return pd.read_parquet(config.SPADL_PARQUET)


def test_schema_has_required_columns(actions):
    assert REQUIRED_COLUMNS.issubset(set(actions.columns))


def test_coordinates_are_within_spadl_pitch(actions):
    assert actions["start_x"].between(0, 105).all()
    assert actions["start_y"].between(0, 68).all()
    finite_end = actions.dropna(subset=["end_x", "end_y"])
    assert finite_end["end_x"].between(0, 105).all()
    assert finite_end["end_y"].between(0, 68).all()


def test_actions_per_game_in_plausible_range(actions):
    per_game = actions.groupby("game_id").size()
    assert per_game.between(800, 2400).all(), (
        f"implausible action counts: min={per_game.min()}, max={per_game.max()}"
    )


def test_action_types_include_core_progression_and_defensive_types(actions):
    types = set(actions["type_name"].unique())
    assert {"pass", "dribble", "shot", "tackle", "interception", "clearance"} <= types


def test_no_duplicate_actions_within_game(actions):
    assert not actions.duplicated(subset=["game_id", "action_id"]).any()


def test_both_providers_present_when_both_fetched(actions):
    """Both providers must contribute rows. A weak `"statsbomb" in providers`
    assertion would let a silently-zeroed Wyscout pass forever — Wyscout raw data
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
    sb = actions[actions["provider"] == "statsbomb"]
    counts = sb.groupby(["competition_name", "season_name"])["game_id"].nunique()
    pl = counts.get(("Premier League", "2015/2016"))
    if pl is not None:
        assert pl == 380
```

- [ ] **Step 2: Run the test to verify it skips (not fails)**

Run: `.venv/bin/pytest tests/test_spadl.py -v`
Expected: all tests SKIPPED with the "not built yet" reason. That is the correct pre-build state.

- [ ] **Step 3: Implement `models/build_spadl.py`**

Requirements:
- StatsBomb: use `socceraction.data.statsbomb.StatsBombLoader(getter="local", root=str(config.STATSBOMB_RAW))`. For each target competition-season, get `games`, then per game load `events` and call `socceraction.spadl.statsbomb.convert_to_actions(events, home_team_id)`.
- Wyscout: use `socceraction.data.wyscout.PublicWyscoutLoader(root=str(config.WYSCOUT_RAW))` and `socceraction.spadl.wyscout.convert_to_actions`. Task 4 already flattened the raw layout specifically so this loader reads it directly, and proved the loader works against it — so a failure here is a real bug, not an expected fallback. **Do not swallow Wyscout failures**: if the loader errors, fail loudly with the actual exception. The build must produce rows for BOTH providers; `tests/test_spadl.py` asserts exactly that, so a warn-and-skip path would only convert a loud failure into a test failure. Report per-provider game and action counts.
- Add `type_name`, `result_name`, `bodypart_name` via `socceraction.spadl.config` id→name maps (`actiontypes`, `results`, `bodyparts`) — downstream code reads names, not raw ids.
- Call `socceraction.spadl.play_left_to_right(actions, home_team_id)` so every action is oriented with the acting team attacking +x. This is required for the zone/progression logic in later phases; without it, coordinates are meaningless across teams.
- Write with `pyarrow`, `index=False`. Print per-competition game/action counts.
- Skip games whose actions are already present when `--resume` is passed; default is a full rebuild.

- [ ] **Step 4: Run the build**

Run (only after the Task 3 background fetch has finished — check `tail /tmp/sb_fetch.log`):
```bash
.venv/bin/python models/build_spadl.py
```
Expected: prints per-competition counts; writes `data/processed/spadl_actions.parquet` and
`data/processed/games.parquet`.

- [ ] **Step 5: Run the tests to verify they now pass**

Run: `.venv/bin/pytest tests/test_spadl.py -v`
Expected: all PASS (no longer skipped). If `test_actions_per_game_in_plausible_range` fails,
report the actual min/max in your report rather than widening the bounds to force a pass.

- [ ] **Step 6: Commit**

```bash
git add models/build_spadl.py tests/test_spadl.py
git commit -m "feat: unified SPADL build for StatsBomb and Wyscout"
```

---

### Task 6: Team-style features

**Files:**
- Create: `models/build_team_style.py`, `tests/test_team_style.py`

**Interfaces:**
- Consumes: `data/processed/spadl_actions.parquet`, `data/processed/games.parquet`.
- Produces: `data/processed/team_style.parquet`, one row per `(game_id, team_id)` with columns
  `game_id`, `team_id`, `opponent_team_id`, `competition_name`, `season_name`, `possession_share`,
  `field_tilt`, `ppda`, `block_height`, `passes`, `final_third_passes`, `def_actions`.
- Pure functions later phases and tests reuse:
  - `possession_share(actions, team_id) -> float` — team's share of all passes+dribbles in the game.
  - `field_tilt(actions, team_id) -> float` — team's share of both teams' final-third (x > 70) passes.
  - `ppda(actions, team_id, opponent_id) -> float` — opponent passes in their own 60% of the
    pitch (x < 63 from the opponent's perspective) divided by the team's defensive actions in
    that same area. Returns `float("nan")` when the team has zero defensive actions there.
  - `block_height(actions, team_id) -> float` — mean `start_x` of the team's defensive actions,
    in that team's left-to-right frame.
- Defensive action types for this module: `{"tackle", "interception", "clearance", "foul", "keeper_save"}` plus `pressure` if present. StatsBomb SPADL does not emit a `pressure` action type (pressures live in raw events, handled in Phase 4), so the set is those five.

- [ ] **Step 1: Write the failing unit test on fixtures**

Create `tests/test_team_style.py`. Build a tiny synthetic action frame so the maths is
verifiable by hand:

```python
import pandas as pd
import numpy as np
from models import build_team_style as bts


def make_actions():
    """8 actions: team 1 has 3 passes (1 in final third), team 2 has 3 passes (0 final third),
    team 1 has 2 tackles at x=30 and x=50."""
    rows = [
        (1, "pass", 10.0), (1, "pass", 50.0), (1, "pass", 80.0),
        (2, "pass", 20.0), (2, "pass", 40.0), (2, "pass", 60.0),
        (1, "tackle", 30.0), (1, "tackle", 50.0),
    ]
    return pd.DataFrame(
        [{"game_id": 1, "team_id": t, "type_name": ty, "start_x": x, "start_y": 34.0}
         for t, ty, x in rows]
    )


def test_possession_share_counts_passes_and_dribbles():
    a = make_actions()
    assert bts.possession_share(a, 1) == pytest.approx(3 / 6)
    assert bts.possession_share(a, 2) == pytest.approx(3 / 6)


def test_field_tilt_uses_final_third_passes_only():
    a = make_actions()
    # team 1 has the only final-third pass (x=80 > 70)
    assert bts.field_tilt(a, 1) == pytest.approx(1.0)
    assert bts.field_tilt(a, 2) == pytest.approx(0.0)


def test_block_height_is_mean_x_of_defensive_actions():
    a = make_actions()
    assert bts.block_height(a, 1) == pytest.approx(40.0)


def test_block_height_is_nan_without_defensive_actions():
    a = make_actions()
    assert np.isnan(bts.block_height(a, 2))


def test_ppda_is_nan_when_no_defensive_actions_in_zone():
    a = make_actions()
    assert np.isnan(bts.ppda(a, 2, 1))


def test_shares_sum_to_one_across_the_two_teams():
    a = make_actions()
    assert bts.possession_share(a, 1) + bts.possession_share(a, 2) == pytest.approx(1.0)
```

Add `import pytest` at the top.

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_team_style.py -v`
Expected: FAIL — `No module named 'models.build_team_style'`.

- [ ] **Step 3: Implement `models/build_team_style.py`**

Implement the pure functions exactly as specified in the Interfaces block, then a `main()` that
groups the SPADL parquet by game, computes both teams' rows, and writes
`config.TEAM_STYLE_PARQUET`. Keep the pure functions free of I/O so the tests above stay fast.

Note on frames: `play_left_to_right` (applied in Task 5) puts every action in the *acting*
team's attacking frame. So for a defensive action by team A at `start_x = 30`, that 30 is
measured from A's own goal. `block_height` therefore needs no further transformation. For
`ppda`, the opponent's passes are already in the opponent's own frame, so "opponent's own 60%"
is `start_x < 63` on the opponent's rows, and the team's defensive actions in that area are
`start_x > 105 - 63 = 42` on the team's rows. Document this in a comment — it is the single
easiest thing to get backwards.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/pytest tests/test_team_style.py -v`
Expected: 6 PASS.

- [ ] **Step 5: Build and sanity-check against known 2015/16 teams**

Run:
```bash
.venv/bin/python models/build_team_style.py
.venv/bin/python -c "
import pandas as pd
from data import config
df = pd.read_parquet(config.TEAM_STYLE_PARQUET)
g = pd.read_parquet(config.PROCESSED_DIR / 'games.parquet')
print(df.groupby('team_id')[['possession_share','field_tilt','ppda','block_height']].mean().describe())
"
```
Expected: `possession_share` centred near 0.5 with a spread (Barcelona/Bayern high, relegation
sides low), `field_tilt` in (0, 1), `block_height` in roughly (30, 70). Report the actual
extremes. Do not attempt to map team ids to names here — that comes with the player base task.

- [ ] **Step 6: Commit**

```bash
git add models/build_team_style.py tests/test_team_style.py
git commit -m "feat: per-team-match style features (possession, tilt, PPDA, block height)"
```

---

### Task 7: Player-match base table

**Files:**
- Create: `models/build_player_base.py`, `tests/test_player_base.py`

**Interfaces:**
- Consumes: raw StatsBomb lineups (`data/raw/statsbomb/lineups/{match_id}.json`), raw events for
  substitution timing, `data/processed/games.parquet`.
- Produces: `data/processed/player_match_base.parquet`, one row per `(game_id, player_id)` with
  `game_id`, `player_id`, `player_name`, `team_id`, `team_name`, `competition_name`,
  `season_name`, `minutes`, `primary_position`, `position_group`, `is_starter`.
- `position_group` maps StatsBomb's detailed positions onto six groups via a module-level dict
  `POSITION_GROUPS`: `GK`, `CB`, `FB` (full/wing backs), `CM` (all central midfield incl.
  defensive/attacking), `W` (wingers/wide attacking mids), `CF`. Later phases condition on
  `position_group` for coarse comparisons and `primary_position` for fine ones.
- `minutes` comes from StatsBomb lineup `positions[].from`/`.to` timespans (the Phase 0 audit
  confirmed these are present in every sampled match), summing all spells. A player with
  `to: null` played until the final whistle — use the match's last event time.

- [ ] **Step 1: Write the failing test on a lineup fixture**

Create `tests/fixtures/lineup_sample.json` with two players — one who played the full 90 and one
substituted at 60' — and `tests/test_player_base.py`:

```python
import json
from pathlib import Path
from models import build_player_base as bpb

FIXTURE = Path(__file__).parent / "fixtures" / "lineup_sample.json"


def test_minutes_from_timespans_full_match():
    spans = [{"from": "00:00", "to": None}]
    assert bpb.minutes_from_spans(spans, match_end_minute=94) == 94


def test_minutes_from_timespans_substituted_player():
    spans = [{"from": "00:00", "to": "60:00"}]
    assert bpb.minutes_from_spans(spans, match_end_minute=94) == 60


def test_minutes_sums_multiple_spells():
    spans = [{"from": "00:00", "to": "20:00"}, {"from": "30:00", "to": "45:00"}]
    assert bpb.minutes_from_spans(spans, match_end_minute=94) == 35


def test_position_group_maps_detailed_positions():
    assert bpb.position_group("Left Center Back") == "CB"
    assert bpb.position_group("Right Wing Back") == "FB"
    assert bpb.position_group("Center Defensive Midfield") == "CM"
    assert bpb.position_group("Left Wing") == "W"
    assert bpb.position_group("Center Forward") == "CF"
    assert bpb.position_group("Goalkeeper") == "GK"


def test_position_group_raises_on_unknown_position():
    import pytest
    with pytest.raises(KeyError):
        bpb.position_group("Sweeper Keeper Libero")


def test_parse_lineup_extracts_players_with_positions():
    lineup = json.loads(FIXTURE.read_text())
    rows = bpb.parse_lineup(lineup, game_id=1, match_end_minute=94)
    assert len(rows) == 2
    by_name = {r["player_name"]: r for r in rows}
    starter = by_name["Full Match Player"]
    assert starter["minutes"] == 94
    assert starter["is_starter"] is True
    sub = by_name["Substituted Player"]
    assert sub["minutes"] == 60
```

Write the fixture to match: a single team object with `team_id`, `team_name`, and a `lineup`
list of two players, each with `player_id`, `player_name`, and `positions` carrying
`position` / `from` / `to` / `start_reason`.

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_player_base.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `models/build_player_base.py`**

Requirements:
- `minutes_from_spans(spans, match_end_minute)` parses `"MM:SS"` (may exceed 90, e.g. `"94:30"`), treats `to: None` as `match_end_minute`, sums spells, returns an int (round to nearest minute).
- `POSITION_GROUPS` covers **all 25 StatsBomb positions**. Derive the full list from the fetched data rather than guessing:
  ```bash
  .venv/bin/python -c "
  import json, glob, collections
  c = collections.Counter()
  for f in glob.glob('data/raw/statsbomb/lineups/*.json')[:200]:
      for team in json.load(open(f)):
          for p in team['lineup']:
              for pos in p.get('positions', []):
                  c[pos['position']] += 1
  for k, v in sorted(c.items()): print(f'{v:6d}  {k}')
  "
  ```
  Map every name that appears. `position_group` raises `KeyError` on an unmapped position — fail
  fast rather than silently bucketing a real position as "other".
- `primary_position` is the position the player spent the most minutes in.
- `parse_lineup(lineup_json, game_id, match_end_minute)` returns a list of row dicts. `is_starter` is True when a spell starts at `"00:00"`.
- `main()` walks every game in `games.parquet` with `provider == "statsbomb"`, reads its lineup file, derives `match_end_minute` from the game's last SPADL action time (`time_seconds` of the final period / 60, plus period offsets), and writes the parquet.
- Skip games whose lineup file is missing, warning once with a count at the end.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/pytest tests/test_player_base.py -v`
Expected: 7 PASS.

- [ ] **Step 5: Build and verify reconciliation**

Run:
```bash
.venv/bin/python models/build_player_base.py
.venv/bin/python -c "
import pandas as pd
from data import config
df = pd.read_parquet(config.PLAYER_BASE_PARQUET)
print('rows:', len(df), 'games:', df.game_id.nunique(), 'players:', df.player_id.nunique())
print(df.position_group.value_counts())
per_team = df.groupby(['game_id','team_id']).minutes.sum()
print('team-minutes per game — describe:'); print(per_team.describe())
print('position coverage:', 1 - df.primary_position.isna().mean())
"
```
Expected: team-minutes per game clusters near 990-1050 (11 players × ~90, plus stoppage and
substitution overlap), position coverage 1.0, all six position groups populated. Report actual
numbers; if team-minutes are wildly off (e.g. ~500 or ~2000), the span parsing is wrong — fix it
rather than reporting success.

- [ ] **Step 6: Add the reconciliation as a real test**

Append to `tests/test_player_base.py`:

```python
import pytest
import pandas as pd
from data import config


@pytest.mark.skipif(
    not config.PLAYER_BASE_PARQUET.exists(),
    reason="player base not built yet (run: make data)",
)
def test_team_minutes_per_game_are_plausible():
    df = pd.read_parquet(config.PLAYER_BASE_PARQUET)
    per_team = df.groupby(["game_id", "team_id"]).minutes.sum()
    # 11 players x ~90 min, plus stoppage time and sub overlap
    assert per_team.between(950, 1150).all(), (
        f"implausible team minutes: min={per_team.min()}, max={per_team.max()}"
    )


@pytest.mark.skipif(
    not config.PLAYER_BASE_PARQUET.exists(),
    reason="player base not built yet (run: make data)",
)
def test_every_player_match_has_a_position_group():
    df = pd.read_parquet(config.PLAYER_BASE_PARQUET)
    assert df.position_group.notna().all()
    assert set(df.position_group.unique()) <= {"GK", "CB", "FB", "CM", "W", "CF"}
```

Run: `.venv/bin/pytest tests/test_player_base.py -v`
Expected: 9 PASS.

- [ ] **Step 7: Commit**

```bash
git add models/build_player_base.py tests/test_player_base.py tests/fixtures/lineup_sample.json
git commit -m "feat: player-match base table with minutes and position groups"
```

---

## Phase 1 exit criteria

- `make test` green (offline suite).
- `make data` reproduces every artifact from a clean `data/` directory.
- `data/processed/` contains `spadl_actions.parquet`, `games.parquet`, `team_style.parquet`,
  `player_match_base.parquet`.
- StatsBomb game counts match the Phase 0 audit (PL 2015/16 = 380, La Liga 2015/16 = 380).
