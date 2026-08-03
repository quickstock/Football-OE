"""Resumable fetch of StatsBomb open data.

Downloads competitions.json plus, for each competition-season in
``data.config.STATSBOMB_TARGETS``, its matches/events/lineups files —
mirroring the upstream github.com/hudl/open-data (formerly statsbomb/open-data)
directory layout so socceraction's ``StatsBombLoader(getter="local", root=...)``
can read this tree directly with no reshaping.

Idempotent and resumable: every file is written atomically (temp file +
os.replace) and skipped on a re-run if already complete (exists, non-empty,
valid JSON). A killed process can never leave a half-written file that a
later run would mistake for done, and re-running never re-downloads what's
already there.

Resilient to per-file failures: a single match's events/lineups download (or
a whole competition-season's matches.json) failing after exhausting retries
is recorded, not fatal — every remaining match and competition-season is
still attempted. At the end, a summary of any failures is printed (capped at
FAILURE_SUMMARY_LIMIT lines) and the process exits non-zero if anything
failed, so `make data` / CI can tell a clean run from a partial one. Simply
re-running afterwards will retry only what's missing, thanks to the resume
behaviour above.

Usage:
    .venv/bin/python data/fetch_statsbomb.py
        Fetch everything in config.STATSBOMB_TARGETS.
    .venv/bin/python data/fetch_statsbomb.py --dry-run
        List the targeted competition-seasons and expected match total;
        download nothing.
    .venv/bin/python data/fetch_statsbomb.py --only "1. Bundesliga"
        Fetch a single competition by name (must match a competition_name
        in config.STATSBOMB_TARGETS exactly).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

# Allow `python data/fetch_statsbomb.py` (direct execution, as the Makefile's
# `data` target and this script's own usage docstring both do) to resolve
# `data.config`. Direct execution only puts this file's own directory on
# sys.path, not the repo root, so `from data import config` would otherwise
# raise ModuleNotFoundError. Harmless no-op when already importable (e.g.
# under pytest, where conftest.py has already inserted the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config

USER_AGENT = "football-oe-fetch-statsbomb (https://github.com/hudl/open-data consumer)"
MAX_WORKERS = 8  # be a good citizen against GitHub raw; do not raise
TIMEOUT_SECONDS = 120
# Generous budget: this runs unattended for hours, so a single file must be able
# to ride out a transient DNS blip or brief connectivity loss without the whole
# job dying. Exponential backoff between attempts: 1s, 2s, 4s, 8s, 16s (5 sleeps
# across 6 attempts), each capped at RETRY_BACKOFF_CAP_SECONDS so it stays sane.
MAX_ATTEMPTS = 6
RETRY_BACKOFF_BASE_SECONDS = 1
RETRY_BACKOFF_CAP_SECONDS = 30
FAILURE_SUMMARY_LIMIT = 20  # how many failed files to print individually at the end


def local_path(kind: str, ident=None) -> Path:
    """Local path mirroring the upstream statsbomb/open-data layout.

    kind is one of {"competitions", "matches", "events", "lineups"}.
    - "competitions": ident is ignored -> STATSBOMB_RAW/competitions.json
    - "matches": ident is (competition_id, season_id)
          -> STATSBOMB_RAW/matches/{competition_id}/{season_id}.json
    - "events" / "lineups": ident is match_id
          -> STATSBOMB_RAW/{kind}/{match_id}.json
    """
    if kind == "competitions":
        return config.STATSBOMB_RAW / "competitions.json"
    if kind == "matches":
        competition_id, season_id = ident
        return config.STATSBOMB_RAW / "matches" / str(competition_id) / f"{season_id}.json"
    if kind in ("events", "lineups"):
        return config.STATSBOMB_RAW / kind / f"{ident}.json"
    raise ValueError(f"unknown kind: {kind!r}")


def _url_for(kind: str, ident=None) -> str:
    """Upstream URL mirroring local_path's layout."""
    if kind == "competitions":
        return f"{config.STATSBOMB_OPEN_DATA_BASE}/competitions.json"
    if kind == "matches":
        competition_id, season_id = ident
        return f"{config.STATSBOMB_OPEN_DATA_BASE}/matches/{competition_id}/{season_id}.json"
    if kind in ("events", "lineups"):
        return f"{config.STATSBOMB_OPEN_DATA_BASE}/{kind}/{ident}.json"
    raise ValueError(f"unknown kind: {kind!r}")


def is_complete(path: Path) -> bool:
    """True only if path exists, is non-empty, and parses as JSON.

    This single check is what makes the fetch resumable: combined with the
    atomic write in _download_to (temp file + os.replace), a file on disk is
    either fully written and valid, or absent — never half-written.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with path.open(encoding="utf-8") as f:
            json.load(f)
        return True
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return False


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


@dataclass
class DownloadFailure:
    """One file that failed to download after _download_to exhausted MAX_ATTEMPTS.

    match_id is None for a competition-season's matches.json itself (a
    season-level failure caught by main()'s per-target loop rather than the
    per-match executor loop in fetch_competition_season).
    """

    competition_name: str
    season_name: str
    kind: str  # "matches" | "events" | "lineups"
    match_id: int | None
    error: str


def _download_to(url: str, dest: Path, *, allow_404: bool = False) -> bool:
    """Download url to dest atomically: write to dest.with_suffix('.tmp'), then os.replace.

    Retries up to MAX_ATTEMPTS times with backoff on network/HTTP errors, then
    raises RuntimeError. Never leaves a partial file at `dest` (a failed
    attempt removes its own temp file before retrying or raising).

    If allow_404 and the upstream resource does not exist (404), returns False
    without writing or raising — StatsBomb open data does not guarantee a
    lineups file for every match id (verified empirically in the Phase 0
    audit and treated the same way there).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT})
            if allow_404 and resp.status_code == 404:
                return False
            resp.raise_for_status()
            tmp.write_bytes(resp.content)
            os.replace(tmp, dest)
            return True
        except (requests.RequestException, OSError) as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt < MAX_ATTEMPTS:
                backoff = min(
                    RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_BACKOFF_CAP_SECONDS
                )
                time.sleep(backoff)
    raise RuntimeError(f"failed to download {url} after {MAX_ATTEMPTS} attempts: {last_exc}")


def fetch_one(kind: str, ident=None) -> Path | None:
    """Fetch a single resource if not already complete on disk.

    Returns the local path, or None if kind == "lineups" and no lineups file
    exists upstream for this match (see _download_to's allow_404 note).
    """
    dest = local_path(kind, ident)
    if is_complete(dest):
        return dest
    wrote = _download_to(_url_for(kind, ident), dest, allow_404=(kind == "lineups"))
    return dest if wrote else None


def fetch_competitions() -> list[dict]:
    dest = fetch_one("competitions")
    with dest.open(encoding="utf-8") as f:
        return json.load(f)


def fetch_competition_season(
    comp: dict, target: config.CompetitionTarget, failures: list[DownloadFailure]
) -> list[dict]:
    """Fetch matches/events/lineups for one competition-season.

    Returns the list of match dicts from the season's matches file. After
    fetching, checks the match count against target.expected_matches and
    prints a loud (non-fatal) warning on mismatch — upstream may legitimately
    add matches, and the config-level test suite guards the audited values.

    A single match's events or lineups download failing (after _download_to
    exhausts MAX_ATTEMPTS and raises) does not abort the competition-season:
    the failure is appended to `failures` and every other match is still
    attempted. This is what stops one persistently-bad file from discarding
    an otherwise-complete multi-hour run.
    """
    competition_id = comp["competition_id"]
    season_id = comp["season_id"]
    matches_path = fetch_one("matches", (competition_id, season_id))
    with matches_path.open(encoding="utf-8") as f:
        matches = json.load(f)

    match_ids = [m["match_id"] for m in matches]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        future_to_info: dict = {}
        for mid in match_ids:
            future_to_info[ex.submit(fetch_one, "events", mid)] = ("events", mid)
            future_to_info[ex.submit(fetch_one, "lineups", mid)] = ("lineups", mid)
        for fut in tqdm(
            as_completed(future_to_info),
            total=len(future_to_info),
            desc=f"{target.competition_name} {target.season_name}",
        ):
            kind, mid = future_to_info[fut]
            try:
                fut.result()
            except Exception as exc:
                failures.append(
                    DownloadFailure(
                        competition_name=target.competition_name,
                        season_name=target.season_name,
                        kind=kind,
                        match_id=mid,
                        error=str(exc),
                    )
                )

    if len(matches) != target.expected_matches:
        print(
            f"WARNING: match count mismatch for {target.competition_name} "
            f"{target.season_name}: expected {target.expected_matches}, got {len(matches)}"
        )
    return matches


def _print_dry_run(targets: list[config.CompetitionTarget]) -> None:
    print(f"{len(targets)} competition-season(s) targeted (--dry-run, downloading nothing):")
    for t in targets:
        print(f"  {t.competition_name:<20} {t.season_name:<10} {t.expected_matches:>5} matches")
    print(f"total expected matches: {sum(t.expected_matches for t in targets)}")


def _report_failures(failures: list[DownloadFailure]) -> int:
    """Print a loud, capped summary of failed downloads.

    Returns the process exit code: 0 if nothing failed, 1 if anything did.
    A silent partial success is worse than a crash, so this is the single
    place that decides whether the run counts as clean — `make data` and CI
    both rely on this exit code to tell success from partial success.
    """
    if not failures:
        print("\nall files downloaded successfully, no failures")
        return 0

    print(f"\n{len(failures)} file(s) FAILED to download after all retries:")
    for f in failures[:FAILURE_SUMMARY_LIMIT]:
        where = f"match {f.match_id}" if f.match_id is not None else "matches.json"
        print(f"  FAILED [{f.kind}] {f.competition_name} {f.season_name} {where}: {f.error}")
    remaining = len(failures) - FAILURE_SUMMARY_LIMIT
    if remaining > 0:
        print(f"  ... +{remaining} more")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch StatsBomb open data for the competition-seasons in "
            "config.STATSBOMB_TARGETS into data/raw/statsbomb, mirroring the "
            "upstream repo layout. Safe to re-run: already-complete files are "
            "skipped, never re-downloaded or corrupted."
        )
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        metavar="COMPETITION_NAME",
        help='Fetch a single competition by exact name, e.g. --only "1. Bundesliga".',
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List targeted competition-seasons and expected match total; download nothing.",
    )
    args = parser.parse_args()

    targets = config.STATSBOMB_TARGETS
    if args.only:
        targets = [t for t in targets if t.competition_name == args.only]
        if not targets:
            raise SystemExit(
                f"--only {args.only!r} matches no competition_name in config.STATSBOMB_TARGETS"
            )

    if args.dry_run:
        _print_dry_run(targets)
        return 0

    competitions = fetch_competitions()
    resolved = resolve_targets(competitions, targets)

    failures: list[DownloadFailure] = []
    total_matches = 0
    for comp, target in zip(resolved, targets):
        try:
            matches = fetch_competition_season(comp, target, failures)
            total_matches += len(matches)
        except Exception as exc:
            # The competition-season's own matches.json failed outright (or
            # some other error escaped fetch_competition_season). Record it
            # and move on to the next competition-season instead of aborting
            # the whole run — every remaining competition-season must still
            # be attempted.
            failures.append(
                DownloadFailure(
                    target.competition_name, target.season_name, "matches", None, str(exc)
                )
            )
            print(
                f"WARNING: could not fetch {target.competition_name} "
                f"{target.season_name}: {exc}"
            )

    n_events = sum(1 for _ in (config.STATSBOMB_RAW / "events").glob("*.json"))
    n_lineups = sum(1 for _ in (config.STATSBOMB_RAW / "lineups").glob("*.json"))
    total_bytes = sum(p.stat().st_size for p in config.STATSBOMB_RAW.rglob("*.json"))
    print(
        f"\ndone: {total_matches} matches, {n_events} event files, "
        f"{n_lineups} lineup files, {total_bytes / 1e6:.1f} MB total"
    )

    return _report_failures(failures)


if __name__ == "__main__":
    sys.exit(main())
