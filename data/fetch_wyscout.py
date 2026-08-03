"""Resumable fetch of the public Wyscout dataset (Pappalardo et al.) from figshare.

Downloads every figshare article listed in ``data.config.WYSCOUT_ARTICLES`` flat
into ``data.config.WYSCOUT_RAW`` itself (e.g. events.zip -> data/raw/wyscout/,
expanded in place to events_England.json, events_Italy.json, ...) -- no
per-article subdirectories. This is deliberately NOT fetch_statsbomb.py's
one-subdirectory-per-kind convention: socceraction's ``PublicWyscoutLoader``
(unlike ``StatsBombLoader``) only ever reads direct children of its ``root``
(competitions.json, teams.json, players.json, matches_*.json, events_*.json, all
as siblings -- see loader.py's competitions()/teams()/players()/
_create_match_index()), so ``WYSCOUT_RAW`` must already be a valid loader root
with no reshaping. All 19 basenames produced by the 7 articles are unique, so
writing them all into one flat directory cannot collide.

License guard: every article's response is checked for a CC BY license before
its files are trusted (see parse_files_response). Our entire commercial-use
argument for this dataset rests on it being CC BY 4.0, so a license change
upstream must raise loudly rather than be silently ingested -- checked on
every run, even one that ends up downloading nothing, so a live license flip
is never masked by the resumability skip-checks below.

Idempotent and resumable, but with a wrinkle plain per-file size checks can't
solve: two of the seven articles (events, matches) are zip archives that get
expanded in place and the archive deleted (unzip_in_place), so on a later run
the zip itself is gone and can't be compared against its expected size the
way a plain file (players.json, teams.json, ...) can. Once an archive is
fully extracted, download_article records that in a small marker file
(".<archive name>.extracted", containing the archive's expected size) next to
the extracted output; a later run trusts that marker instead of expecting the
archive to still exist. A run interrupted between "zip downloaded" and
"zip extracted" resumes at the extraction step rather than re-downloading.
Every write (the archive itself, and non-zip files) goes through a temp file
+ os.replace, so a killed process can never leave a half-written file that a
later run would mistake for done.

Resilient to per-article failures: one article failing after exhausting
retries is recorded, not fatal -- every remaining article is still attempted.
At the end, a summary of any failures is printed (capped at
FAILURE_SUMMARY_LIMIT lines) and the process exits non-zero if anything
failed, so `make data` / CI can tell a clean run from a partial one. Simply
re-running afterwards will retry only what's missing, thanks to the resume
behaviour above.

Usage:
    .venv/bin/python data/fetch_wyscout.py
        Fetch every article in config.WYSCOUT_ARTICLES.
    .venv/bin/python data/fetch_wyscout.py --dry-run
        List the targeted articles and the (single, flat) destination directory;
        download nothing.
    .venv/bin/python data/fetch_wyscout.py --only events
        Fetch a single article by name (must be a key of config.WYSCOUT_ARTICLES).
"""
import argparse
import json
import os
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

# Allow `python data/fetch_wyscout.py` (direct execution, as the Makefile's `data`
# target and this script's own usage docstring both do) to resolve `data.config`.
# Direct execution only puts this file's own directory on sys.path, not the repo
# root, so `from data import config` would otherwise raise ModuleNotFoundError.
# Harmless no-op when already importable (e.g. under pytest, where conftest.py
# has already inserted the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import config

USER_AGENT = "football-oe-fetch-wyscout (https://figshare.com consumer)"
FIGSHARE_ARTICLE_URL = "https://api.figshare.com/v2/articles/{article_id}"
TIMEOUT_SECONDS = 120
CHUNK_SIZE = 1024 * 1024  # 1 MB, per task brief (events.zip is 77 MB)
# Generous budget: a single file must be able to ride out a transient DNS blip or
# brief connectivity loss without the whole job dying. Exponential backoff between
# attempts: 1s, 2s, 4s, 8s, 16s (5 sleeps across 6 attempts), each capped at
# RETRY_BACKOFF_CAP_SECONDS so it stays sane. Mirrors fetch_statsbomb.py exactly.
MAX_ATTEMPTS = 6
RETRY_BACKOFF_BASE_SECONDS = 1
RETRY_BACKOFF_CAP_SECONDS = 30
FAILURE_SUMMARY_LIMIT = 20  # how many failed articles to print individually at the end


def parse_files_response(payload: dict) -> list[dict]:
    """Validate the license on a figshare article response and return its files list.

    Raises ValueError (mentioning "license") if the license name does not contain
    "CC BY". This is a real safety check, not ceremony: our entire commercial-use
    argument for this dataset rests on it being CC BY 4.0, so if figshare's terms
    ever change we must fail loudly rather than silently ingest data we can no
    longer legally use the way we intend.
    """
    license_name = payload.get("license", {}).get("name", "")
    if "CC BY" not in license_name:
        raise ValueError(
            f"unexpected license on figshare article {payload.get('title')!r}: "
            f"{license_name!r} (expected a CC BY license) -- refusing to ingest"
        )
    return payload["files"]


def _get_with_retry(url: str) -> requests.Response:
    """GET url, retrying up to MAX_ATTEMPTS times with capped exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < MAX_ATTEMPTS:
                backoff = min(
                    RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_BACKOFF_CAP_SECONDS
                )
                time.sleep(backoff)
    raise RuntimeError(f"failed to GET {url} after {MAX_ATTEMPTS} attempts: {last_exc}")


def figshare_files(article_id: int) -> list[dict]:
    """Fetch https://api.figshare.com/v2/articles/{id} and return its (license-checked) files list.

    Each dict has at least "name", "download_url", and "size" (bytes).
    """
    resp = _get_with_retry(FIGSHARE_ARTICLE_URL.format(article_id=article_id))
    return parse_files_response(resp.json())


def _stream_download(url: str, dest: Path, expected_size: int) -> None:
    """Stream url to dest atomically (temp file + os.replace), in 1 MB chunks with a tqdm bar.

    Retries up to MAX_ATTEMPTS times with backoff on network/HTTP errors, then
    raises RuntimeError. Never leaves a partial file at `dest` (a failed attempt
    removes its own temp file before retrying or raising) -- mirrors
    fetch_statsbomb.py's _download_to.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with requests.get(
                url, timeout=TIMEOUT_SECONDS, stream=True, headers={"User-Agent": USER_AGENT}
            ) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f, tqdm(
                    total=expected_size, unit="B", unit_scale=True, desc=dest.name, leave=False
                ) as bar:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))
            os.replace(tmp, dest)
            return
        except (requests.RequestException, OSError) as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt < MAX_ATTEMPTS:
                backoff = min(
                    RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_BACKOFF_CAP_SECONDS
                )
                time.sleep(backoff)
    raise RuntimeError(f"failed to download {url} after {MAX_ATTEMPTS} attempts: {last_exc}")


def unzip_in_place(archive: Path) -> list[Path]:
    """Extract archive into its own parent directory, then delete the archive.

    Returns the list of extracted file paths.
    """
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        zf.extractall(archive.parent)
    archive.unlink()
    return [archive.parent / name for name in names]


def _marker_path(dest: Path) -> Path:
    """Sentinel recording that the zip at `dest` was fully downloaded and extracted.

    Needed because unzip_in_place deletes the archive on success, so -- unlike a
    plain (non-zip) file -- the archive's own presence-with-matching-size can't be
    used as the "already done" signal on a later run.
    """
    return dest.parent / f".{dest.name}.extracted"


def _is_parseable(path: Path) -> bool:
    """True if path can be fully read as text and, for .json, parses as JSON.

    Mirrors fetch_statsbomb.py's is_complete() re-parse check (guards against a
    file that happens to match the expected size but is truncated or corrupt),
    extended to the plain CSV mapping files this dataset also has
    (eventid2name.csv, tags2name.csv), which have no analogous parser but must
    at least be readable text.
    """
    try:
        with path.open(encoding="utf-8") as f:
            if path.suffix == ".json":
                json.load(f)
            else:
                f.read()
        return True
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return False


def _is_already_fetched(dest: Path, expected_size: int) -> bool:
    """True if dest is already on disk with the expected size and parses
    cleanly (see _is_parseable), or (for a .zip dest that no longer exists
    because it was already expanded) its extraction marker confirms it was
    fully processed at that same expected size."""
    if dest.suffix == ".zip":
        marker = _marker_path(dest)
        return marker.exists() and marker.read_text().strip() == str(expected_size)
    return (
        dest.exists() and dest.stat().st_size == expected_size and _is_parseable(dest)
    )


def download_article(article_id: int, dest_dir: Path) -> list[Path]:
    """Download every file in a figshare article into dest_dir.

    Any ``.zip`` is expanded in place (unzip_in_place) and the archive removed
    afterward. Resumable: a file already on disk with the expected size (or, for
    an already-extracted zip, a matching completion marker -- see
    _is_already_fetched) is not re-downloaded. A zip that was fully downloaded
    but not yet extracted (process killed mid-run) is not re-downloaded either;
    it resumes straight at extraction.

    Returns every real data file currently in dest_dir (markers and any stray
    .tmp files excluded), which is correct whether this call downloaded
    anything or skipped everything. Note: main() calls this once per article
    with the *same* dest_dir every time (config.WYSCOUT_RAW is flat -- see
    module docstring), so each call's return value reflects the full shared
    directory at that point, not just this call's own contribution. main()
    accounts for that by computing its printed summary from one fresh
    directory scan after the whole loop, rather than accumulating each call's
    return value.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    files_meta = figshare_files(article_id)  # also re-checks the license every run

    for meta in files_meta:
        name, url, size = meta["name"], meta["download_url"], meta["size"]
        dest = dest_dir / name

        if _is_already_fetched(dest, size):
            continue
        # Load-bearing distinction, not just an optimization: a .zip can be
        # fully on disk at the right size with no .extracted marker yet -- e.g.
        # the process was killed after downloading but before extracting.
        # _is_already_fetched only ever recognizes a *marker* for a zip, never
        # a bare archive, so that specific case must skip straight to
        # extraction below without re-downloading. This must stay scoped to
        # zips only: a *plain* file that reaches here (wrong size, or right
        # size but corrupt/unparseable per _is_already_fetched) has no such
        # safe partial state and must always be re-downloaded -- do not widen
        # this to `if not (dest.exists() and dest.stat().st_size == size)`
        # unconditionally, or a corrupt plain file would never get re-fetched.
        zip_already_downloaded = (
            dest.suffix == ".zip" and dest.exists() and dest.stat().st_size == size
        )
        if not zip_already_downloaded:
            _stream_download(url, dest, size)
        if dest.suffix == ".zip":
            unzip_in_place(dest)
            _marker_path(dest).write_text(str(size))

    return sorted(p for p in dest_dir.iterdir() if p.is_file() and not p.name.startswith("."))


@dataclass
class DownloadFailure:
    """One figshare article that failed to download after exhausting retries."""

    article_name: str
    article_id: int
    error: str


def _print_dry_run(articles: dict) -> None:
    print(
        f"{len(articles)} article(s) targeted (--dry-run, downloading nothing), "
        f"all writing flat into {config.WYSCOUT_RAW}:"
    )
    for name, article_id in articles.items():
        print(f"  {name:<20} article {article_id}")


def _report_failures(failures: list) -> int:
    """Print a loud, capped summary of failed article downloads.

    Returns the process exit code: 0 if nothing failed, 1 if anything did. A
    silent partial success is worse than a crash, so this is the single place
    that decides whether the run counts as clean -- mirrors
    fetch_statsbomb.py's _report_failures.
    """
    if not failures:
        print("\nall articles downloaded successfully, no failures")
        return 0

    print(f"\n{len(failures)} article(s) FAILED to download after all retries:")
    for f in failures[:FAILURE_SUMMARY_LIMIT]:
        print(f"  FAILED [{f.article_name}] (id {f.article_id}): {f.error}")
    remaining = len(failures) - FAILURE_SUMMARY_LIMIT
    if remaining > 0:
        print(f"  ... +{remaining} more")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch the public Wyscout dataset (Pappalardo et al., figshare, CC BY "
            "4.0) for every article in config.WYSCOUT_ARTICLES into data/raw/wyscout. "
            "Safe to re-run: already-downloaded/extracted files are skipped, never "
            "re-fetched."
        )
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        metavar="ARTICLE_NAME",
        help=(
            "Fetch a single article by name, e.g. --only events. Choices: "
            f"{', '.join(config.WYSCOUT_ARTICLES)}."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List targeted articles and destinations; download nothing.",
    )
    args = parser.parse_args()

    articles = config.WYSCOUT_ARTICLES
    if args.only:
        if args.only not in articles:
            raise SystemExit(
                f"--only {args.only!r} matches no key in config.WYSCOUT_ARTICLES"
            )
        articles = {args.only: articles[args.only]}

    if args.dry_run:
        _print_dry_run(articles)
        return 0

    # Every article writes flat into this one shared directory (see module
    # docstring) -- it must exist even if every article below fails, so the
    # directory scan after the loop never raises FileNotFoundError.
    config.WYSCOUT_RAW.mkdir(parents=True, exist_ok=True)

    failures: list[DownloadFailure] = []
    for name, article_id in articles.items():
        try:
            download_article(article_id, config.WYSCOUT_RAW)
        except Exception as exc:
            # One article failing outright must not abort the run -- every
            # remaining article still needs to be attempted.
            failures.append(DownloadFailure(name, article_id, str(exc)))
            print(f"WARNING: could not fetch article {name!r} (id {article_id}): {exc}")

    # All articles share config.WYSCOUT_RAW, so the summary is a single fresh
    # scan of that directory after the loop, not an accumulation of each
    # download_article call's return value (see download_article's docstring
    # for why accumulating would double-count).
    all_produced = sorted(
        p for p in config.WYSCOUT_RAW.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    print(f"\n{len(all_produced)} file(s) on disk under {config.WYSCOUT_RAW}:")
    total_bytes = 0
    for p in all_produced:
        size = p.stat().st_size
        total_bytes += size
        print(f"  {p.relative_to(config.WYSCOUT_RAW)}  {size / 1e6:.2f} MB")
    print(f"total: {total_bytes / 1e6:.1f} MB")

    return _report_failures(failures)


if __name__ == "__main__":
    sys.exit(main())
