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
