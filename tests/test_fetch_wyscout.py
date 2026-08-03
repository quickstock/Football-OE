import json
import sys
import zipfile

import pytest
from data import config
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


# --- Additional coverage for the resumability + resilience patterns shared
# with fetch_statsbomb.py. Not in the brief's Step 1 list of 3 tests, but
# "idempotent and resumable" and "one bad file must not abort the run" are
# global constraints on this task, and the marker-based resume behaviour for
# extracted zips is this script's own design choice, so it gets its own
# tests rather than being verified only by eyeballing the real fetch once. --


def test_download_article_skips_already_downloaded_plain_file(monkeypatch, tmp_path):
    dest_dir = tmp_path / "teams"
    dest_dir.mkdir()
    dest = dest_dir / "teams.json"
    dest.write_text(json.dumps([{"wyId": 1, "name": "Test FC"}]))
    size = dest.stat().st_size  # already-on-disk content must parse cleanly too

    monkeypatch.setattr(
        fw,
        "figshare_files",
        lambda article_id: [{"name": "teams.json", "download_url": "u", "size": size}],
    )

    def boom(*a, **kw):
        raise AssertionError("_stream_download should not be called when already on disk")

    monkeypatch.setattr(fw, "_stream_download", boom)

    produced = fw.download_article(7765310, dest_dir)

    assert produced == [dest_dir / "teams.json"]


def test_download_article_redownloads_corrupt_plain_file(monkeypatch, tmp_path):
    """Companion to the happy path above: matching size alone is not enough --
    _is_already_fetched (via _is_parseable) must also catch a file that is the
    right size but corrupt/truncated, mirroring fetch_statsbomb.py's
    is_complete() re-parse guard, and re-fetch it."""
    dest_dir = tmp_path / "teams"
    dest_dir.mkdir()
    corrupt = "{not valid json"
    dest = dest_dir / "teams.json"
    dest.write_text(corrupt)
    size = len(corrupt.encode("utf-8"))

    monkeypatch.setattr(
        fw,
        "figshare_files",
        lambda article_id: [{"name": "teams.json", "download_url": "u", "size": size}],
    )

    redownloaded = []

    def fake_stream_download(url, d, expected_size):
        redownloaded.append(d)
        d.write_text(json.dumps([{"wyId": 1, "name": "Test FC"}]))

    monkeypatch.setattr(fw, "_stream_download", fake_stream_download)

    fw.download_article(7765310, dest_dir)

    assert redownloaded == [dest]


def test_download_article_extracts_zip_then_resumes_without_network(monkeypatch, tmp_path):
    dest_dir = tmp_path / "events"

    def fake_stream_download(url, dest, expected_size):
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("events_England.json", json.dumps([{"eventId": 1}]))

    monkeypatch.setattr(fw, "_stream_download", fake_stream_download)
    monkeypatch.setattr(
        fw,
        "figshare_files",
        lambda article_id: [{"name": "events.zip", "download_url": "u", "size": 12345}],
    )

    produced = fw.download_article(7770599, dest_dir)

    assert produced == [dest_dir / "events_England.json"]
    assert not (dest_dir / "events.zip").exists()
    assert (dest_dir / ".events.zip.extracted").read_text().strip() == "12345"

    # second call must not touch the network at all -- the marker must be honored
    def network_forbidden(*a, **kw):
        raise AssertionError("_stream_download should not be called on a resumed run")

    monkeypatch.setattr(fw, "_stream_download", network_forbidden)

    produced_again = fw.download_article(7770599, dest_dir)

    assert produced_again == [dest_dir / "events_England.json"]


def test_download_article_resumes_extraction_when_zip_downloaded_but_not_marked(
    monkeypatch, tmp_path
):
    """Finding 2 regression test: the actual intermediate state the guard at
    download_article's `zip_already_downloaded` check exists to handle -- a zip
    that is fully present on disk at the correct size (process killed after
    download but before extraction), with no .extracted marker yet written.
    Must not be re-downloaded (only extracted); a test that only ever exercises
    a fresh download+extract or a second call with the marker already present
    (as the test above does) never actually constructs this state, so nothing
    pins the guard -- it could be gated solely on _is_already_fetched and
    silently reintroduce a full re-download on every resumed run."""
    dest_dir = tmp_path / "events"
    dest_dir.mkdir()
    archive = dest_dir / "events.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("events_England.json", json.dumps([{"eventId": 1}]))
    expected_size = archive.stat().st_size
    assert not (dest_dir / ".events.zip.extracted").exists()  # no marker yet -- the crux

    def network_forbidden(*a, **kw):
        raise AssertionError(
            "_stream_download should not be called: the zip is already fully on disk"
        )

    monkeypatch.setattr(fw, "_stream_download", network_forbidden)
    monkeypatch.setattr(
        fw,
        "figshare_files",
        lambda article_id: [
            {"name": "events.zip", "download_url": "u", "size": expected_size}
        ],
    )

    produced = fw.download_article(7770599, dest_dir)

    assert produced == [dest_dir / "events_England.json"]
    assert not archive.exists()  # extraction proceeded and removed the archive
    assert (dest_dir / ".events.zip.extracted").read_text().strip() == str(expected_size)


def test_report_failures_prints_success_and_returns_zero(capsys):
    assert fw._report_failures([]) == 0
    assert "no failures" in capsys.readouterr().out


def test_report_failures_caps_list_and_returns_nonzero(capsys):
    failures = [fw.DownloadFailure(f"article{i}", i, "boom") for i in range(25)]

    code = fw._report_failures(failures)

    assert code == 1
    out = capsys.readouterr().out
    assert "25 article(s) FAILED" in out
    assert out.count("FAILED [article") == fw.FAILURE_SUMMARY_LIMIT == 20
    assert "+5 more" in out


def test_main_attempts_every_article_even_if_one_fails(monkeypatch, tmp_path, capsys):
    """One article failing outright (e.g. retries exhausted) must not abort the
    run -- every remaining article must still be attempted, and the process
    must exit non-zero to report the partial failure. Also pins the flat-layout
    fix: every article must be handed the *same* config.WYSCOUT_RAW as dest_dir
    (no per-article subdirectory), since that's what makes the tree readable by
    socceraction's PublicWyscoutLoader."""
    monkeypatch.setattr(config, "WYSCOUT_ARTICLES", {"a": 1, "b": 2})
    monkeypatch.setattr(config, "WYSCOUT_RAW", tmp_path / "wyscout")

    processed = []

    def fake_download_article(article_id, dest_dir):
        assert dest_dir == config.WYSCOUT_RAW  # flat: both articles share one root
        processed.append(article_id)
        if article_id == 1:  # "a"
            raise RuntimeError("simulated: failed to download after 6 attempts")
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "b.json").write_text("{}")

    monkeypatch.setattr(fw, "download_article", fake_download_article)
    monkeypatch.setattr(sys, "argv", ["fetch_wyscout.py"])

    exit_code = fw.main()

    assert processed == [1, 2]
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "1 article(s) FAILED" in out
    assert "b.json" in out  # the successful article's file is still reported


def test_main_dry_run_prints_targets_and_touches_no_network(monkeypatch, capsys):
    monkeypatch.setattr(config, "WYSCOUT_ARTICLES", {"events": 7770599})
    monkeypatch.setattr(sys, "argv", ["fetch_wyscout.py", "--dry-run"])

    def boom(*a, **kw):
        raise AssertionError("download_article should not be called during --dry-run")

    monkeypatch.setattr(fw, "download_article", boom)

    assert fw.main() == 0
    assert "events" in capsys.readouterr().out
