import json
import sys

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


# --- Fix round 1: one failing file must not kill the whole job -------------


def test_fetch_competition_season_records_failure_and_continues(monkeypatch, tmp_path):
    """A single match's events download raising (as _download_to does after
    exhausting retries) must not stop the other matches in the same
    competition-season from being attempted, and the failure must be recorded
    rather than propagated out of fetch_competition_season."""
    matches = [{"match_id": 1}, {"match_id": 2}, {"match_id": 3}]
    matches_file = tmp_path / "matches.json"
    matches_file.write_text(json.dumps(matches))

    FAILING_MATCH_ID = 2
    calls = []

    def fake_fetch_one(kind, ident=None):
        if kind == "matches":
            return matches_file
        calls.append((kind, ident))
        if kind == "events" and ident == FAILING_MATCH_ID:
            raise RuntimeError("simulated: failed to download after 6 attempts")
        return tmp_path / f"{kind}_{ident}.json"

    monkeypatch.setattr(fs, "fetch_one", fake_fetch_one)

    target = config.CompetitionTarget("Test League", "2020/2021", 3)
    comp = {"competition_id": 1, "season_id": 1}
    failures: list[fs.DownloadFailure] = []

    got_matches = fs.fetch_competition_season(comp, target, failures)

    # the season's match list is unaffected by the one download failure
    assert got_matches == matches
    # every match's events AND lineups were attempted, including match 3,
    # which comes after the failing match 2 -- nothing was skipped
    assert sorted(calls) == sorted(
        [
            ("events", 1), ("lineups", 1),
            ("events", 2), ("lineups", 2),
            ("events", 3), ("lineups", 3),
        ]
    )
    assert len(failures) == 1
    assert failures[0].competition_name == "Test League"
    assert failures[0].season_name == "2020/2021"
    assert failures[0].kind == "events"
    assert failures[0].match_id == FAILING_MATCH_ID
    assert "simulated" in failures[0].error


def test_report_failures_prints_success_and_returns_zero(capsys):
    assert fs._report_failures([]) == 0
    assert "no failures" in capsys.readouterr().out


def test_report_failures_caps_list_and_returns_nonzero(capsys):
    failures = [
        fs.DownloadFailure("Comp", "2020/2021", "events", i, "boom") for i in range(25)
    ]

    code = fs._report_failures(failures)

    assert code == 1
    out = capsys.readouterr().out
    assert "25 file(s) FAILED" in out
    assert out.count("FAILED [events]") == fs.FAILURE_SUMMARY_LIMIT == 20
    assert "+5 more" in out


def test_main_attempts_every_competition_season_even_if_one_fails(
    monkeypatch, tmp_path, capsys
):
    """The finding this fixes: one competition-season failing outright (e.g.
    its matches.json download exhausts retries) must not abort the run --
    every remaining competition-season must still be attempted, and the
    process must exit non-zero to report the partial failure."""
    targets = [
        config.CompetitionTarget("Comp A", "2020/2021", 2),
        config.CompetitionTarget("Comp B", "2020/2021", 1),
    ]
    monkeypatch.setattr(config, "STATSBOMB_TARGETS", targets)
    monkeypatch.setattr(config, "STATSBOMB_RAW", tmp_path / "statsbomb")
    (tmp_path / "statsbomb" / "events").mkdir(parents=True)
    (tmp_path / "statsbomb" / "lineups").mkdir(parents=True)
    monkeypatch.setattr(
        fs,
        "fetch_competitions",
        lambda: [
            {"competition_id": 1, "season_id": 1, "competition_name": "Comp A",
             "season_name": "2020/2021"},
            {"competition_id": 2, "season_id": 1, "competition_name": "Comp B",
             "season_name": "2020/2021"},
        ],
    )

    processed = []

    def fake_fetch_competition_season(comp, target, failures):
        processed.append(target.competition_name)
        if target.competition_name == "Comp A":
            raise RuntimeError("simulated: Failed to resolve raw.githubusercontent.com")
        return [{"match_id": i} for i in range(target.expected_matches)]

    monkeypatch.setattr(fs, "fetch_competition_season", fake_fetch_competition_season)
    monkeypatch.setattr(sys, "argv", ["fetch_statsbomb.py"])

    exit_code = fs.main()

    # Comp B was still attempted after Comp A failed -- the whole point of the fix
    assert processed == ["Comp A", "Comp B"]
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "Comp A" in out
    assert "1 file(s) FAILED" in out


def test_main_returns_zero_when_everything_succeeds(monkeypatch, tmp_path, capsys):
    targets = [config.CompetitionTarget("Comp A", "2020/2021", 2)]
    monkeypatch.setattr(config, "STATSBOMB_TARGETS", targets)
    monkeypatch.setattr(config, "STATSBOMB_RAW", tmp_path / "statsbomb")
    (tmp_path / "statsbomb" / "events").mkdir(parents=True)
    (tmp_path / "statsbomb" / "lineups").mkdir(parents=True)
    monkeypatch.setattr(
        fs,
        "fetch_competitions",
        lambda: [
            {"competition_id": 1, "season_id": 1, "competition_name": "Comp A",
             "season_name": "2020/2021"},
        ],
    )
    monkeypatch.setattr(
        fs,
        "fetch_competition_season",
        lambda comp, target, failures: [{"match_id": i} for i in range(target.expected_matches)],
    )
    monkeypatch.setattr(sys, "argv", ["fetch_statsbomb.py"])

    assert fs.main() == 0
    assert "no failures" in capsys.readouterr().out
