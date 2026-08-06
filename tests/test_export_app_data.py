"""Tests for the Phase 5 export pipeline (models/export_app_data.py) -- the
only bridge between the Python analysis and the Next.js frontend.

Two groups. The first exercises the pipeline's own functions directly against
the verified processed parquets (skipped if those inputs are absent). The
second reads the actually-committed app/data/*.json files (skipped if the
export has not been run) -- these are the tests that validate the real
artifact, not just the code path that produced it.

**Row-count note.** The Phase 5 plan doc (`docs/superpowers/plans/
2026-07-31-phase5-export-and-app.md`) states the publishable (PL + La Liga)
cohort as 667. Measured directly against the verified input parquets, using
the exact dominant-by-total-minutes grouping `daoe_player_season.parquet`'s
own `percentile_competition` column already relies on (reproduced
byte-for-byte via `build_daoe._dominant_by_minutes`, see
`export_app_data.py`'s module docstring), the actual count is 680 (336
Premier League + 344 La Liga). Eight attribution variants were tried; none
reproduce 667. `export_app_data.EXPECTED_RANKINGS_COUNT` is the measured
value, not the plan doc's -- this is flagged in the Task 1 report as a
documentation correction, not silently absorbed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import config
from models import export_app_data as export_mod

requires_paoe_season = pytest.mark.skipif(
    not config.PAOE_SEASON_PARQUET.exists(),
    reason="needs data/processed/paoe_player_season.parquet (run `python models/build_paoe.py`)",
)
requires_daoe_season = pytest.mark.skipif(
    not config.DAOE_SEASON_PARQUET.exists(),
    reason="needs data/processed/daoe_player_season.parquet (run `python models/build_daoe.py`)",
)
requires_player_base = pytest.mark.skipif(
    not config.PLAYER_BASE_PARQUET.exists(),
    reason="needs data/processed/player_match_base.parquet (run `python models/build_player_base.py`)",
)
requires_inputs = pytest.mark.skipif(
    not (
        config.PAOE_SEASON_PARQUET.exists()
        and config.DAOE_SEASON_PARQUET.exists()
        and config.PLAYER_BASE_PARQUET.exists()
    ),
    reason="needs paoe_player_season + daoe_player_season + player_match_base parquets",
)
requires_exported_json = pytest.mark.skipif(
    not (config.APP_META_JSON.exists() and config.APP_RANKINGS_JSON.exists()),
    reason="needs app/data/{meta,rankings}.json (run `python models/export_app_data.py` / `make export`)",
)

CI_PAIRS = [
    ("paoe_per90", "paoe_ci_lower_per90", "paoe_ci_upper_per90"),
    ("daoe_per90", "daoe_ci_lower_per90", "daoe_ci_upper_per90"),
]
PERCENTILE_COLUMNS = [
    "paoe_percentile", "paoe_percentile_opportunity",
    "daoe_percentile_competition", "daoe_percentile_position",
]


def _strict_json_loads(text: str):
    """json.loads, but raises if the text contains a NaN/Infinity/-Infinity
    token. Python's json module accepts these as a non-standard extension by
    default (parsing them straight into float('nan')/inf), which would let a
    NaN silently round-trip through a naive `json.loads` test. `parse_constant`
    is the module's own hook for rejecting them -- this is what "the JSON has
    no NaN" actually means operationally, not just "the file exists"."""
    def _reject(token: str):
        raise AssertionError(f"found non-finite JSON constant {token!r} -- invalid JSON")
    return json.loads(text, parse_constant=_reject)


# --- pipeline-level tests (need the processed parquets) -----------------------

@requires_inputs
class TestPipeline:
    @pytest.fixture(scope="class")
    def joined(self):
        paoe_sb, daoe = export_mod.load_season_tables()
        return export_mod.join_layers(paoe_sb, daoe)

    @pytest.fixture(scope="class")
    def rankings(self, joined):
        rankings = export_mod.build_rankings(joined)
        export_mod.verify_rankings(rankings)
        return rankings

    def test_inner_join_drops_nobody(self):
        paoe_sb, daoe = export_mod.load_season_tables()
        joined = export_mod.join_layers(paoe_sb, daoe)
        # The invariant is that the join loses nobody -- both layers must cover
        # exactly the same qualifying players.
        assert len(joined) == len(paoe_sb) == len(daoe)
        # Floor, not a snapshot. This was 1,388 on the 1,551-game corpus; the
        # men's pool adds Indian Super League players, who CAN clear the
        # 900-minute bar over a 115-game season (tournament players cannot --
        # a World Cup is at most ~630 minutes). The published cohort is
        # unaffected because it is filtered to config.RANKING_TARGETS.
        assert len(joined) > 1_300, f"suspiciously small cohort: {len(joined)}"

    def test_rankings_row_count(self, rankings):
        assert len(rankings) == export_mod.EXPECTED_RANKINGS_COUNT

    def test_no_duplicate_player_id(self, rankings):
        assert rankings["player_id"].duplicated().sum() == 0

    def test_percentiles_in_range(self, rankings):
        for column in PERCENTILE_COLUMNS:
            assert rankings[column].between(0, 100).all(), f"{column} has a value outside [0, 100]"

    def test_per90_ci_contains_per90_point_estimate(self, rankings):
        """The convention this task exists to get right: ci_lower/ci_upper
        are stored on the season total, converted here to per-90 with the
        same linear transform as the point estimate (value / minutes * 90).
        If the transform were applied inconsistently (e.g. converting the
        point estimate but not the bounds, or vice versa), this would fail."""
        for point_col, lower_col, upper_col in CI_PAIRS:
            contains = (rankings[lower_col] <= rankings[point_col]) & (
                rankings[point_col] <= rankings[upper_col]
            )
            assert contains.all(), (
                f"{(~contains).sum()} player(s) have a {point_col} CI that does not "
                "contain its own point estimate"
            )

    def test_no_nan_or_inf_in_required_fields(self, rankings):
        values = rankings[export_mod.REQUIRED_FINITE_RANKING_FIELDS].to_numpy(dtype=np.float64)
        assert np.isfinite(values).all()

    def test_position_group_consistent_between_paoe_and_daoe(self, joined):
        assert (joined["position_group_daoe"] == joined["position_group_paoe"]).all()

    def test_competition_is_carried_not_re_derived_and_percentiles_rank_within_it(self):
        """The export must not infer a competition label it was handed.

        This used to check that the export's minutes-dominance attribution
        reproduced build_daoe's. Both are gone: competition_name is part of the
        season key now, so the export carries it through. Re-deriving it is
        exactly the bug that let a Premier League row absorb World Cup minutes,
        so the assertion is that the attribution helper no longer produces it at
        all -- and that percentile_competition is genuinely ranked within the
        column the table ships.
        """
        daoe = pd.read_parquet(config.DAOE_SEASON_PARQUET)

        attribution = export_mod.attribute_team_and_competition(daoe)
        # The helper returns the caller's own season keys plus the attributed
        # team -- it must never INFER a competition (that was the Zárate bug),
        # and since 2026-08-06 it must attribute team WITHIN the row's own
        # competition-season (the same bug survived in the team field: Kovačić
        # shipped as "Croatia", Hernán Santana as "NorthEast United").
        assert {"player_id", "competition_name", "season_name", "team_id", "team_name"} == set(
            attribution.columns
        )

        # Every attributed club must actually have fielded the player in that
        # competition-season. This is the property the fix guarantees; checked
        # globally, not just on the two names that exposed it.
        base = pd.read_parquet(
            config.PLAYER_BASE_PARQUET,
            columns=["player_id", "competition_name", "season_name", "team_id", "minutes"],
        )
        played = base.groupby(
            ["player_id", "competition_name", "season_name", "team_id"], observed=True
        )["minutes"].sum()
        for row in attribution.itertuples(index=False):
            key = (row.player_id, row.competition_name, row.season_name, row.team_id)
            assert key in played.index and played.loc[key] > 0, (
                f"attributed club never fielded the player in that competition-season: {key}"
            )

        # The two named regressions, exactly.
        la_liga = attribution[
            (attribution["competition_name"] == "La Liga")
            & (attribution["season_name"] == "2015/2016")
        ].set_index("player_id")
        if 5456 in la_liga.index:  # Kovačić
            assert la_liga.loc[5456, "team_name"] == "Real Madrid", la_liga.loc[5456, "team_name"]
        if 15805 in la_liga.index:  # Hernán Santana
            assert la_liga.loc[15805, "team_name"] == "Las Palmas", la_liga.loc[15805, "team_name"]

        # percentile_competition must be a within-competition ranking of daoe.
        for competition, group in daoe.groupby("competition_name"):
            if len(group) < 20:
                continue
            best = group.loc[group["daoe"].idxmax()]
            worst = group.loc[group["daoe"].idxmin()]
            assert best["percentile_competition"] > worst["percentile_competition"], (
                f"{competition}: percentile_competition does not follow daoe"
            )
            assert best["percentile_competition"] == pytest.approx(100.0, abs=1e-6)


# --- exported-JSON-level tests (need app/data/*.json to already exist) --------

@requires_exported_json
class TestExportedArtifact:
    @pytest.fixture(scope="class")
    def meta(self):
        return _strict_json_loads(config.APP_META_JSON.read_text())

    @pytest.fixture(scope="class")
    def rankings_rows(self):
        return _strict_json_loads(config.APP_RANKINGS_JSON.read_text())

    def test_meta_json_round_trips(self):
        raw = config.APP_META_JSON.read_text()
        assert _strict_json_loads(raw) == json.loads(raw)

    def test_schema_version_present_and_integer(self, meta):
        assert "schema_version" in meta
        assert isinstance(meta["schema_version"], int)
        assert meta["schema_version"] >= 1

    def test_licence_strings_present_and_nonempty(self, meta):
        licenses = meta["licenses"]
        for provider in ("statsbomb", "wyscout"):
            text = licenses[provider]["attribution_text"]
            assert isinstance(text, str) and len(text.strip()) > 0
            terms = licenses[provider]["terms"]
            assert isinstance(terms, str) and len(terms.strip()) > 0

    def test_confidence_interval_convention_documented(self, meta):
        ci_meta = meta["confidence_intervals"]
        assert ci_meta["scale"] == "per_90"
        assert ci_meta["level"] == pytest.approx(0.90)
        assert "bootstrap" in ci_meta["method"].lower()
        assert ci_meta["n_resamples"] == 1000

    def test_rankings_json_round_trips(self):
        raw = config.APP_RANKINGS_JSON.read_text()
        assert _strict_json_loads(raw) == json.loads(raw)

    def test_rankings_json_row_count(self, rankings_rows):
        assert len(rankings_rows) == export_mod.EXPECTED_RANKINGS_COUNT

    def test_rankings_json_no_duplicate_player_id(self, rankings_rows):
        ids = [row["player_id"] for row in rankings_rows]
        assert len(ids) == len(set(ids))

    def test_rankings_json_percentiles_in_range(self, rankings_rows):
        for row in rankings_rows:
            for column in PERCENTILE_COLUMNS:
                assert 0.0 <= row[column] <= 100.0, f"player {row['player_id']}: {column}={row[column]}"

    def test_rankings_json_ci_contains_point_estimate(self, rankings_rows):
        for row in rankings_rows:
            for point_col, lower_col, upper_col in CI_PAIRS:
                assert row[lower_col] <= row[point_col] <= row[upper_col], (
                    f"player {row['player_id']}: {point_col}={row[point_col]} not within "
                    f"[{row[lower_col]}, {row[upper_col]}]"
                )

    def test_player_file_exists_for_every_ranked_player_and_id_matches_filename(self, rankings_rows):
        for row in rankings_rows:
            player_id = row["player_id"]
            path = config.APP_PLAYERS_DIR / f"{player_id}.json"
            assert path.exists(), f"missing player detail file for player_id {player_id}"
            detail = _strict_json_loads(path.read_text())
            assert detail["player_id"] == player_id

    def test_no_extra_player_files(self, rankings_rows):
        """Every file under players/ corresponds to a ranked player -- no
        stale file left over from a previous run with a different cohort."""
        ranked_ids = {row["player_id"] for row in rankings_rows}
        on_disk = {int(p.stem) for p in config.APP_PLAYERS_DIR.glob("*.json")}
        assert on_disk == ranked_ids


class TestDisplayNames:
    """COMMON_NAME_OVERRIDES is keyed by player_id, never by name string, because
    two different players in this cohort share the surname "Danilo" (#3063 the
    Real Madrid full-back, #10037 the Valencia midfielder). A name-keyed table
    would risk silently merging them."""

    def test_every_override_key_is_a_real_player_id_in_the_cohort(self):
        real_ids = set(pd.read_parquet(config.PLAYER_BASE_PARQUET)["player_id"])
        bad = [pid for pid in export_mod.COMMON_NAME_OVERRIDES if pid not in real_ids]
        assert bad == [], f"override keys not present in any known player id: {bad}"

    def test_no_duplicate_override_keys(self):
        # A Python dict literal cannot have duplicate keys at runtime (the last
        # one silently wins), so this guards the *source*, not the loaded dict --
        # re-parses the file to catch a duplicate key before it silently
        # overwrites an earlier entry.
        import ast

        source = Path(export_mod.__file__).read_text()
        tree = ast.parse(source)

        def _targets_common_name_overrides(node: ast.AST) -> bool:
            if isinstance(node, ast.AnnAssign):
                return getattr(node.target, "id", None) == "COMMON_NAME_OVERRIDES"
            if isinstance(node, ast.Assign):
                return any(getattr(t, "id", None) == "COMMON_NAME_OVERRIDES" for t in node.targets)
            return False

        dict_node = next(
            node for node in ast.walk(tree) if _targets_common_name_overrides(node)
        ).value
        keys = [ast.literal_eval(k) for k in dict_node.keys]
        duplicates = {k for k in keys if keys.count(k) > 1}
        assert not duplicates, f"duplicate keys in COMMON_NAME_OVERRIDES: {duplicates}"

    def test_doubled_apostrophe_is_fixed_even_without_an_override(self):
        """Kanté's override IS in the table, so this pins the fallback path on a
        name that is NOT overridden -- M'Vila, present in the wider StatsBomb
        corpus with the same doubled-apostrophe source hazard."""
        assert export_mod._fix_doubled_apostrophe("Yann Gérard M''Vila") == "Yann Gérard M'Vila"
        assert 4429 not in export_mod.COMMON_NAME_OVERRIDES

    def test_display_name_prefers_override_over_raw_full_name(self):
        assert export_mod._display_name(5503, "Lionel Andrés Messi Cuccittini") == "Lionel Messi"
        assert export_mod._display_name(3961, "N''Golo Kanté") == "N'Golo Kanté"

    @requires_exported_json
    def test_rankings_json_has_no_doubled_apostrophes_in_any_name(self):
        rows = _strict_json_loads(config.APP_RANKINGS_JSON.read_text())
        offenders = [r["player_name"] for r in rows if "''" in r["player_name"]]
        assert offenders == [], offenders


@requires_exported_json
class TestPublishedScope:
    """No published artifact may contain football outside its own label.

    The Zarate class of defect: one label over two competitions. Fixed at season
    grain for the headline figure, and this covers the same bug one level down --
    selecting a player's match log by player_id alone put two World Cups and two
    Euros on Christian Eriksen's 2015/16 page, 47 matches under a header that
    said 35. 182 of 679 players were affected.
    """

    @pytest.fixture(scope="class")
    def rankings_rows(self):
        return _strict_json_loads(config.APP_RANKINGS_JSON.read_text())

    @pytest.fixture(scope="class")
    def game_labels(self):
        games = pd.read_parquet(
            config.GAMES_PARQUET, columns=["game_id", "competition_name", "season_name"]
        )
        return {
            int(r.game_id): (r.competition_name, r.season_name)
            for r in games.itertuples()
        }

    def test_every_row_carries_its_own_season(self, rankings_rows):
        """Without season_name the label is half a key and cannot be checked."""
        for row in rankings_rows:
            assert row["competition_name"]
            assert row["season_name"]

    def test_match_logs_contain_only_the_published_competition_season(
        self, rankings_rows, game_labels
    ):
        offenders = []
        for row in rankings_rows:
            detail = _strict_json_loads(
                (config.APP_PLAYERS_DIR / f"{row['player_id']}.json").read_text()
            )
            label = (row["competition_name"], row["season_name"])
            outside = {
                game_labels[m["game_id"]]
                for m in detail["match_log"]
                if m["game_id"] in game_labels
            } - {label}
            if outside:
                offenders.append((row["player_name"], label, sorted(outside)))
        assert not offenders, (
            f"{len(offenders)} player page(s) log football outside their own "
            f"competition-season, e.g. {offenders[:3]}"
        )

    def test_match_log_length_agrees_with_the_headline_match_count(self, rankings_rows):
        """The header and the scatter are two views of one season.

        This is the cheap check that would have caught the leak on its own: the
        page said 35 matches and drew 47.
        """
        for row in rankings_rows:
            detail = _strict_json_loads(
                (config.APP_PLAYERS_DIR / f"{row['player_id']}.json").read_text()
            )
            assert len(detail["match_log"]) == row["matches"], (
                f"{row['player_name']}: {len(detail['match_log'])} logged matches "
                f"vs a headline count of {row['matches']}"
            )

    def test_published_minutes_come_only_from_the_published_season(self, rankings_rows):
        """Minutes are the per-90 denominator, so a leak here scales every figure."""
        for row in rankings_rows:
            detail = _strict_json_loads(
                (config.APP_PLAYERS_DIR / f"{row['player_id']}.json").read_text()
            )
            logged = sum(m["minutes"] for m in detail["match_log"])
            # Per-match minutes are rounded ints, so allow one minute of slack
            # per match rather than demanding exact equality.
            assert abs(logged - row["minutes"]) <= len(detail["match_log"]), (
                f"{row['player_name']}: match log sums to {logged} minutes vs "
                f"{row['minutes']} published"
            )
