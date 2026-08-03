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
requires_spadl = pytest.mark.skipif(
    not config.SPADL_PARQUET.exists(),
    reason="needs data/processed/spadl_actions.parquet (run `make data`)",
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
                 "result_name", "vaep_value"],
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
@requires_spadl
def test_deep_progression_passes_beat_own_half_sideways_passes():
    """A value surface that does not price forward progression above square balls
    in your own half is not measuring possession value. Real margin: 23.2x."""
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "game_id", "action_id", "type_name", "result_name",
                 "vaep_value"],
        filters=[("provider", "==", "statsbomb")],
    )
    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "end_x", "type_name",
                 "result_name", "provider"],
        filters=[("provider", "==", "statsbomb")],
    )
    merged = actions.merge(spadl, on=["game_id", "action_id"], validate="one_to_one",
                           suffixes=("", "_spadl"))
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
    deep_mean = deep["vaep_value"].mean()
    sideways_mean = sideways["vaep_value"].mean()
    print(f"\ndeep progression n={len(deep):,} mean VAEP {deep_mean:+.5f}")
    print(f"own-half sideways n={len(sideways):,} mean VAEP {sideways_mean:+.5f}")
    print(f"ratio {deep_mean / sideways_mean:.1f}x")
    assert len(deep) > 10_000 and len(sideways) > 10_000
    assert deep_mean > 5 * sideways_mean, (deep_mean, sideways_mean)


@requires_values
@requires_spadl
def test_deep_progression_beats_sideways_within_each_start_zone():
    """Forward progression beats sideways passes within each field zone, pinning
    the claim to direction rather than location. Zones: defensive third (<35),
    defensive midfield (35-52.5), attacking midfield (52.5-70), attacking third (>70)."""
    actions = pd.read_parquet(
        config.ACTION_VALUES_PARQUET,
        columns=["provider", "game_id", "action_id", "type_name", "result_name",
                 "vaep_value"],
        filters=[("provider", "==", "statsbomb")],
    )
    spadl = pd.read_parquet(
        config.SPADL_PARQUET,
        columns=["game_id", "action_id", "start_x", "end_x", "type_name",
                 "result_name", "provider"],
        filters=[("provider", "==", "statsbomb")],
    )
    merged = actions.merge(spadl, on=["game_id", "action_id"], validate="one_to_one",
                           suffixes=("", "_spadl"))
    completed_passes = (merged["type_name"] == "pass") & (merged["result_name"] == "success")

    zones = [
        (0, 35, "defensive third"),
        (35, 52.5, "defensive midfield"),
        (52.5, 70, "attacking midfield"),
        (70, 105, "attacking third"),
    ]

    print("\nforward vs sideways by start zone:")
    for start, end, name in zones:
        in_zone = completed_passes & (merged["start_x"] >= start) & (merged["start_x"] < end)
        forward = merged[
            in_zone & (merged["end_x"] - merged["start_x"] > 15)
        ]
        sideways = merged[
            in_zone & (merged["end_x"] - merged["start_x"]).abs().le(5)
        ]
        if len(forward) > 100 and len(sideways) > 100:
            fwd_mean = forward["vaep_value"].mean()
            swy_mean = sideways["vaep_value"].mean()
            print(f"  {name:20s} forward {fwd_mean:+.5f} sideways {swy_mean:+.5f}")
            assert fwd_mean > swy_mean, (name, fwd_mean, swy_mean)


@requires_values
def test_team_season_vaep_beats_a_degenerate_value_column(statsbomb_values):
    """The naive form of this check has no power: summed team VAEP is dominated
    by action count, and action count alone correlates with goals at r=0.8755,
    so a constant vaep_value passes an r>0.6 floor. The floor here sits ABOVE
    that null. Measured: 0.9877."""
    goals = statsbomb_values[
        statsbomb_values["type_name"].str.contains("shot")
        & (statsbomb_values["result_name"] == "success")
    ]
    per_team_goals = goals.groupby("team_id").size().rename("goals")
    per_team_vaep = statsbomb_values.groupby("team_id")["vaep_value"].sum().rename("vaep")
    table = pd.concat([per_team_goals, per_team_vaep], axis=1).dropna()
    correlation = pearsonr(table["vaep"], table["goals"]).statistic
    print(f"\nteam-season VAEP vs goals (naive, includes goal actions): r={correlation:.4f}")
    assert len(table) > 90
    assert correlation > 0.95, correlation


@requires_values
def test_team_vaep_predicts_goals_beyond_action_volume_alone(statsbomb_values):
    """The honest version, and the one the methodology doc must quote.

    Excludes ALL shot attempts — successful and failed — so the correlation
    cannot re-count the goals it is predicting. Goal actions alone are 63.9%
    of mean team total VAEP; all shot actions net to 29.2% (mean of per-team
    ratios, 26.9% in aggregate). Excluding only the goals instead gives
    r = 0.7979; excluding the whole shooting channel, as here, gives 0.8801.

    Also normalises per game and keeps only full-season teams (>= 34 games,
    which retains 81 teams and drops the 17 sides whose only appearances are
    the 2-game Bundesliga sample).

    Measured: real 0.8801, permutation null 0.6483, volume-only null 0.7373.
    """
    # Exclude all shot attempts (goal actions alone are 63.9% of VAEP)
    non_goal = statsbomb_values[
        ~statsbomb_values["type_name"].str.contains("shot")
    ]

    # Count games per team (from the full dataset to identify full-season teams)
    games_per_team = statsbomb_values.groupby("team_id")["game_id"].nunique()
    full_season = games_per_team[games_per_team >= 34].index  # PL has 38 games, Bundesliga has 34

    # Aggregate per team-game for normalization
    per_team_game = non_goal[non_goal["team_id"].isin(full_season)].groupby(
        ["team_id", "game_id"]
    )["vaep_value"].sum().reset_index()
    per_team_game.columns = ["team_id", "game_id", "vaep_per_game"]

    # Count goals per team-game
    goals_by_game = statsbomb_values[
        statsbomb_values["type_name"].str.contains("shot")
        & (statsbomb_values["result_name"] == "success")
        & (statsbomb_values["team_id"].isin(full_season))
    ].groupby(["team_id", "game_id"]).size().reset_index(name="goals_per_game")

    # Merge and compute per-team aggregates
    merged = per_team_game.merge(goals_by_game, on=["team_id", "game_id"], how="left")
    merged["goals_per_game"] = merged["goals_per_game"].fillna(0)
    per_team = merged.groupby("team_id").agg(
        vaep=("vaep_per_game", "sum"),
        goals=("goals_per_game", "sum"),
        games=("game_id", "nunique"),
    ).reset_index()
    per_team["vaep_per_game"] = per_team["vaep"] / per_team["games"]
    per_team["goals_per_game"] = per_team["goals"] / per_team["games"]

    # Real correlation
    real_corr = pearsonr(per_team["vaep_per_game"], per_team["goals_per_game"]).statistic

    # Permutation null: destroys the value signal, keeps the volume
    rng = np.random.default_rng(0)
    perm_values = non_goal[non_goal["team_id"].isin(full_season)].copy()
    perm_values["vaep_value"] = rng.permutation(perm_values["vaep_value"].values)
    perm_per_team_game = perm_values.groupby(
        ["team_id", "game_id"]
    )["vaep_value"].sum().reset_index()
    perm_per_team_game.columns = ["team_id", "game_id", "vaep_per_game"]
    perm_merged = perm_per_team_game.merge(goals_by_game, on=["team_id", "game_id"], how="left")
    perm_merged["goals_per_game"] = perm_merged["goals_per_game"].fillna(0)
    perm_per_team = perm_merged.groupby("team_id").agg(
        vaep=("vaep_per_game", "sum"),
        goals=("goals_per_game", "sum"),
        games=("game_id", "nunique"),
    ).reset_index()
    perm_per_team["vaep_per_game"] = perm_per_team["vaep"] / perm_per_team["games"]
    perm_per_team["goals_per_game"] = perm_per_team["goals"] / perm_per_team["games"]
    perm_corr = pearsonr(perm_per_team["vaep_per_game"], perm_per_team["goals_per_game"]).statistic

    # Volume-only null: every action worth the same, so the sum IS action count
    vol_values = non_goal[non_goal["team_id"].isin(full_season)].copy()
    vol_values["vaep_value"] = vol_values["vaep_value"].mean()
    vol_per_team_game = vol_values.groupby(
        ["team_id", "game_id"]
    )["vaep_value"].sum().reset_index()
    vol_per_team_game.columns = ["team_id", "game_id", "vaep_per_game"]
    vol_merged = vol_per_team_game.merge(goals_by_game, on=["team_id", "game_id"], how="left")
    vol_merged["goals_per_game"] = vol_merged["goals_per_game"].fillna(0)
    vol_per_team = vol_merged.groupby("team_id").agg(
        vaep=("vaep_per_game", "sum"),
        goals=("goals_per_game", "sum"),
        games=("game_id", "nunique"),
    ).reset_index()
    vol_per_team["vaep_per_game"] = vol_per_team["vaep"] / vol_per_team["games"]
    vol_per_team["goals_per_game"] = vol_per_team["goals"] / vol_per_team["games"]
    vol_corr = pearsonr(vol_per_team["vaep_per_game"], vol_per_team["goals_per_game"]).statistic

    print(f"real {real_corr:.4f} | permutation null {perm_corr:.4f} | volume null {vol_corr:.4f}")
    print(f"edge over volume {real_corr - vol_corr:.4f}")
    assert real_corr > vol_corr + 0.08, (real_corr, vol_corr)
    assert real_corr > perm_corr + 0.15, (real_corr, perm_corr)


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

    Penalties alone are 0.027% of Wyscout actions (658 of 2,464,092), or 0.116%
    including free-kick shots. Concentrated on penalty takers, so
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
    assert 0.70 < means.loc["statsbomb", "p_scores"] < 1.00
    assert -0.70 < means.loc["wyscout", "vaep_value"] < -0.30
    assert 0.15 < means.loc["wyscout", "p_scores"] < 0.50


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
        ks_stats = payload["transfer"]["overall"][column]
        assert ks_stats["n_statsbomb"] == 200_000, ks_stats["n_statsbomb"]
        assert ks_stats["n_wyscout"] == 200_000, ks_stats["n_wyscout"]
        assert 0.05 <= ks_stats["ks_statistic"] <= 1.0, (column, ks_stats["ks_statistic"])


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
