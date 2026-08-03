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
GAMES_PARQUET = PROCESSED_DIR / "games.parquet"
TEAM_STYLE_PARQUET = PROCESSED_DIR / "team_style.parquet"
# Games build_spadl refused, with the evidence for each. Written so downstream
# builds can tell a KNOWN exclusion from an unexpected mismatch, instead of
# having to weaken their own "every row must join a game" assertions.
QUARANTINED_GAMES_JSON = PROCESSED_DIR / "quarantined_games.json"
# Validation figures the papers and the site quote: split-half reliability,
# cross-era correlation, calibration by regime, the Kante ground-truth ranks.
# Committed, because a number with no artifact behind it drifts (PAOE's
# bad-control R2 was quoted as 0.538/0.396 against an artifact reading
# 0.539/0.397).
VALIDATION_METRICS_JSON = ARTIFACTS_DIR / "validation_metrics.json"
PLAYER_BASE_PARQUET = PROCESSED_DIR / "player_match_base.parquet"

STATSBOMB_OPEN_DATA_BASE = (
    "https://raw.githubusercontent.com/hudl/open-data/master/data"
)


@dataclass(frozen=True)
class CompetitionTarget:
    competition_name: str
    season_name: str
    expected_matches: int


# The men's multi-team pool: everything we download, convert and SCORE.
#
# NOTE this is deliberately NOT the same set the value backbone is fitted on --
# see BACKBONE_TRAIN_POOL below. Scoring a match does not require having trained
# on it, and for most of this pool we specifically do not want to have.
#
# Selected from ``docs/corpus-inventory.csv``, which checks every StatsBomb
# competition-season for team coverage, match count, era and gender. The rule is
# that a season must be a genuine multi-team competition: 55 of the 80 entries in
# open data are single-club archives (one team in 100% of matches) and are
# disqualified, because fitting a value surface on one club's style is exactly
# the bias this pool exists to avoid.
#
# 1. Bundesliga 2015/16 WAS in this pool and has been REMOVED: its 34 matches are
# Bayer Leverkusen in 100% of them, so it was a single-club archive sitting
# inside the training data (2.2% of it) the whole time.
#
# Women's competitions are excluded by decision, not by quality — 1,310 matches
# are available and are a separate call.
STATSBOMB_TARGETS = [
    # Big-5 club football, 2015/16. The core, and the era rankings publish for.
    CompetitionTarget("Premier League", "2015/2016", 380),
    CompetitionTarget("La Liga", "2015/2016", 380),
    CompetitionTarget("Serie A", "2015/2016", 380),
    CompetitionTarget("Ligue 1", "2015/2016", 377),
    # Club football outside the Big-5.
    CompetitionTarget("Indian Super league", "2021/2022", 115),
    # International tournaments, 2018-2024.
    CompetitionTarget("FIFA World Cup", "2018", 64),
    CompetitionTarget("FIFA World Cup", "2022", 64),
    CompetitionTarget("African Cup of Nations", "2023", 52),
    CompetitionTarget("UEFA Euro", "2020", 51),
    CompetitionTarget("UEFA Euro", "2024", 51),
    CompetitionTarget("Copa America", "2024", 32),
]
# FIFA World Cup 1974 (6 matches, one team in 83% of them) is deliberately out:
# too sparse to be a competition and 40 years off the era of everything else.
#
# The Barcelona-heavy La Liga 2004-2021 archive is still NOT fetched — 11 of its
# 12 seasons are 31-38 matches with Barcelona in 100%, so it is a single-club
# archive by another name.


# The subset the possession-value backbone (xT + VAEP) is FITTED on.
#
# One homogeneous regime: top-division European club football, one season, one
# era. Everything else in STATSBOMB_TARGETS is scored by a model that never saw
# it, which is the same arrangement Wyscout has always had here.
#
# Why not fit on all 1,946:
#   * The published rankings are Premier League and La Liga 2015/16. The value
#     of a pass is what we are measuring players against, so it should be
#     calibrated to the football they actually played, not averaged with the
#     knockout stage of a World Cup six years later.
#   * The additions are not a bigger sample of the same thing. International
#     tournaments carry different base rates (assembled squads, knockout
#     caution, extra time), and the Indian Super League is a different standard
#     of play. Pooling them shifts the surface away from the regime we publish.
#   * Held out, those 429 matches become a generalisation TEST — does a surface
#     fitted on 2015/16 European club football price 2024 international football
#     sensibly? That is a stronger claim than "we trained on more", and it is
#     measurable. Training on them destroys the test and buys 1.25x the rows.
#
# This is an empirical question, not a matter of taste: `make backbone-compare`
# fits both and reports out-of-fold performance on a held-out Big-5 set.
BACKBONE_TRAIN_POOL = [
    CompetitionTarget("Premier League", "2015/2016", 380),
    CompetitionTarget("La Liga", "2015/2016", 380),
    CompetitionTarget("Serie A", "2015/2016", 380),
    CompetitionTarget("Ligue 1", "2015/2016", 377),
]

BACKBONE_TRAIN_COMPETITIONS = tuple(
    sorted({target.competition_name for target in BACKBONE_TRAIN_POOL})
)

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

# ---------------------------------------------------------------- Phase 3
PROGRESSION_PARQUET = PROCESSED_DIR / "player_match_progression.parquet"
WYSCOUT_PLAYER_BASE_PARQUET = PROCESSED_DIR / "wyscout_player_match_base.parquet"
PAOE_SEASON_PARQUET = PROCESSED_DIR / "paoe_player_season.parquet"

PAOE_MODEL_PRIMARY = ARTIFACTS_DIR / "paoe_model_primary.txt"
PAOE_MODEL_OPPORTUNITY = ARTIFACTS_DIR / "paoe_model_opportunity.txt"
PAOE_MODEL_CROSS_ERA = ARTIFACTS_DIR / "paoe_model_cross_era.txt"
PAOE_METRICS_JSON = ARTIFACTS_DIR / "paoe_metrics.json"
PAOE_FEATURE_NAMES_JSON = ARTIFACTS_DIR / "paoe_feature_names.json"

PAOE_CV_SPLITS = 5          # GroupKFold folds, grouped by player_id
PAOE_BOOTSTRAP_RESAMPLES = 1000
PAOE_CI_LEVEL = 0.90
PAOE_MIN_MINUTES = 900      # qualification threshold for stability reporting

# Pitch zoning for the starting-zone distribution feature (4 x-bands x 3 y-lanes).
ZONE_X_BANDS = 4
ZONE_Y_LANES = 3

# ---------------------------------------------------------------- Phase 4
DEFENSIVE_EVENTS_PARQUET = PROCESSED_DIR / "defensive_events.parquet"
DEFENSIVE_PARQUET = PROCESSED_DIR / "player_match_defensive.parquet"
DAOE_SEASON_PARQUET = PROCESSED_DIR / "daoe_player_season.parquet"

DAOE_MODEL = ARTIFACTS_DIR / "daoe_model.txt"
DAOE_METRICS_JSON = ARTIFACTS_DIR / "daoe_metrics.json"
DAOE_FEATURE_NAMES_JSON = ARTIFACTS_DIR / "daoe_feature_names.json"

# The defensive event set, measured in the Phase 4 probe. Pressure is 45% of the
# total and is absent from SPADL entirely, which is why this layer reads raw JSON.
DEFENSIVE_EVENT_TYPES = (
    "Pressure", "Ball Recovery", "Duel", "Clearance", "Block",
    "Foul Committed", "Dribbled Past", "Interception",
)
DAOE_CV_SPLITS = 5
DAOE_BOOTSTRAP_RESAMPLES = 1000
DAOE_CI_LEVEL = 0.90
DAOE_MIN_MINUTES = 900

# ---------------------------------------------------------------- Phase 5
# Static JSON export -- the only bridge between the Python analysis and the
# Next.js frontend (app/). Committed to the repo (small, derived, versioned)
# so Vercel builds are hermetic: no runtime database, no API routes.
APP_DATA_DIR = REPO_ROOT / "app" / "data"
APP_META_JSON = APP_DATA_DIR / "meta.json"
APP_RANKINGS_JSON = APP_DATA_DIR / "rankings.json"
APP_PLAYERS_DIR = APP_DATA_DIR / "players"
# The fitted xT surface, re-exported for the frontend so the scrollytelling
# section can draw the REAL value grid rather than a decorative gradient. Copied
# through the exporter (not hand-placed in app/data) so `make export` alone
# still reproduces every file the app reads.
APP_XT_GRID_JSON = APP_DATA_DIR / "xt_grid.json"
# Story-mode chapter data. Both are derived from the SPADL + action-value tables
# at export time, not hand-curated, so `make export` reproduces them.
APP_CHAIN_JSON = APP_DATA_DIR / "chain.json"
APP_CORRIDORS_JSON = APP_DATA_DIR / "corridors.json"

# The possession chain drawn action-by-action in story chapter 2, anchored by the
# goal that ends it. SPADL has no possession ids, so the chain is reconstructed
# as the maximal run of consecutive same-team actions in the same period ending
# at this shot. Anchoring on (game, action) rather than a reconstructed chain
# index keeps the selection stable if the upstream table is ever rebuilt.
#
# Chelsea v Everton, 2015/16 Premier League, 63rd minute: John Terry wins the ball in his own
# box, six touches move it almost nowhere, then one Fabregas pass and one Diego
# Costa carry are worth more than everything before them combined. Chosen because
# that shape IS the argument the chapter makes -- a tally counts twelve actions,
# the value model says two of them mattered.
CHAIN_GAME_ID = 3754125
CHAIN_GOAL_ACTION_ID = 1673

# Bumped whenever the exported JSON shape changes incompatibly; the frontend
# asserts this at build time so a schema change cannot silently ship a broken
# page.
EXPORT_SCHEMA_VERSION = 1
