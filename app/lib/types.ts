/**
 * Types for the JSON contract written by `models/export_app_data.py`.
 *
 * These are hand-kept in sync with the exporter, not generated from it. If
 * the exporter's shape changes, update these types AND bump
 * `EXPECTED_SCHEMA_VERSION` in `data.ts` in the same change.
 */

/**
 * `xt_grid.json` -- the fitted expected-threat surface.
 *
 * `grid` is `w` rows of `l` columns, i.e. indexed `grid[y][x]`, y across the
 * pitch width and x along its length toward the opponent goal. Transposing it
 * yields a pitch that still looks plausible while being wrong, so both the
 * exporter and the frontend data layer assert the shape.
 */
export interface XtGridData {
  /** Cells along the pitch length (x). */
  l: number
  /** Cells across the pitch width (y). */
  w: number
  grid: number[][]
  n_actions: number
  n_games: number
  provider: string
  competitions: string[]
}

/** `chain.json` -- one real goal, action by action, for story chapter 2. */
export interface ChainStep {
  player: string
  type: string
  result: string
  /** Pitch metres, SPADL frame: [x along the length, y across the width]. */
  start: [number, number]
  end: [number, number]
  /**
   * null for shots, take-ons and defensive actions. xT prices MOVING the ball,
   * so only successful move actions carry a value. Null means "no value
   * defined", which is a different claim from 0 and must render differently.
   */
  xt: number | null
}

export interface ChainData {
  game_id: number
  competition_name: string
  team_name: string
  period_id: number
  minute: number
  n_actions: number
  total_xt: number
  steps: ChainStep[]
}

/** `corridors.json` -- where progression value is created, by third and channel. */
export interface CorridorCell {
  third: 'defensive' | 'middle' | 'attacking'
  channel: 'left' | 'centre' | 'right'
  value: number
  actions: number
  share: number
}

/** The five canonical channels, additive `channels_5` key on corridors.json. */
export type Channel5 =
  | 'wide_left'
  | 'half_space_left'
  | 'centre'
  | 'half_space_right'
  | 'wide_right'

export interface Corridor5Cell {
  third: 'defensive' | 'middle' | 'attacking'
  channel: Channel5
  value: number
  actions: number
}

export interface CorridorData {
  definition: string
  n_actions: number
  total_value: number
  cells: CorridorCell[]
  channels_5: {
    definition: string
    cells: Corridor5Cell[]
  }
}

export interface LicenseInfo {
  name: string
  source: string
  terms: string
  attribution_required: boolean
  attribution_text: string
}

/** One candidate feature set for an expectation model. */
export interface FeatureSetResult {
  n_features: number
  oof_r2: number
  split_half_r: number
}

/** Mean predicted over mean observed for one regime; 1.0 is calibrated. */
export interface RegimeCalibration {
  observed: number
  fitted_arm_ratio: number
  pooled_arm_ratio: number
}

export interface Meta {
  schema_version: number
  generated_at: string
  corpus: {
    description: string
    provider: string
    competitions: string[]
    season: string
    min_minutes_to_qualify: number
  }
  /**
   * Figures the methodology prose quotes. Exported rather than written into the
   * copy: the page shipped "1st of 86" long after the cohort became 85.
   */
  ground_truth: {
    kante: {
      cohort_size: number
      rank_all_eight: number
      rank_pressures_only: number
      rank_daoe: number
    }
  }
  /**
   * Calibration by regime and by training arm. A fact about the MODEL rather
   * than about any player, so it has no row in rankings.json to live on -- which
   * is why it is exported at all: the alternative was hard-coding the ratios
   * into the story's prose.
   */
  generalisation: {
    description: string
    n_holdout_games: number
    n_fit_games: { fitted: number; all: number }
    regimes: Record<
      string,
      {
        n_games: number
        scores: RegimeCalibration
        concedes: RegimeCalibration
      }
    >
  }
  /**
   * The bad-control result: two progression specifications, fit against
   * reliability. Exported because the better-fitting one is the one we do NOT
   * publish, and that claim is worthless without both numbers.
   */
  model_selection: {
    description: string
    published: FeatureSetResult
    opportunity: FeatureSetResult
    raw_rate_split_half_r: number
    n_player_seasons: number
  }
  counts: {
    rankings_players: number
    rankings_by_competition: Record<string, number>
  }
  confidence_intervals: {
    scale: string
    level: number
    method: string
    n_resamples: number
  }
  percentile_methodology: {
    paoe_primary: string
    paoe_secondary: string
    daoe_primary: string
    daoe_secondary: string
  }
  licenses: {
    statsbomb: LicenseInfo
    wyscout: LicenseInfo
  }
  known_limitations: {
    daoe_positioning: string
    not_a_combined_rating: string
  }
}

/**
 * The season-level PAOE block inside `players/{id}.json`. Same shape as the
 * PAOE fields on `RankingRow` but nested and pre-per90 raw totals included
 * (`actual`, `expected`, `value` are season totals; `per90` is the same
 * linear per-90 transform used everywhere else).
 */
export interface PaoeDetail {
  actual: number
  expected: number
  value: number
  per90: number
  ci_lower_per90: number
  ci_upper_per90: number
  /** Headline PAOE percentile — ranked WITHIN position_group. */
  percentile: number
  /** Secondary per-touch efficiency view. Less stable. Never the headline. */
  percentile_opportunity: number
}

export interface DaoeDetail {
  actual: number
  expected: number
  value: number
  per90: number
  ci_lower_per90: number
  ci_upper_per90: number
  /** Headline DAOE percentile — ranked WITHIN competition (league). */
  percentile_competition: number
  /** Secondary within-position view. */
  percentile_position: number
}

/** Progression component counts. Three independent definitions of "progressed the ball" --
 *  not mutually exclusive, so they must never be summed or shown as shares of a whole. */
export interface ProgressionComponents {
  /** Value-based primary definition: successful passes/crosses/dribbles gaining >5m. */
  prog_count: number
  /** Count-based: moves crossing into the final third. */
  final_third_count: number
  /** Count-based: moves crossing into the penalty area. */
  box_entry_count: number
  touches: number
}

/**
 * Defensive event counts. `pressures` + `ball_recoveries` + `duels` + `clearances` +
 * `blocks` + `fouls` + `dribbled_past` + `interceptions` are the eight disjoint event
 * types DAOE's target is built on -- they sum exactly to `daoe.actual`. `counterpressures`
 * is a subset of `pressures` (reported separately, never added again on top).
 */
export interface DefensiveComponents {
  pressures: number
  counterpressures: number
  ball_recoveries: number
  duels: number
  clearances: number
  blocks: number
  fouls: number
  dribbled_past: number
  interceptions: number
}

/** One match's raw (not per-90) actual/expected/value for a layer. */
export interface MatchLayerValue {
  actual: number
  expected: number
  value: number
}

export interface MatchLogEntry {
  game_id: number
  opponent_team_id: number
  is_home: boolean
  minutes: number
  paoe: MatchLayerValue
  daoe: MatchLayerValue
}

/** `players/{player_id}.json` -- full per-player detail. */
export interface PlayerDetail {
  player_id: number
  player_name: string
  team_id: number
  team_name: string
  competition_name: string
  position_group: string
  coarse_role: string
  matches: number
  minutes: number
  paoe: PaoeDetail
  daoe: DaoeDetail
  progression_components: ProgressionComponents
  defensive_components: DefensiveComponents
  match_log: MatchLogEntry[]
  /**
   * Where this player's progression starts: the same five-channel × three-third
   * grid as the corridors chapter, additive export. Empty array = no qualifying
   * progressive actions, which renders as an empty grid rather than crashing.
   */
  progression_zones: Corridor5Cell[]
}

/** One row of `rankings.json` — one publishable player-season. */
export interface RankingRow {
  player_id: number
  player_name: string
  team_id: number
  team_name: string
  competition_name: string
  position_group: string
  coarse_role: string
  matches: number
  minutes: number
  touches: number

  paoe_actual: number
  paoe_expected: number
  paoe_value: number
  paoe_per90: number
  paoe_ci_lower_per90: number
  paoe_ci_upper_per90: number
  /** Headline PAOE percentile — ranked WITHIN position_group. Never compare across positions. */
  paoe_percentile: number
  /** Secondary per-touch efficiency view. Less stable. Never the headline. */
  paoe_percentile_opportunity: number

  daoe_actual: number
  daoe_expected: number
  daoe_value: number
  daoe_per90: number
  daoe_ci_lower_per90: number
  daoe_ci_upper_per90: number
  /** Headline DAOE percentile — ranked WITHIN competition (league). Never use the pooled percentile. */
  daoe_percentile_competition: number
  /** Secondary within-position view. */
  daoe_percentile_position: number
}
