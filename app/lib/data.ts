/**
 * The typed data layer. This is the ONLY place that reads `app/data/*.json`
 * (per-player files are read by the server-only sibling `players.ts`, kept
 * separate so `node:fs` never gets pulled into a client bundle -- see that
 * file's header comment).
 *
 * `meta.json` and `rankings.json` are statically imported, so their contents
 * are inlined at `next build` time (this is a static export: no runtime
 * fetch, no API route, no database). Importing this module anywhere runs the
 * schema check below immediately, at build time -- a mismatch throws, which
 * fails `next build` rather than shipping a page rendered against the wrong
 * shape.
 */
import metaJson from '../data/meta.json'
import rankingsJson from '../data/rankings.json'
import xtGridJson from '../data/xt_grid.json'
import chainJson from '../data/chain.json'
import corridorsJson from '../data/corridors.json'
import type { Meta, RankingRow, XtGridData, ChainData, CorridorData } from './types'

/** The schema version this build of the frontend was written against. */
const EXPECTED_SCHEMA_VERSION = 1

if (metaJson.schema_version !== EXPECTED_SCHEMA_VERSION) {
  throw new Error(
    `app/data/meta.json has schema_version ${metaJson.schema_version}, but this ` +
      `frontend build expects ${EXPECTED_SCHEMA_VERSION}. The export pipeline ` +
      '(models/export_app_data.py) and the frontend data layer (app/lib/data.ts, ' +
      'app/lib/types.ts) have drifted apart. Update the types to match the new ' +
      'export shape and bump EXPECTED_SCHEMA_VERSION only once they do -- ' +
      'do not ship a page rendered against an unverified schema.'
  )
}

export const meta: Meta = metaJson as Meta
export const rankings: RankingRow[] = rankingsJson as RankingRow[]

/**
 * The fitted expected-threat surface, re-exported by `models/export_app_data.py`
 * from the Phase 2 artifact. The scrollytelling canvas renders this directly.
 */
export const xtGrid: XtGridData = xtGridJson as XtGridData

/** Story chapter 2: one goal, action by action. */
export const chain: ChainData = chainJson as ChainData

/** Story chapter 4: progression value by third and channel. */
export const corridors: CorridorData = corridorsJson as CorridorData

if (xtGrid.grid.length !== xtGrid.w || xtGrid.grid.some((row) => row.length !== xtGrid.l)) {
  throw new Error(
    `app/data/xt_grid.json is ${xtGrid.grid.length}x${xtGrid.grid[0]?.length} but declares ` +
      `w=${xtGrid.w}, l=${xtGrid.l}. The canvas indexes this as grid[y][x]; a transposed ` +
      'grid would render a plausible-looking but wrong pitch surface, so fail the build here.'
  )
}

/** Distinct competition names present in the rankings, in the order meta.json lists them. */
export function competitionOptions(): string[] {
  const present = new Set(rankings.map((r) => r.competition_name))
  return meta.corpus.competitions.filter((c) => present.has(c))
}

/** Distinct position groups present in the rankings, in a fixed football-shaped order. */
export function positionGroupOptions(): string[] {
  const order = ['GK', 'CB', 'FB', 'CM', 'W', 'CF']
  const present = new Set(rankings.map((r) => r.position_group))
  const known = order.filter((p) => present.has(p))
  const unknown = [...present].filter((p) => !order.includes(p)).sort()
  return [...known, ...unknown]
}

/** Every publishable player id, for `generateStaticParams` on the player detail route. */
export function playerIds(): number[] {
  return rankings.map((r) => r.player_id)
}
