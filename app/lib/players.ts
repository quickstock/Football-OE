/**
 * Server-only per-player data access. Deliberately split out of `data.ts`:
 * `data.ts` is imported by client components (e.g. `RankingsTable`), and
 * `node:fs`/`node:path` cannot be bundled into a client chunk -- Turbopack
 * fails the build with "the chunking context does not support external
 * modules" if a `'use client'` file transitively imports them.
 *
 * Only import this module from server components (page.tsx files without
 * `'use client'`, or `generateStaticParams`/`generateMetadata`). Both calls
 * here only ever run at `next build` time for a static export -- there is no
 * runtime filesystem dependency once the site is deployed.
 */
import fs from 'node:fs'
import path from 'node:path'
import type { PlayerDetail } from './types'

/**
 * Reads and parses `app/data/players/{playerId}.json`. Throws if the file is
 * missing: a ranked player with no detail file is a data-pipeline bug, not
 * something to render around.
 */
export function getPlayerDetail(playerId: number): PlayerDetail {
  const file = path.join(process.cwd(), 'data', 'players', `${playerId}.json`)
  const raw = fs.readFileSync(file, 'utf-8')
  return JSON.parse(raw) as PlayerDetail
}
