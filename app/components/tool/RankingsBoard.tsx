'use client'

import { useMemo, useState } from 'react'
import Link from 'next/link'
import { HoverProvider, useHover } from './HoverProvider'
import { SegmentedControl } from '../ui/SegmentedControl'
import { Delta, DeltaBar } from '../ui/Delta'
import { CIStrip } from './CIStrip'
import { formatPercentile, positionGroupLabel } from '@/lib/format'
import type { Metric } from '@/lib/color'
import type { RankingRow } from '@/lib/types'

type SortKey = 'paoe_per90' | 'daoe_per90' | 'minutes' | 'player_name'

const POSITIONS = ['All', 'GK', 'CB', 'FB', 'CM', 'W', 'CF']

/**
 * The rankings board, rebuilt after Basket OE's ShotValueBoard.
 *
 * The structural choices that come from the reference, and why each survives
 * the port:
 *
 *  - A sticky control bar owns every filter, so one row of controls scopes the
 *    whole board and nothing below it can disagree with it.
 *  - The board is an `<ol>` of full-width `<Link>` rows, not a `<table>`. Every
 *    row is one tap target to that player's page, which is the actual job of a
 *    leaderboard; a table makes the name a small link inside a wide row.
 *  - Separate desktop grid and mobile stack, both authored. The mobile row is
 *    not the desktop row reflowed — it drops to the headline figure plus one
 *    supporting line, because at 390px a six-column grid is unreadable.
 *  - A diverging bar next to every headline number, so scanning the column reads
 *    as a shape rather than as a list of digits to compare by eye.
 *
 * What is NOT from the reference, and is kept from this project: the hover
 * context (so a row and the strip highlight together), the CI shown for the
 * hovered player only, and the hard rule that PAOE ranks within position group
 * while DAOE ranks within league — the two layers are never pooled or combined.
 */
export function RankingsBoard({ rows }: { rows: RankingRow[] }) {
  return (
    <HoverProvider>
      <Board rows={rows} />
    </HoverProvider>
  )
}

function Board({ rows }: { rows: RankingRow[] }) {
  const [metric, setMetric] = useState<Metric>('paoe')
  const [competition, setCompetition] = useState('All')
  const [position, setPosition] = useState('All')
  const [minMinutes, setMinMinutes] = useState(900)
  const [sort, setSort] = useState<SortKey>('paoe_per90')
  const [dir, setDir] = useState<'asc' | 'desc'>('desc')

  const competitions = useMemo(
    () => ['All', ...['Premier League', 'La Liga'].filter((c) => rows.some((r) => r.competition_name === c))],
    [rows]
  )

  // Season is a single value today. It is rendered as a control anyway so the
  // board already has the affordance the multi-season corpus will need, and so
  // the reader can see at a glance what scope they are looking at.
  const seasons = useMemo(() => ['2015/16'], [])
  const [season, setSeason] = useState(seasons[0])

  const valueOf = (r: RankingRow) => (metric === 'paoe' ? r.paoe_per90 : r.daoe_per90)
  const digits = metric === 'paoe' ? 3 : 2
  const pctlOf = (r: RankingRow) =>
    metric === 'paoe' ? r.paoe_percentile : r.daoe_percentile_competition
  const pctlScope = metric === 'paoe' ? 'in position group' : 'in league'

  const filtered = useMemo(
    () =>
      rows.filter(
        (r) =>
          (competition === 'All' || r.competition_name === competition) &&
          (position === 'All' || r.position_group === position) &&
          r.minutes >= minMinutes
      ),
    [rows, competition, position, minMinutes]
  )

  const sorted = useMemo(() => {
    const mul = dir === 'asc' ? 1 : -1
    const key: SortKey = sort === 'paoe_per90' || sort === 'daoe_per90'
      ? (metric === 'paoe' ? 'paoe_per90' : 'daoe_per90')
      : sort
    return [...filtered].sort((a, b) =>
      key === 'player_name'
        ? mul * a.player_name.localeCompare(b.player_name)
        : mul * ((a[key] as number) - (b[key] as number))
    )
  }, [filtered, sort, dir, metric])

  const onSort = (k: SortKey) => {
    if (k === sort) setDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    else {
      setSort(k)
      setDir(k === 'player_name' ? 'asc' : 'desc')
    }
  }

  const GRID = 'grid-cols-[2.5rem_minmax(0,1fr)_5.5rem_6rem_9rem]'

  return (
    <div>
      {/* ---- sticky controls ---- */}
      <div className="sticky top-14 z-20 border-b border-line bg-paper">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-5 gap-y-3 px-5 py-3 sm:px-8">
          <SegmentedControl
            ariaLabel="Metric"
            options={[
              { value: 'paoe', label: 'Progression', shortLabel: 'Prog' },
              { value: 'daoe', label: 'Defensive', shortLabel: 'Def' },
            ]}
            value={metric}
            onChange={(m) => setMetric(m as Metric)}
          />
          <SegmentedControl
            ariaLabel="Season"
            options={seasons.map((s) => ({ value: s, label: s, shortLabel: `'${s.slice(2, 4)}` }))}
            value={season}
            onChange={setSeason}
          />
          <SegmentedControl
            ariaLabel="Competition"
            options={competitions.map((c) => ({
              value: c,
              label: c === 'All' ? 'Both' : c,
              shortLabel: c === 'All' ? 'Both' : c === 'Premier League' ? 'PL' : 'LL',
            }))}
            value={competition}
            onChange={setCompetition}
          />
          <SegmentedControl
            ariaLabel="Position"
            options={POSITIONS.map((p) => ({ value: p, label: p }))}
            value={position}
            onChange={setPosition}
          />
          <label className="flex items-center gap-2.5">
            <span className="font-display text-[11px] font-medium uppercase tracking-wider text-ink-faint">
              Floor
            </span>
            <input
              type="range"
              min={900}
              max={3400}
              step={50}
              value={minMinutes}
              onChange={(e) => setMinMinutes(Number(e.target.value))}
              className="w-24 accent-ink sm:w-36"
              aria-label="Minimum minutes played"
            />
            <span className="tnum w-20 font-mono text-xs text-ink-soft">
              ≥ {minMinutes.toLocaleString()} min
            </span>
          </label>
          <span className="tnum ml-auto font-mono text-xs text-ink-faint">
            {sorted.length} players
          </span>
        </div>
      </div>

      <div className="mx-auto max-w-6xl px-5 pb-16 pt-8 sm:px-8 sm:pt-12">
        <h1 className="font-display text-3xl font-bold tracking-tight text-ink sm:text-4xl">
          {metric === 'paoe' ? 'Progression' : 'Defensive volume'} · Over Expected
        </h1>
        <p className="mt-2 max-w-2xl font-serif text-sm leading-relaxed text-ink-soft">
          {metric === 'paoe' ? (
            <>
              Possession value added by passes, crosses and dribbles that move the ball toward goal,
              against what a comparable player in the same role, league, team context and game state
              was expected to produce. Percentiles are within position group — progression is not
              comparable across groups.
            </>
          ) : (
            <>
              Pressures, recoveries, duels, blocks and interceptions against what the role and the
              team&apos;s pressing style predict. Percentiles are within league. This measures
              defensive <em>volume</em>, never positioning.
            </>
          )}
        </p>

        {/* ---- distribution strip: the shape a sorted column cannot show ---- */}
        <div className="mt-8">
          <CIStrip rows={filtered} allRows={rows} metric={metric} />
        </div>

        {/* ---- desktop header ---- */}
        <div className={`mt-10 hidden ${GRID} items-end gap-x-4 border-b border-line pb-2 sm:grid`}>
          <span />
          <SortHeader k="player_name" label="Player" sort={sort} dir={dir} onSort={onSort} />
          <SortHeader k="minutes" label="Minutes" sort={sort} dir={dir} onSort={onSort} className="text-right" />
          <span className="text-right font-display text-[11px] font-medium uppercase tracking-wider text-ink-faint">
            Percentile
          </span>
          <SortHeader
            k={metric === 'paoe' ? 'paoe_per90' : 'daoe_per90'}
            label={metric === 'paoe' ? 'PAOE / 90' : 'DAOE / 90'}
            sort={sort}
            dir={dir}
            onSort={onSort}
            className="text-right"
          />
        </div>

        {sorted.length === 0 ? (
          <p className="py-16 text-center text-sm text-ink-faint">
            No player clears that combination. Lower the minutes floor or widen the filters.
          </p>
        ) : (
          <ol>
            {sorted.map((r, i) => (
              <Row
                key={r.player_id}
                r={r}
                i={i}
                grid={GRID}
                metric={metric}
                digits={digits}
                value={valueOf(r)}
                pctl={pctlOf(r)}
                pctlScope={pctlScope}
              />
            ))}
          </ol>
        )}

        <p className="mt-8 max-w-2xl font-serif text-xs leading-relaxed text-ink-faint">
          Every figure carries a 90% bootstrap interval; hover a row to see it on the strip above.
          Nothing here combines the two layers into a single score — they measure different things.{' '}
          <Link href="/methodology" className="underline underline-offset-2 transition-colors duration-150 hover:text-ink">
            Methodology
          </Link>
          .
        </p>
      </div>
    </div>
  )
}

function Row({
  r, i, grid, metric, digits, value, pctl, pctlScope,
}: {
  r: RankingRow
  i: number
  grid: string
  metric: Metric
  digits: number
  value: number
  pctl: number
  pctlScope: string
}) {
  const { id, hover, togglePin } = useHover()
  const on = id === r.player_id

  return (
    <li
      onMouseEnter={() => hover(r.player_id)}
      onMouseLeave={() => hover(null)}
      onPointerDown={(e) => {
        // Touch has no hover: a tap pins, so the strip above keeps showing this
        // player's interval while the reader looks at it.
        if (e.pointerType !== 'mouse') togglePin(r.player_id)
      }}
    >
      <Link
        href={`/player/${r.player_id}`}
        className="group block border-b border-line-soft transition-colors duration-150 hover:bg-wash"
        style={on ? { background: 'var(--color-wash)' } : undefined}
      >
        {/* desktop */}
        <div className={`hidden ${grid} items-center gap-x-4 py-3 sm:grid`}>
          <span className="tnum text-right font-mono text-sm text-ink-faint">{i + 1}</span>
          <span className="min-w-0">
            <span className="block truncate font-display text-[15px] font-semibold text-ink">
              {r.player_name}
            </span>
            <span className="block truncate text-xs text-ink-soft">
              {r.team_name} · {positionGroupLabel(r.position_group)} · {r.competition_name}
            </span>
          </span>
          <span className="tnum text-right font-mono text-sm text-ink-soft">
            {r.minutes.toLocaleString()}
          </span>
          <span className="tnum text-right font-mono text-sm text-ink-soft">
            {formatPercentile(pctl)}
            <span className="block text-[10px] text-ink-faint">{pctlScope}</span>
          </span>
          <span className="flex items-center justify-end gap-3">
            <DeltaBar value={value} metric={metric} />
            <Delta value={value} metric={metric} decimals={digits} className="w-16 text-right text-base" />
          </span>
        </div>

        {/* mobile */}
        <div className="flex flex-col gap-1.5 py-3 sm:hidden">
          <span className="flex items-baseline gap-2.5">
            <span className="tnum w-7 text-right font-mono text-xs text-ink-faint">{i + 1}</span>
            <span className="min-w-0 flex-1 truncate font-display text-[15px] font-semibold text-ink">
              {r.player_name}
            </span>
            <Delta value={value} metric={metric} decimals={digits} className="text-base" />
          </span>
          <span className="flex items-center gap-2.5 pl-9 text-xs text-ink-soft">
            <span className="min-w-0 flex-1 truncate">
              {r.team_name} · {formatPercentile(pctl)} {pctlScope}
            </span>
            <DeltaBar value={value} metric={metric} className="w-14" />
          </span>
        </div>
      </Link>
    </li>
  )
}

function SortHeader({
  k, label, sort, dir, onSort, className = '',
}: {
  k: SortKey
  label: string
  sort: SortKey
  dir: 'asc' | 'desc'
  onSort: (k: SortKey) => void
  className?: string
}) {
  const active = sort === k
  return (
    <button
      type="button"
      onClick={() => onSort(k)}
      aria-pressed={active}
      className={`font-display text-[11px] font-medium uppercase tracking-wider transition-colors duration-150 ${
        active ? 'text-ink' : 'text-ink-faint hover:text-ink-soft'
      } ${className}`}
    >
      {label}
      <span className="ml-1 inline-block w-2 font-mono">
        {active ? (dir === 'desc' ? '↓' : '↑') : ''}
      </span>
    </button>
  )
}
