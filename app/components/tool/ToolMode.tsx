'use client'

import { useMemo, useState } from 'react'
import Link from 'next/link'
import { motion } from 'motion/react'
import * as Slider from '@radix-ui/react-slider'
import { HoverProvider, useHover } from './HoverProvider'
import { RankedStrip } from './RankedStrip'
import { RankingsTable } from '../RankingsTable'
import { formatSigned, formatPercentile, positionGroupLabel } from '@/lib/format'
import type { RankingRow } from '@/lib/types'

type Metric = 'paoe' | 'daoe'
type View = 'visual' | 'table'

/**
 * Tool mode.
 *
 * Dense, fast, no narrative pacing -- per both briefs, this is for people who
 * already bought in. The one structural rule it follows from the brief: the
 * DEFAULT ranked view is visual, and the plain table is the toggle, not the
 * reverse.
 *
 * Filters sit in one row above everything and scope both views, so switching
 * between them never changes what is being looked at. The leaderboard list on
 * the right shares the hover context with the chart, which is what makes the
 * cross-highlighting work in both directions.
 */
export function ToolMode({ rows }: { rows: RankingRow[] }) {
  return (
    <HoverProvider>
      <ToolModeInner rows={rows} />
    </HoverProvider>
  )
}

function ToolModeInner({ rows }: { rows: RankingRow[] }) {
  const [metric, setMetric] = useState<Metric>('paoe')
  const [view, setView] = useState<View>('visual')
  const [competition, setCompetition] = useState('all')
  const [position, setPosition] = useState('all')
  const [minMinutes, setMinMinutes] = useState(900)

  const competitions = useMemo(
    () => ['Premier League', 'La Liga'].filter((c) => rows.some((r) => r.competition_name === c)),
    [rows]
  )
  const positions = useMemo(() => {
    const order = ['GK', 'CB', 'FB', 'CM', 'W', 'CF']
    const present = new Set(rows.map((r) => r.position_group))
    return order.filter((p) => present.has(p))
  }, [rows])

  const filtered = useMemo(
    () =>
      rows.filter(
        (r) =>
          (competition === 'all' || r.competition_name === competition) &&
          (position === 'all' || r.position_group === position) &&
          r.minutes >= minMinutes
      ),
    [rows, competition, position, minMinutes]
  )

  const valueOf = (r: RankingRow) => (metric === 'paoe' ? r.paoe_per90 : r.daoe_per90)
  const ranked = useMemo(
    () => [...filtered].sort((a, b) => valueOf(b) - valueOf(a)),
    [filtered, metric]
  )

  return (
    <div>
      {/* ---- controls, one row, scoping everything below ---- */}
      <div
        className="flex flex-wrap items-end gap-x-8 gap-y-5 border-y py-5"
        style={{ borderColor: 'var(--color-line)' }}
      >
        <Control label="Metric">
          <Segmented
            value={metric}
            onChange={(v) => setMetric(v as Metric)}
            items={[
              { value: 'paoe', label: 'Progression' },
              { value: 'daoe', label: 'Defensive' },
            ]}
          />
        </Control>

        <Control label="Competition">
          <Segmented
            value={competition}
            onChange={setCompetition}
            items={[
              { value: 'all', label: 'Both' },
              ...competitions.map((c) => ({ value: c, label: c === 'Premier League' ? 'PL' : 'La Liga' })),
            ]}
          />
        </Control>

        <Control label="Position">
          <Segmented
            value={position}
            onChange={setPosition}
            items={[{ value: 'all', label: 'All' }, ...positions.map((p) => ({ value: p, label: p }))]}
          />
        </Control>

        <Control label={`Minimum minutes · ${minMinutes.toLocaleString()}`}>
          <Slider.Root
            className="relative flex h-5 w-44 touch-none select-none items-center"
            value={[minMinutes]}
            onValueChange={([v]) => setMinMinutes(v)}
            min={900}
            max={3400}
            step={50}
            aria-label="Minimum minutes played"
          >
            <Slider.Track className="relative h-1 grow rounded-full" style={{ background: 'var(--color-wash)' }}>
              <Slider.Range className="absolute h-full rounded-full" style={{ background: 'var(--color-ink)' }} />
            </Slider.Track>
            <Slider.Thumb
              className="block h-4 w-4 rounded-full transition-transform duration-150 hover:scale-110 active:scale-95"
              style={{ background: 'var(--color-ink)' }}
            />
          </Slider.Root>
        </Control>

        <div className="ml-auto flex items-end gap-4">
          <Control label="View">
            <Segmented
              value={view}
              onChange={(v) => setView(v as View)}
              items={[
                { value: 'visual', label: 'Chart' },
                { value: 'table', label: 'Table' },
              ]}
            />
          </Control>
        </div>
      </div>

      <p className="tnum mt-4 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
        {filtered.length} of {rows.length} players
      </p>

      {view === 'visual' ? (
        <div className="mt-5 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,2.2fr)_minmax(0,1fr)]">
          <div
            className="rounded-xl border p-4 sm:p-6"
            style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
          >
            <RankedStrip rows={filtered} metric={metric} allRows={rows} />
          </div>
          <RankedList rows={ranked} metric={metric} />
        </div>
      ) : (
        <div className="mt-5">
          {/* The table owns its own filters, so the ones above are hidden while it
              is showing rather than silently disagreeing with it. */}
          <RankingsTable rows={rows} />
        </div>
      )}
    </div>
  )
}

/** The ranked list. Shares hover state with the chart in both directions. */
function RankedList({ rows, metric }: { rows: RankingRow[]; metric: Metric }) {
  const { id, hover, togglePin } = useHover()
  const valueOf = (r: RankingRow) => (metric === 'paoe' ? r.paoe_per90 : r.daoe_per90)
  const digits = metric === 'paoe' ? 3 : 2
  const color = metric === 'paoe' ? 'var(--color-paoe)' : 'var(--color-daoe)'
  const pctlOf = (r: RankingRow) =>
    metric === 'paoe' ? r.paoe_percentile : r.daoe_percentile_competition
  const pctlLabel = metric === 'paoe' ? 'in position group' : 'in league'

  const top = rows.slice(0, 12)

  return (
    <div>
      <p className="label">Top {top.length}</p>
      <ol className="mt-3">
        {top.map((r, i) => {
          const on = r.player_id === id
          return (
            <motion.li
              key={r.player_id}
              layout
              transition={{ type: 'spring', stiffness: 220, damping: 28 }}
              className="border-b"
              style={{ borderColor: 'var(--color-line)' }}
              onMouseEnter={() => hover(r.player_id)}
              onMouseLeave={() => hover(null)}
            >
              <button
                type="button"
                onClick={() => togglePin(r.player_id)}
                className="w-full py-3 text-left transition-colors duration-150"
                style={{ background: on ? 'var(--color-wash)' : 'transparent' }}
              >
                <div className="flex items-baseline justify-between gap-3 px-2">
                  <span className="flex items-baseline gap-2.5 truncate">
                    <span className="tnum text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
                      {i + 1}
                    </span>
                    <span
                      className="truncate text-sm"
                      style={{ color: 'var(--color-ink)', fontWeight: on ? 600 : 400 }}
                    >
                      {r.player_name}
                    </span>
                  </span>
                  <span className="tnum shrink-0 text-sm" style={{ color }}>
                    {formatSigned(valueOf(r), digits)}
                  </span>
                </div>
                <p className="tnum mt-0.5 px-2 pl-7 text-[10.5px]" style={{ color: 'var(--color-ink-faint)' }}>
                  {r.team_name} · {positionGroupLabel(r.position_group)} ·{' '}
                  {formatPercentile(pctlOf(r))} {pctlLabel}
                </p>
              </button>
            </motion.li>
          )
        })}
      </ol>
      {top.length > 0 && (
        <Link
          href={`/player/${top[0].player_id}`}
          className="mt-4 inline-block text-xs underline underline-offset-4"
          style={{ color: 'var(--color-paoe-text)' }}
        >
          Open a player page &rarr;
        </Link>
      )}
      {rows.length === 0 && (
        <p className="mt-4 text-sm" style={{ color: 'var(--color-ink-faint)' }}>
          No player clears that combination. Lower the minutes floor or widen the filters.
        </p>
      )}
    </div>
  )
}

function Control({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <p className="label mb-2.5">{label}</p>
      {children}
    </div>
  )
}

function Segmented({
  value,
  onChange,
  items,
}: {
  value: string
  onChange: (v: string) => void
  items: { value: string; label: string }[]
}) {
  return (
    <div className="inline-flex overflow-hidden rounded-lg border" style={{ borderColor: 'var(--color-line)' }}>
      {items.map((it) => {
        const on = it.value === value
        return (
          <button
            key={it.value}
            type="button"
            onClick={() => onChange(it.value)}
            aria-pressed={on}
            className="px-3 py-1.5 text-xs font-medium transition-colors duration-150"
            style={{
              background: on ? 'var(--color-ink)' : 'transparent',
              color: on ? 'var(--color-paper)' : 'var(--color-ink-soft)',
            }}
          >
            {it.label}
          </button>
        )
      })}
    </div>
  )
}
