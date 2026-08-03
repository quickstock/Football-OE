'use client'

import { useMemo, useState } from 'react'
import Link from 'next/link'
import { CIWhisker } from './CIWhisker'
import { formatPercentile, formatSigned } from '@/lib/format'
import { meta, competitionOptions, positionGroupOptions } from '@/lib/data'
import type { RankingRow } from '@/lib/types'

type SortKey =
  | 'player_name'
  | 'team_name'
  | 'competition_name'
  | 'position_group'
  | 'matches'
  | 'minutes'
  | 'paoe_per90'
  | 'daoe_per90'

type SortDir = 'asc' | 'desc'

const TEXT_KEYS: ReadonlySet<SortKey> = new Set(['player_name', 'team_name', 'competition_name', 'position_group'])

const COLUMN_LABEL: Record<SortKey, string> = {
  player_name: 'Player',
  team_name: 'Team',
  competition_name: 'Competition',
  position_group: 'Position',
  matches: 'Matches',
  minutes: 'Minutes',
  paoe_per90: 'PAOE / 90',
  daoe_per90: 'DAOE / 90',
}

function SortButton({
  column,
  sortKey,
  sortDir,
  onSort,
}: {
  column: SortKey
  sortKey: SortKey
  sortDir: SortDir
  onSort: (c: SortKey) => void
}) {
  const active = column === sortKey
  return (
    <button
      type="button"
      onClick={() => onSort(column)}
      className="inline-flex items-center gap-1 whitespace-nowrap text-left font-medium"
      style={{ color: active ? 'var(--color-ink)' : 'var(--color-ink-soft)' }}
      aria-sort={active ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none'}
    >
      {COLUMN_LABEL[column]}
      <span aria-hidden="true" style={{ color: 'var(--color-ink-faint)' }}>
        {active ? (sortDir === 'asc' ? '▲' : '▼') : ''}
      </span>
    </button>
  )
}

export function RankingsTable({ rows }: { rows: RankingRow[] }) {
  const competitions = useMemo(() => competitionOptions(), [])
  const positions = useMemo(() => positionGroupOptions(), [])

  const [competition, setCompetition] = useState<string>('All')
  const [position, setPosition] = useState<string>('All')
  const [minMinutes, setMinMinutes] = useState<number>(meta.corpus.min_minutes_to_qualify)
  const [sortKey, setSortKey] = useState<SortKey>('paoe_per90')
  const [sortDir, setSortDir] = useState<SortDir>('desc')

  // Fixed scales computed from the FULL, unfiltered cohort so a whisker's
  // width never changes meaning as filters change -- only the mark's
  // position on a stable axis does.
  const [paoeDomain, daoeDomain] = useMemo(() => {
    let paoeLo = 0
    let paoeHi = 0
    let daoeLo = 0
    let daoeHi = 0
    for (const r of rows) {
      paoeLo = Math.min(paoeLo, r.paoe_ci_lower_per90)
      paoeHi = Math.max(paoeHi, r.paoe_ci_upper_per90)
      daoeLo = Math.min(daoeLo, r.daoe_ci_lower_per90)
      daoeHi = Math.max(daoeHi, r.daoe_ci_upper_per90)
    }
    return [
      [paoeLo, paoeHi] as const,
      [daoeLo, daoeHi] as const,
    ]
  }, [rows])

  const filtered = useMemo(() => {
    return rows.filter(
      (r) =>
        (competition === 'All' || r.competition_name === competition) &&
        (position === 'All' || r.position_group === position) &&
        r.minutes >= minMinutes
    )
  }, [rows, competition, position, minMinutes])

  const sorted = useMemo(() => {
    const copy = [...filtered]
    const isText = TEXT_KEYS.has(sortKey)
    copy.sort((a, b) => {
      let cmp: number
      if (isText) {
        cmp = String(a[sortKey]).localeCompare(String(b[sortKey]))
      } else {
        cmp = (a[sortKey] as number) - (b[sortKey] as number)
      }
      return sortDir === 'asc' ? cmp : -cmp
    })
    return copy
  }, [filtered, sortKey, sortDir])

  function handleSort(column: SortKey) {
    if (column === sortKey) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
      return
    }
    setSortKey(column)
    setSortDir(TEXT_KEYS.has(column) ? 'asc' : 'desc')
  }

  return (
    <section>
      {/* Filters: one row, above the table, scoping everything below it. */}
      <div className="flex flex-wrap items-end gap-4 text-sm" style={{ color: 'var(--color-ink-soft)' }}>
        <label className="flex flex-col gap-1">
          <span>Competition</span>
          <select
            className="rounded-lg border px-2 py-1"
            style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)', color: 'var(--color-ink)' }}
            value={competition}
            onChange={(e) => setCompetition(e.target.value)}
          >
            <option value="All">All</option>
            {competitions.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1">
          <span>Position group</span>
          <select
            className="rounded-lg border px-2 py-1"
            style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)', color: 'var(--color-ink)' }}
            value={position}
            onChange={(e) => setPosition(e.target.value)}
          >
            <option value="All">All</option>
            {positions.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1">
          <span>Minimum minutes</span>
          <input
            type="number"
            min={0}
            max={4000}
            step={50}
            className="w-28 rounded-lg border px-2 py-1"
            style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)', color: 'var(--color-ink)' }}
            value={minMinutes}
            onChange={(e) => setMinMinutes(Number(e.target.value) || 0)}
          />
        </label>

        <p className="ml-auto text-xs" style={{ color: 'var(--color-ink-faint)' }}>
          {sorted.length} of {rows.length} players shown
        </p>
      </div>

      {/* Persistent caveat -- deliberately not a tooltip. */}
      <div
        className="mt-4 rounded-xl border px-4 py-3 text-sm"
        style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)', color: 'var(--color-ink-soft)' }}
      >
        <p>
          <strong style={{ color: 'var(--color-ink)' }}>These measure progression and defensive volume against a
          role-and-context baseline, not overall quality.</strong> {meta.known_limitations.not_a_combined_rating}{' '}
          {meta.known_limitations.daoe_positioning}
        </p>
      </div>

      <div className="mt-4 overflow-x-auto rounded-xl border" style={{ borderColor: 'var(--color-line)' }}>
        <table className="w-full min-w-[900px] border-collapse text-sm" style={{ color: 'var(--color-ink)' }}>
          <thead>
            <tr className="border-b" style={{ borderColor: 'var(--color-line-soft)' }}>
              {(
                [
                  'player_name',
                  'team_name',
                  'competition_name',
                  'position_group',
                  'matches',
                  'minutes',
                ] as SortKey[]
              ).map((col) => (
                <th key={col} className="px-3 py-2 text-left align-bottom">
                  <SortButton column={col} sortKey={sortKey} sortDir={sortDir} onSort={handleSort} />
                </th>
              ))}
              <th className="px-3 py-2 text-left align-bottom">
                <SortButton column="paoe_per90" sortKey={sortKey} sortDir={sortDir} onSort={handleSort} />
                <div className="mt-0.5 text-xs font-normal" style={{ color: 'var(--color-ink-faint)' }}>
                  percentile within position group
                </div>
              </th>
              <th className="px-3 py-2 text-left align-bottom">
                <SortButton column="daoe_per90" sortKey={sortKey} sortDir={sortDir} onSort={handleSort} />
                <div className="mt-0.5 text-xs font-normal" style={{ color: 'var(--color-ink-faint)' }}>
                  percentile within competition
                </div>
              </th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r, i) => (
              <tr
                key={r.player_id}
                className="border-b transition-colors duration-150 hover:bg-[var(--color-line-soft)]/50"
                style={{
                  borderColor: 'var(--color-line-soft)',
                  background: i % 2 === 1 ? 'var(--color-paper)' : 'transparent',
                }}
              >
                <td className="px-3 py-2 font-medium">
                  <Link href={`/player/${r.player_id}`} className="underline decoration-dotted underline-offset-2">
                    {r.player_name}
                  </Link>
                </td>
                <td className="px-3 py-2" style={{ color: 'var(--color-ink-soft)' }}>
                  {r.team_name}
                </td>
                <td className="px-3 py-2" style={{ color: 'var(--color-ink-soft)' }}>
                  {r.competition_name}
                </td>
                <td className="px-3 py-2" style={{ color: 'var(--color-ink-soft)' }}>
                  {r.position_group}
                </td>
                <td className="px-3 py-2 tabular-nums" style={{ color: 'var(--color-ink-soft)' }}>
                  {r.matches}
                </td>
                <td className="px-3 py-2 tabular-nums" style={{ color: 'var(--color-ink-soft)' }}>
                  {r.minutes.toLocaleString()}
                </td>
                <td className="px-3 py-2">
                  <div className="flex items-center gap-2">
                    <span className="w-14 shrink-0 tabular-nums font-medium">
                      {formatSigned(r.paoe_per90, 3)}
                    </span>
                    <CIWhisker
                      value={r.paoe_per90}
                      lo={r.paoe_ci_lower_per90}
                      hi={r.paoe_ci_upper_per90}
                      domainMin={paoeDomain[0]}
                      domainMax={paoeDomain[1]}
                      color="var(--color-paoe)"
                      label={`PAOE/90 ${formatSigned(r.paoe_per90, 3)}, 90% interval ${formatSigned(
                        r.paoe_ci_lower_per90,
                        3
                      )} to ${formatSigned(r.paoe_ci_upper_per90, 3)}`}
                    />
                  </div>
                  <div className="mt-0.5 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
                    {formatPercentile(r.paoe_percentile)} pctl (position) &middot; touch-eff{' '}
                    {formatPercentile(r.paoe_percentile_opportunity)} (secondary)
                  </div>
                </td>
                <td className="px-3 py-2">
                  <div className="flex items-center gap-2">
                    <span className="w-14 shrink-0 tabular-nums font-medium">
                      {formatSigned(r.daoe_per90, 2)}
                    </span>
                    <CIWhisker
                      value={r.daoe_per90}
                      lo={r.daoe_ci_lower_per90}
                      hi={r.daoe_ci_upper_per90}
                      domainMin={daoeDomain[0]}
                      domainMax={daoeDomain[1]}
                      color="var(--color-daoe)"
                      label={`DAOE/90 ${formatSigned(r.daoe_per90, 2)}, 90% interval ${formatSigned(
                        r.daoe_ci_lower_per90,
                        2
                      )} to ${formatSigned(r.daoe_ci_upper_per90, 2)}`}
                    />
                  </div>
                  <div className="mt-0.5 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
                    {formatPercentile(r.daoe_percentile_competition)} pctl (league) &middot;{' '}
                    {formatPercentile(r.daoe_percentile_position)} (vs position, secondary)
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
