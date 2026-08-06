'use client'

import { useMemo } from 'react'
import Link from 'next/link'
import { motion } from 'motion/react'
import { useHover } from './HoverProvider'
import { formatSigned } from '@/lib/format'
import type { RankingRow } from '@/lib/types'

const WIDTH = 940
const HEIGHT = 260
const PAD = 22
const EASE = [0.23, 1, 0.32, 1] as const

/**
 * The anti-leaderboard.
 *
 * The brief's concept 6: the DEFAULT ranked view is visual, with the plain table
 * available as a toggle rather than the other way round. A beeswarm answers the
 * questions a sorted table cannot -- how big the gap between first and second
 * actually is, whether a cluster is meaningfully separated, where the mass sits.
 *
 * The confidence interval is drawn for the hovered player only. Drawing 680
 * intervals at once is unreadable, and drawing none would hide the single most
 * important fact about this data: a great many of these gaps are inside the
 * noise. Hovering resolves that tension -- the interval appears exactly when a
 * reader is looking at one player closely enough to care.
 */
export function RankedStrip({
  rows,
  metric,
  allRows,
}: {
  rows: RankingRow[]
  metric: 'paoe' | 'daoe'
  /** Full cohort, for a domain that does not rescale as filters change. */
  allRows: RankingRow[]
}) {
  const { id: hoveredId, pinned, hover, togglePin } = useHover()

  const valueOf = (r: RankingRow) => (metric === 'paoe' ? r.paoe_per90 : r.daoe_per90)
  const ciOf = (r: RankingRow) =>
    metric === 'paoe'
      ? ([r.paoe_ci_lower_per90, r.paoe_ci_upper_per90] as const)
      : ([r.daoe_ci_lower_per90, r.daoe_ci_upper_per90] as const)
  const digits = metric === 'paoe' ? 3 : 2
  const color = metric === 'paoe' ? 'var(--color-paoe)' : 'var(--color-daoe)'

  // Domain spans the CIs of the FULL cohort, so a whisker never changes meaning
  // when a filter changes -- only which marks are present does.
  const [domMin, domMax] = useMemo(() => {
    const lo = Math.min(...allRows.map((r) => ciOf(r)[0]))
    const hi = Math.max(...allRows.map((r) => ciOf(r)[1]))
    const pad = (hi - lo) * 0.03
    return [lo - pad, hi + pad]
  }, [allRows, metric])

  const x = (v: number) => PAD + ((v - domMin) / (domMax - domMin || 1)) * (WIDTH - 2 * PAD)

  const laid = useMemo(() => {
    const laneLastX: number[] = []
    const assigned = [...rows]
      .sort((a, b) => valueOf(a) - valueOf(b))
      .map((r) => {
        const px = x(valueOf(r))
        let lane = 0
        while (laneLastX[lane] !== undefined && px - laneLastX[lane] < 6.6) lane++
        laneLastX[lane] = px
        const off = lane === 0 ? 0 : lane % 2 === 1 ? Math.ceil(lane / 2) : -Math.ceil(lane / 2)
        return { r, x: px, off }
      })
    const reach = assigned.reduce((m, p) => Math.max(m, Math.abs(p.off)), 0)
    const gap = Math.min(7, (HEIGHT / 2 - 46) / Math.max(reach, 1))
    return assigned.map((p) => ({ ...p, y: HEIGHT / 2 + p.off * gap }))
  }, [rows, metric, domMin, domMax])

  const hovered = laid.find((p) => p.r.player_id === hoveredId)
  const zeroX = domMin < 0 && domMax > 0 ? x(0) : null

  return (
    <div>
      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full min-w-[560px]"
          role="img"
          aria-label={`${rows.length} players by ${metric === 'paoe' ? 'progression' : 'defensive volume'} over expected per 90. Use the table view for the values.`}
        >
          {zeroX !== null && (
            <>
              <line x1={zeroX} x2={zeroX} y1={30} y2={HEIGHT - 36} stroke="var(--color-line)" strokeWidth={1} />
              <text x={zeroX} y={HEIGHT - 18} textAnchor="middle" fontSize={10} className="tnum" fill="var(--color-ink-faint)">
                as expected
              </text>
            </>
          )}

          {/* The hovered player's interval, drawn under the dots. */}
          {hovered && (
            <g>
              <line
                x1={x(ciOf(hovered.r)[0])}
                x2={x(ciOf(hovered.r)[1])}
                y1={hovered.y}
                y2={hovered.y}
                stroke={color}
                strokeWidth={2}
                strokeLinecap="round"
                opacity={0.45}
              />
              <line x1={hovered.x} x2={hovered.x} y1={hovered.y} y2={34} stroke="var(--color-line)" strokeWidth={0.75} />
              <text
                x={hovered.x + (hovered.x > WIDTH * 0.62 ? -7 : 7)}
                y={30}
                textAnchor={hovered.x > WIDTH * 0.62 ? 'end' : 'start'}
                fontSize={12.5}
                fill="var(--color-ink)"
                fontWeight={600}
              >
                {hovered.r.player_name}
              </text>
              <text
                x={hovered.x + (hovered.x > WIDTH * 0.62 ? -7 : 7)}
                y={16}
                textAnchor={hovered.x > WIDTH * 0.62 ? 'end' : 'start'}
                fontSize={11}
                className="tnum"
                fill={color}
              >
                {formatSigned(valueOf(hovered.r), digits)} · 90% {formatSigned(ciOf(hovered.r)[0], digits)} to{' '}
                {formatSigned(ciOf(hovered.r)[1], digits)}
              </text>
            </g>
          )}

          {laid.map((p) => {
            const on = p.r.player_id === hoveredId
            return (
              <motion.circle
                key={p.r.player_id}
                cx={p.x}
                cy={p.y}
                initial={false}
                animate={{ r: on ? 5 : 3.2, opacity: hoveredId === null ? 0.72 : on ? 1 : 0.2 }}
                transition={{ duration: 0.22, ease: EASE }}
                fill={color}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => hover(p.r.player_id)}
                onMouseLeave={() => hover(null)}
                onClick={() => togglePin(p.r.player_id)}
              />
            )
          })}

          <text x={PAD} y={HEIGHT - 18} fontSize={10} className="tnum" fill="var(--color-ink-faint)">
            {formatSigned(domMin, digits)}
          </text>
          <text x={WIDTH - PAD} y={HEIGHT - 18} textAnchor="end" fontSize={10} className="tnum" fill="var(--color-ink-faint)">
            {formatSigned(domMax, digits)}
          </text>
        </svg>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <p className="text-xs" style={{ color: 'var(--color-ink-faint)' }}>
          {rows.length.toLocaleString()} players. Hover a dot for the value and its 90% interval;
          tap to keep it {pinned ? 'pinned' : 'pinned while you read the table'}.
        </p>
        {hovered && (
          <Link
            href={`/player/${hovered.r.player_id}`}
            className="text-xs underline underline-offset-4"
            style={{ color: 'var(--color-paoe-text)' }}
          >
            Open {hovered.r.player_name} &rarr;
          </Link>
        )}
      </div>
    </div>
  )
}
