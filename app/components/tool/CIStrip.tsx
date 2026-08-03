'use client'

import { useMemo } from 'react'
import { useHover } from './HoverProvider'
import { metricColor, metricText } from '@/lib/color'
import type { Metric } from '@/lib/color'
import { formatSigned } from '@/lib/format'
import type { RankingRow } from '@/lib/types'

const WIDTH = 920
const HEIGHT = 132
const PAD = 16

/**
 * The distribution strip above the board.
 *
 * This is what a sorted column cannot show: how tightly the cohort is packed,
 * where the mass sits, and how far the extremes really are from everyone else.
 * A reader looking at "1st +0.375, 2nd +0.197" has no way to know whether that
 * gap is enormous or ordinary; here it is a visible distance.
 *
 * The 90% interval is drawn for the hovered player ONLY. All 680 at once is an
 * unreadable smear, and none at all would hide the single most important fact
 * about this data — that a large share of these intervals contain zero. Hover
 * resolves the tension: the interval appears exactly when someone is looking
 * closely enough at one player to care.
 *
 * Lane spacing is derived from the lanes actually used, never fixed: with a
 * fixed gap the dense middle of a 680-point swarm overflows the plot box and
 * runs dots through the axis labels.
 */
export function CIStrip({
  rows,
  allRows,
  metric,
}: {
  rows: RankingRow[]
  allRows: RankingRow[]
  metric: Metric
}) {
  const { id, hover, togglePin } = useHover()

  const valueOf = (r: RankingRow) => (metric === 'paoe' ? r.paoe_per90 : r.daoe_per90)
  const ciOf = (r: RankingRow) =>
    metric === 'paoe'
      ? ([r.paoe_ci_lower_per90, r.paoe_ci_upper_per90] as const)
      : ([r.daoe_ci_lower_per90, r.daoe_ci_upper_per90] as const)
  const digits = metric === 'paoe' ? 3 : 2

  // Domain spans the intervals of the FULL cohort, so a mark never changes
  // meaning when a filter changes — only which marks are present does.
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
        while (laneLastX[lane] !== undefined && px - laneLastX[lane] < 5.6) lane++
        laneLastX[lane] = px
        const off = lane === 0 ? 0 : lane % 2 === 1 ? Math.ceil(lane / 2) : -Math.ceil(lane / 2)
        return { r, x: px, off }
      })
    const reach = assigned.reduce((m, p) => Math.max(m, Math.abs(p.off)), 0)
    const gap = Math.min(6, (HEIGHT / 2 - 30) / Math.max(reach, 1))
    return assigned.map((p) => ({ ...p, y: HEIGHT / 2 + p.off * gap }))
  }, [rows, metric, domMin, domMax])

  const hovered = laid.find((p) => p.r.player_id === id)
  const zeroX = domMin < 0 && domMax > 0 ? x(0) : null

  return (
    <figure className="m-0">
      <div className="overflow-x-auto rounded-md border border-line-soft bg-wash/40 p-3">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full min-w-[520px]"
          role="img"
          aria-label={`${rows.length} players by ${metric === 'paoe' ? 'progression' : 'defensive volume'} over expected per 90. Values are listed in the table below.`}
        >
          {zeroX !== null && (
            <>
              <line x1={zeroX} x2={zeroX} y1={20} y2={HEIGHT - 22} stroke="var(--color-line)" strokeWidth={1} />
              <text
                x={zeroX}
                y={HEIGHT - 8}
                textAnchor="middle"
                fontSize={9.5}
                className="font-mono"
                fill="var(--color-ink-faint)"
              >
                as expected
              </text>
            </>
          )}

          {hovered && (
            <>
              <line
                x1={x(ciOf(hovered.r)[0])}
                x2={x(ciOf(hovered.r)[1])}
                y1={hovered.y}
                y2={hovered.y}
                stroke={metricColor(valueOf(hovered.r), metric)}
                strokeWidth={2}
                strokeLinecap="round"
                opacity={0.5}
              />
              <text
                x={hovered.x > WIDTH * 0.6 ? hovered.x - 8 : hovered.x + 8}
                y={14}
                textAnchor={hovered.x > WIDTH * 0.6 ? 'end' : 'start'}
                fontSize={11}
                className="font-mono"
                fill={metricText(valueOf(hovered.r), metric)}
              >
                {hovered.r.player_name} {formatSigned(valueOf(hovered.r), digits)} · 90%{' '}
                {formatSigned(ciOf(hovered.r)[0], digits)} to {formatSigned(ciOf(hovered.r)[1], digits)}
              </text>
            </>
          )}

          {laid.map((p) => {
            const on = p.r.player_id === id
            return (
              <circle
                key={p.r.player_id}
                cx={p.x}
                cy={p.y}
                r={on ? 4.2 : 2.6}
                fill={metricColor(valueOf(p.r), metric)}
                opacity={id === null ? 0.75 : on ? 1 : 0.18}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => hover(p.r.player_id)}
                onMouseLeave={() => hover(null)}
                onClick={() => togglePin(p.r.player_id)}
              />
            )
          })}

          <text x={PAD} y={HEIGHT - 8} fontSize={9.5} className="font-mono" fill="var(--color-ink-faint)">
            {formatSigned(domMin, digits)}
          </text>
          <text
            x={WIDTH - PAD}
            y={HEIGHT - 8}
            textAnchor="end"
            fontSize={9.5}
            className="font-mono"
            fill="var(--color-ink-faint)"
          >
            {formatSigned(domMax, digits)}
          </text>
        </svg>
      </div>
      <figcaption className="mt-2 text-xs text-ink-faint">
        One dot per qualified player. Hover for the 90% interval; tap to pin it on touch.
      </figcaption>
    </figure>
  )
}
