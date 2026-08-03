'use client'

import { useState } from 'react'
import { ChevronRight } from 'lucide-react'
import { formatSigned } from '@/lib/format'

export interface MatchPoint {
  index: number
  isHome: boolean
  minutes: number
  value: number
}

/**
 * Per-match scatter: one point per match, so a reader can tell "steady
 * contribution" from "one big game carrying the season." A single series in
 * the layer's own identity color (never sign-based) -- per marks-and-anatomy,
 * a single series needs no legend box. Zero is a recessive baseline, not a
 * gridline: values above it and below it both read at a glance.
 *
 * Every value shown by the hover/focus tooltip is also reachable without it,
 * via the "match-by-match" table underneath (dataviz interaction rule:
 * tooltips enhance, never gate).
 */
export function MatchScatterChart({
  points,
  color,
  valueDigits,
  unitLabel,
}: {
  points: MatchPoint[]
  color: string
  valueDigits: number
  unitLabel: string
}) {
  const [hovered, setHovered] = useState<number | null>(null)

  const width = 600
  const height = 160
  const padX = 16
  const padY = 16

  const values = points.map((p) => p.value)
  const rawMax = Math.max(0, ...values)
  const rawMin = Math.min(0, ...values)
  const span = rawMax - rawMin || 1
  const domainMax = rawMax + span * 0.15
  const domainMin = rawMin - span * 0.15
  const domainSpan = domainMax - domainMin || 1

  const n = Math.max(points.length - 1, 1)
  const xScale = (i: number) => padX + (i / n) * (width - 2 * padX)
  const yScale = (v: number) => height - padY - ((v - domainMin) / domainSpan) * (height - 2 * padY)
  const yZero = yScale(0)

  const hoveredPoint = hovered !== null ? points[hovered] : null

  return (
    <div>
      <div className="relative">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full overflow-visible"
          role="img"
          aria-label={`Per-match ${unitLabel} across ${points.length} matches`}
        >
          <line
            x1={padX}
            x2={width - padX}
            y1={yZero}
            y2={yZero}
            stroke="var(--color-line)"
            strokeWidth={1}
          />
          {points.map((p) => {
            const cx = xScale(p.index)
            const cy = yScale(p.value)
            const isHovered = hovered === p.index
            return (
              <g
                key={p.index}
                tabIndex={0}
                role="img"
                aria-label={`Match ${p.index + 1}, ${p.isHome ? 'home' : 'away'}, ${p.minutes} minutes, ${formatSigned(
                  p.value,
                  valueDigits
                )} ${unitLabel}`}
                onMouseEnter={() => setHovered(p.index)}
                onMouseLeave={() => setHovered((h) => (h === p.index ? null : h))}
                onFocus={() => setHovered(p.index)}
                onBlur={() => setHovered((h) => (h === p.index ? null : h))}
                className="cursor-pointer outline-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2"
                style={{ outlineColor: 'var(--color-ink)' }}
              >
                {/* Hit target: enlarged well past the painted mark (~24px min). */}
                <circle cx={cx} cy={cy} r={12} fill="transparent" />
                <circle
                  cx={cx}
                  cy={cy}
                  r={isHovered ? 5.5 : 4.5}
                  fill={color}
                  stroke="var(--color-wash)"
                  strokeWidth={2}
                  opacity={isHovered ? 1 : 0.85}
                />
              </g>
            )
          })}
        </svg>
        {hoveredPoint && (
          <div
            className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-full whitespace-nowrap rounded border px-2 py-1 text-xs shadow-sm"
            style={{
              left: `${(xScale(hoveredPoint.index) / width) * 100}%`,
              top: `${(yScale(hoveredPoint.value) / height) * 100}%`,
              borderColor: 'var(--color-line)',
              background: 'var(--color-wash)',
              color: 'var(--color-ink)',
              marginTop: -8,
            }}
          >
            Match {hoveredPoint.index + 1} &middot; {hoveredPoint.isHome ? 'home' : 'away'} &middot;{' '}
            {hoveredPoint.minutes} min &middot;{' '}
            <strong>{formatSigned(hoveredPoint.value, valueDigits)}</strong> {unitLabel}
          </div>
        )}
      </div>

      <details className="group mt-2 text-xs">
        <summary
          className="inline-flex cursor-pointer select-none items-center gap-1"
          style={{ color: 'var(--color-ink-soft)' }}
        >
          <ChevronRight size={11} strokeWidth={2} className="transition-transform duration-150 ease-out group-open:rotate-90" />
          Show match-by-match values
        </summary>
        <div className="mt-2 max-h-48 overflow-y-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr style={{ color: 'var(--color-ink-faint)' }}>
                <th className="py-1 pr-3 text-left font-normal">Match</th>
                <th className="py-1 pr-3 text-left font-normal">Venue</th>
                <th className="py-1 pr-3 text-right font-normal">Minutes</th>
                <th className="py-1 text-right font-normal">{unitLabel}</th>
              </tr>
            </thead>
            <tbody>
              {points.map((p) => (
                <tr key={p.index} className="border-t" style={{ borderColor: 'var(--color-line-soft)' }}>
                  <td className="py-1 pr-3 tabular-nums" style={{ color: 'var(--color-ink-soft)' }}>
                    {p.index + 1}
                  </td>
                  <td className="py-1 pr-3" style={{ color: 'var(--color-ink-soft)' }}>
                    {p.isHome ? 'Home' : 'Away'}
                  </td>
                  <td className="py-1 pr-3 text-right tabular-nums" style={{ color: 'var(--color-ink-soft)' }}>
                    {p.minutes}
                  </td>
                  <td className="py-1 text-right tabular-nums" style={{ color: 'var(--color-ink)' }}>
                    {formatSigned(p.value, valueDigits)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}
