'use client'

import { useMemo, useRef, useState } from 'react'
import { rankings } from '@/lib/data'
import { formatSigned } from '@/lib/format'

/**
 * The Gap Comb — the site's thesis as its masthead image.
 *
 * Every published player is one hairline. Rows are sorted by what the model
 * EXPECTED of them, so the expectation forms a smooth spine down the canvas;
 * each hairline runs from that spine to what the player actually produced, so
 * reality frays around the model. Dense in the middle, wild at the outliers.
 * That picture — a smooth expectation, a frayed reality, and the distance
 * between them — is everything this site measures.
 *
 * Rendering rules, all load-bearing:
 *  - The truth is the default state. No entrance animation, nothing gated on a
 *    scroll or mount event: this exact class of reveal has shipped wrong numbers
 *    twice on this project. The comb is complete in the static HTML.
 *  - Hover is enhancement only: nearest row lights up with the player's name and
 *    both figures. Everything it shows is already drawn.
 *  - Ochre is PAOE's mark hue and this is a PAOE picture; the readout text uses
 *    the text-safe variant, never the chart hue.
 */

const W = 960
const H = 560
const PAD_X = 8

interface CombRow {
  id: number
  name: string
  xe: number
  xa: number
}

export function GapComb({ heightClass = '' }: { heightClass?: string }) {
  const rows = useMemo<CombRow[]>(() => {
    return rankings
      .map((r) => ({
        id: r.player_id,
        name: r.player_name,
        xe: (r.paoe_expected / r.minutes) * 90,
        xa: (r.paoe_actual / r.minutes) * 90,
      }))
      .sort((a, b) => a.xe - b.xe)
  }, [])

  const [lo, hi] = useMemo(() => {
    const vals = rows.flatMap((r) => [r.xe, r.xa])
    const min = Math.min(...vals)
    const max = Math.max(...vals)
    const pad = (max - min) * 0.03
    return [min - pad, max + pad]
  }, [rows])

  const x = (v: number) => PAD_X + ((v - lo) / (hi - lo)) * (W - 2 * PAD_X)
  const pitch = H / rows.length

  // The biggest positive gap is annotated permanently — the fray's far edge.
  const star = useMemo(
    () => rows.reduce((best, r) => (r.xa - r.xe > best.xa - best.xe ? r : best), rows[0]),
    [rows]
  )
  const starIdx = rows.indexOf(star)

  const svgRef = useRef<SVGSVGElement>(null)
  const [hover, setHover] = useState<number | null>(null)

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect) return
    const idx = Math.round(((e.clientY - rect.top) / rect.height) * rows.length - 0.5)
    setHover(Math.max(0, Math.min(rows.length - 1, idx)))
  }

  const active = hover !== null ? rows[hover] : null

  return (
    <div className={`relative ${heightClass}`}>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="h-full w-full cursor-crosshair"
        role="img"
        aria-label={`${rows.length} players drawn as hairlines from expected to actual progression per 90. The expectation forms a smooth spine; actual output frays around it. Widest gap: ${star.name}, expected ${star.xe.toFixed(2)}, actual ${star.xa.toFixed(2)}.`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        {/* The fray: one hairline per player, expected -> actual. */}
        {rows.map((r, i) => {
          const y = (i + 0.5) * pitch
          const isActive = hover === i
          return (
            <line
              key={r.id}
              x1={x(r.xe)}
              y1={y}
              x2={x(r.xa)}
              y2={y}
              stroke={isActive ? 'var(--color-ink)' : 'var(--color-paoe)'}
              strokeWidth={isActive ? 1.6 : 0.7}
              opacity={hover === null ? 0.55 : isActive ? 1 : 0.18}
              vectorEffect="non-scaling-stroke"
            />
          )
        })}

        {/* The spine: the model's expectation, smooth because we sorted by it. */}
        <path
          d={rows.map((r, i) => `${i ? 'L' : 'M'}${x(r.xe)},${(i + 0.5) * pitch}`).join('')}
          fill="none"
          stroke="var(--color-ink)"
          strokeWidth={1.1}
          opacity={0.8}
          vectorEffect="non-scaling-stroke"
        />

        {/* Permanent annotation on the widest gap. */}
        <circle cx={x(star.xa)} cy={(starIdx + 0.5) * pitch} r={2.6} fill="var(--color-ink)" />
      </svg>

      {/* Star label sits in HTML so it never stretches with preserveAspectRatio. */}
      <div
        className="pointer-events-none absolute"
        style={{
          left: `${(x(star.xa) / W) * 100}%`,
          top: `${((starIdx + 0.5) / rows.length) * 100}%`,
          transform: 'translate(-100%, -130%)',
        }}
      >
        <span className="label whitespace-nowrap" style={{ color: 'var(--color-ink)' }}>
          {star.name} {formatSigned(star.xa - star.xe, 2)}
        </span>
      </div>

      {/* Hover readout: fixed corner, so it never chases the cursor off-canvas. */}
      {active && (
        <div
          className="pointer-events-none absolute right-2 top-2 rounded-md border px-3 py-2"
          style={{ borderColor: 'var(--color-line)', background: 'var(--color-paper)' }}
        >
          <p className="text-[13px] leading-tight" style={{ color: 'var(--color-ink)' }}>
            {active.name}
          </p>
          <p className="tnum mt-1 text-[11px]" style={{ color: 'var(--color-ink-soft)' }}>
            expected {active.xe.toFixed(2)} · actual {active.xa.toFixed(2)} ·{' '}
            <span style={{ color: 'var(--color-paoe-text)' }}>
              {formatSigned(active.xa - active.xe, 2)}
            </span>
          </p>
        </div>
      )}

      {/* The x-axis is value; the y-sort is what makes the spine smooth. Say both. */}
      <div className="mt-2 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <span className="label">x · progression per 90</span>
        <span className="label">spine = the model · fray = what happened</span>
        <span className="label">rows · least → most expected</span>
      </div>
    </div>
  )
}
