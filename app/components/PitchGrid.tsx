'use client'

import { motion } from 'motion/react'
import { xtGrid } from '@/lib/data'

/**
 * The identity motif.
 *
 * One component draws the pitch grid everywhere it appears, so the site has a
 * single grid rather than several lookalikes that drift apart. Every variant
 * below is the SAME 16x12 geometry the xT surface is actually fitted on -- the
 * decorative uses are literally the analytical object at low opacity, not a
 * pattern that resembles it.
 *
 *   variant="surface"  the fitted xT value surface, cells inked by value
 *   variant="ghost"    the empty grid, for dividers and backdrops
 *
 * `markings` draws the pitch lines over the top. Off for decorative strips,
 * on wherever the reader is meant to read it as a pitch.
 */

const PITCH_L = 105
const PITCH_W = 68

export function PitchGrid({
  variant = 'ghost',
  markings = false,
  /** 0..1 -- how much of the surface has built, left to right. Drives the reveal. */
  progress = 1,
  className,
  style,
  maxOpacity = 0.92,
}: {
  variant?: 'surface' | 'ghost'
  markings?: boolean
  progress?: number
  className?: string
  style?: React.CSSProperties
  maxOpacity?: number
}) {
  const { l, w, grid } = xtGrid
  const cellW = PITCH_L / l
  const cellH = PITCH_W / w
  const max = Math.max(...grid.flat())

  /*
   * Sequential ramp, square-root scaled.
   *
   * xT is violently skewed -- the maximum cell is ~0.27 and the median is under
   * 0.01 -- so a linear mapping renders everything outside the penalty area as
   * blank paper and the reader concludes midfield has no value at all. A sqrt
   * scale is the standard treatment for a skewed sequential surface: it keeps
   * the ordering exactly (it is monotonic, so no cell ever outranks a higher
   * one) while making the low end legible. The scale is stated in the legend
   * wherever this is shown as a chart rather than as a backdrop.
   *
   * The ramp runs paper -> PAOE blue in oklab, so it is one hue getting deeper,
   * never a rainbow.
   */
  const inkOf = (v: number) => {
    const t = Math.sqrt(Math.max(v, 0) / max)
    return `color-mix(in oklab, var(--color-paoe) ${(t * 100 * maxOpacity).toFixed(1)}%, var(--color-wash))`
  }

  return (
    <svg
      viewBox={`0 0 ${PITCH_L} ${PITCH_W}`}
      className={className}
      style={style}
      aria-hidden
      focusable="false"
    >
      {variant === 'surface'
        ? grid.map((row, y) =>
            row.map((v, x) => {
              // Column-by-column reveal: a cell is only inked once the build has
              // passed its column, so the surface grows toward goal as it appears.
              const col = (x + 1) / l
              const on = progress >= col
              return (
                <motion.rect
                  key={`${x}-${y}`}
                  x={x * cellW}
                  y={y * cellH}
                  width={cellW}
                  height={cellH}
                  fill={inkOf(v)}
                  initial={false}
                  animate={{ opacity: on ? 1 : 0 }}
                  transition={{ duration: 0.32, ease: [0.23, 1, 0.32, 1] }}
                />
              )
            })
          )
        : grid.map((_, y) =>
            grid[0].map((__, x) => (
              <rect
                key={`${x}-${y}`}
                x={x * cellW}
                y={y * cellH}
                width={cellW}
                height={cellH}
                fill="none"
                stroke="var(--color-line)"
                strokeWidth={0.18}
              />
            ))
          )}

      {markings && (
        <g stroke="var(--color-line)" strokeWidth={0.28} fill="none">
          <rect x={0} y={0} width={PITCH_L} height={PITCH_W} />
          <line x1={PITCH_L / 2} y1={0} x2={PITCH_L / 2} y2={PITCH_W} />
          <circle cx={PITCH_L / 2} cy={PITCH_W / 2} r={9.15} />
          <rect x={0} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
          <rect x={PITCH_L - 16.5} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
          <rect x={0} y={PITCH_W / 2 - 9.16} width={5.5} height={18.32} />
          <rect x={PITCH_L - 5.5} y={PITCH_W / 2 - 9.16} width={5.5} height={18.32} />
        </g>
      )}
    </svg>
  )
}

/**
 * A section divider made of the same grid: one row of cells, value-inked, read
 * as a strip. Used instead of a plain hairline so the motif recurs structurally
 * rather than as decoration.
 */
export function GridRule({ className }: { className?: string }) {
  const { l, grid } = xtGrid
  // The mid-pitch lane, which has the cleanest left-to-right value gradient.
  const lane = grid[Math.floor(grid.length / 2)]
  const max = Math.max(...lane)

  return (
    <div className={`flex h-1.5 w-full gap-px ${className ?? ''}`} aria-hidden>
      {Array.from({ length: l }, (_, i) => (
        <div
          key={i}
          className="flex-1"
          style={{ background: 'var(--color-paoe)', opacity: (lane[i] / max) * 0.5 + 0.06 }}
        />
      ))}
    </div>
  )
}
