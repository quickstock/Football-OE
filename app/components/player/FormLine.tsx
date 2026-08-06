import type { MatchLogEntry } from '@/lib/types'

/**
 * Form: the trailing-5-match mean of over-expected, through the season.
 * Zero is the model's expectation, drawn as the reference line; the form
 * curve wandering above and below it is the honest picture of streakiness
 * that a single season total flattens.
 *
 * Server-rendered SVG, complete in the static HTML.
 */
const WINDOW = 5

export function FormLine({
  log,
  lens,
  color,
  digits,
}: {
  log: MatchLogEntry[]
  lens: 'paoe' | 'daoe'
  color: string
  digits: number
}) {
  const W = 320
  const H = 120
  const PAD = { l: 8, r: 8, t: 10, b: 18 }

  const values = log.map((m) => m[lens].value)
  const pts = values.map((_, i) => {
    const start = Math.max(0, i - WINDOW + 1)
    const win = values.slice(start, i + 1)
    return win.reduce((a, b) => a + b, 0) / win.length
  })
  const n = pts.length
  const absMax = Math.max(...pts.map(Math.abs), 1e-9)
  const x = (i: number) => PAD.l + (i / Math.max(1, n - 1)) * (W - PAD.l - PAD.r)
  const y = (v: number) => H / 2 - (v / absMax) * (H / 2 - PAD.t)

  const best = pts.reduce((bi, v, i) => (v > pts[bi] ? i : bi), 0)

  return (
    <div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label={`Trailing ${WINDOW}-match mean of over-expected across ${n} matches. Peak ${pts[best].toFixed(digits)} around match ${best + 1}.`}
      >
        <line
          x1={PAD.l}
          x2={W - PAD.r}
          y1={H / 2}
          y2={H / 2}
          stroke="var(--color-line)"
          strokeWidth={1}
        />
        <path
          d={pts.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('')}
          fill="none"
          stroke={color}
          strokeWidth={1.6}
        />
        <circle cx={x(best)} cy={y(pts[best])} r={2.6} fill={color} />
        <text
          x={Math.min(x(best) + 5, W - 40)}
          y={Math.max(y(pts[best]) - 5, 9)}
          fontSize={9.5}
          className="tnum"
          fill="var(--color-ink-soft)"
        >
          {pts[best] >= 0 ? '+' : ''}
          {pts[best].toFixed(digits)}
        </text>
        <text x={PAD.l} y={H - 4} fontSize={9} className="tnum" fill="var(--color-ink-faint)">
          expected = 0
        </text>
      </svg>
    </div>
  )
}
