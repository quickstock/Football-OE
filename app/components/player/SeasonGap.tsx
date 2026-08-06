import type { MatchLogEntry } from '@/lib/types'

/**
 * The season, drawn as a gap — cumulative actual against cumulative expected,
 * match by match, with the space between them filled. The season total is the
 * final height of that gap, so a reader sees HOW the number was earned: steady
 * accumulation, one hot month, or a strong start that faded.
 *
 * Server-rendered SVG. Every point is in the static HTML; nothing is gated on
 * an event, and there is no animation to own a number.
 */
export function SeasonGap({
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
  const W = 640
  const H = 190
  const PAD = { l: 8, r: 64, t: 12, b: 22 }

  let ca = 0
  let ce = 0
  const pts = log.map((m, i) => {
    ca += m[lens].actual
    ce += m[lens].expected
    return { i, actual: ca, expected: ce }
  })
  const n = pts.length
  const maxY = Math.max(...pts.map((p) => Math.max(p.actual, p.expected)), 1e-9)
  const x = (i: number) => PAD.l + (i / Math.max(1, n - 1)) * (W - PAD.l - PAD.r)
  const y = (v: number) => H - PAD.b - (v / maxY) * (H - PAD.t - PAD.b)

  const line = (key: 'actual' | 'expected') =>
    pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.i).toFixed(1)},${y(p[key]).toFixed(1)}`).join('')

  const area =
    line('actual') +
    pts
      .slice()
      .reverse()
      .map((p) => `L${x(p.i).toFixed(1)},${y(p.expected).toFixed(1)}`)
      .join('') +
    'Z'

  const last = pts[n - 1]
  const gap = last.actual - last.expected

  return (
    <div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label={`Cumulative actual against cumulative expected across ${n} matches. Final gap: ${gap >= 0 ? '+' : ''}${gap.toFixed(digits)}.`}
      >
        {/* The gap itself — the metric, as an area. */}
        <path d={area} fill={color} opacity={0.16} />
        {/* Expected: the model's line, ink and dashed. */}
        <path
          d={line('expected')}
          fill="none"
          stroke="var(--color-ink)"
          strokeWidth={1.2}
          strokeDasharray="4 3"
          opacity={0.65}
        />
        {/* Actual: the player's line, in the metric hue. */}
        <path d={line('actual')} fill="none" stroke={color} strokeWidth={1.8} />

        {/* End labels, anchored to the final values. */}
        <text
          x={x(last.i) + 6}
          y={y(last.actual) + 3}
          fontSize={10.5}
          className="tnum"
          fill="var(--color-ink)"
        >
          {last.actual.toFixed(digits)}
        </text>
        <text
          x={x(last.i) + 6}
          y={y(last.expected) + 3}
          fontSize={10.5}
          className="tnum"
          fill="var(--color-ink-faint)"
        >
          {last.expected.toFixed(digits)}
        </text>

        <text x={PAD.l} y={H - 6} fontSize={9.5} className="tnum" fill="var(--color-ink-faint)">
          match 1
        </text>
        <text
          x={x(n - 1)}
          y={H - 6}
          fontSize={9.5}
          textAnchor="end"
          className="tnum"
          fill="var(--color-ink-faint)"
        >
          {n}
        </text>
      </svg>
      <div className="mt-1 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <span className="label">— actual · - - expected · shaded = the metric</span>
        <span className="tnum text-xs" style={{ color: 'var(--color-ink-soft)' }}>
          season gap {gap >= 0 ? '+' : ''}
          {gap.toFixed(digits)}
        </span>
      </div>
    </div>
  )
}
