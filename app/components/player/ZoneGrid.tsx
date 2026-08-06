import type { Corridor5Cell, Channel5 } from '@/lib/types'

/**
 * Where it happens — this player's progressive actions, placed on the same
 * five-channel × three-third grid as the site-wide half-spaces chapter, so the
 * card and the chapter can be read against each other.
 *
 * Shading is the player's own share of their own progression VALUE, so the
 * grid answers "where does this player do the damage", not "how much" — the
 * headline number already answers that.
 */
const THIRDS = ['defensive', 'middle', 'attacking'] as const
const CHANNELS: Channel5[] = [
  'wide_right',
  'half_space_right',
  'centre',
  'half_space_left',
  'wide_left',
]

const PITCH_L = 105
const PITCH_W = 68

export function ZoneGrid({ zones, playerName }: { zones: Corridor5Cell[]; playerName: string }) {
  const total = zones.reduce((a, c) => a + c.value, 0)
  const max = Math.max(...zones.map((c) => c.value), 1e-9)
  const top = zones.length ? [...zones].sort((a, b) => b.value - a.value)[0] : null

  const cellOf = (third: string, channel: Channel5) =>
    zones.find((c) => c.third === third && c.channel === channel)

  return (
    <div>
      <svg
        viewBox={`-2 -2 ${PITCH_L + 4} ${PITCH_W + 10}`}
        className="w-full"
        role="img"
        aria-label={
          top
            ? `${playerName}'s progression by pitch zone. Most valuable: the ${top.third} ${top.channel.replace(/_/g, ' ')}, ${Math.round((top.value / total) * 100)}% of their total.`
            : `${playerName} has no qualifying progressive actions.`
        }
      >
        {THIRDS.map((third, ti) =>
          CHANNELS.map((channel, ci) => {
            const c = cellOf(third, channel)
            const t = c ? c.value / max : 0
            return (
              <rect
                key={`${third}-${channel}`}
                x={(ti * PITCH_L) / 3}
                y={(ci * PITCH_W) / 5}
                width={PITCH_L / 3}
                height={PITCH_W / 5}
                fill={`color-mix(in oklab, var(--color-paoe) ${(t * 88).toFixed(1)}%, var(--color-paper))`}
              />
            )
          })
        )}
        <g stroke="var(--color-ink)" strokeWidth={0.25} fill="none" opacity={0.5}>
          <rect x={0} y={0} width={PITCH_L} height={PITCH_W} />
          <line x1={PITCH_L / 3} y1={0} x2={PITCH_L / 3} y2={PITCH_W} />
          <line x1={(2 * PITCH_L) / 3} y1={0} x2={(2 * PITCH_L) / 3} y2={PITCH_W} />
          {[1, 2, 3, 4].map((i) => (
            <line key={i} x1={0} y1={(i * PITCH_W) / 5} x2={PITCH_L} y2={(i * PITCH_W) / 5} />
          ))}
          <rect x={PITCH_L - 16.5} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
          <rect x={0} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
        </g>
        <text x={PITCH_L} y={PITCH_W + 5.5} textAnchor="end" fontSize={3} className="tnum" fill="var(--color-ink-faint)">
          attacking goal →
        </text>
      </svg>
      {top && (
        <p className="mt-1 text-xs leading-snug" style={{ color: 'var(--color-ink-soft)' }}>
          Most valuable zone: the {top.third}{' '}
          <strong style={{ color: 'var(--color-ink)' }}>{top.channel.replace(/_/g, ' ')}</strong>,{' '}
          <span className="tnum">{Math.round((top.value / total) * 100)}%</span> of their
          progression value.
        </p>
      )}
    </div>
  )
}
