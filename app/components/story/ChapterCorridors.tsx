'use client'

import { useState } from 'react'
import { corridors } from '@/lib/data'
import type { Channel5, Corridor5Cell } from '@/lib/types'

const PITCH_L = 105
const PITCH_W = 68

const THIRDS = ['defensive', 'middle', 'attacking'] as const
/** Top of the SVG is y=0, which is the RIGHT side of the pitch in the SPADL frame. */
const CHANNELS: Channel5[] = [
  'wide_right',
  'half_space_right',
  'centre',
  'half_space_left',
  'wide_left',
]
const CHANNEL_LABEL: Record<Channel5, string> = {
  wide_left: 'wide',
  half_space_left: 'half-space',
  centre: 'centre',
  half_space_right: 'half-space',
  wide_right: 'wide',
}
const isHalfSpace = (c: Channel5) => c.startsWith('half_space')

type Mode = 'value' | 'actions' | 'per'

const MODES: { id: Mode; label: string; caption: string }[] = [
  { id: 'value', label: 'Total value', caption: 'Summed xT gain created from each cell.' },
  { id: 'actions', label: 'Volume', caption: 'How many progressive actions started in each cell.' },
  {
    id: 'per',
    label: 'Value per action',
    caption: 'Total divided by volume: what one progression from here is actually worth.',
  },
]

function cellOf(cells: Corridor5Cell[], third: string, channel: Channel5) {
  const c = cells.find((x) => x.third === third && x.channel === channel)
  if (!c) throw new Error(`corridors.channels_5 is missing the ${third}/${channel} cell.`)
  return c
}

/**
 * 04 — the chapter the site is named for.
 *
 * The pitch split into its five canonical channels — wide, half-space, centre,
 * half-space, wide — by thirds: fifteen cells, every progressive action in the
 * corpus placed by where it started. Rebuilt from the 3×3 version on request
 * ("could be divided into more squares"), and the finer grid is what surfaces
 * the finding the coarse one hid: the half-spaces pay ~85% of the centre's
 * rate at 3.6x its volume. The name of the site is a claim about football,
 * and this is the chart that has to earn it.
 *
 * Every interpretation is computed from the cells, never asserted — the 3×3
 * version once shipped an intro claim the data contradicted.
 */
export function ChapterCorridors() {
  const [mode, setMode] = useState<Mode>('per')
  const cells = corridors.channels_5.cells

  const valueOf = (c: Corridor5Cell) =>
    mode === 'value' ? c.value : mode === 'actions' ? c.actions : c.value / c.actions
  const max = Math.max(...cells.map(valueOf))
  const fmt = (c: Corridor5Cell) =>
    mode === 'value'
      ? valueOf(c).toFixed(0)
      : mode === 'actions'
        ? (c.actions / 1000).toFixed(0) + 'k'
        : (c.value / c.actions).toFixed(4)

  const best = [...cells].sort((a, b) => valueOf(b) - valueOf(a))[0]

  /* The half-space claim, computed fresh from the attacking third. */
  const att = (ch: Channel5) => cellOf(cells, 'attacking', ch)
  const hsRate =
    (att('half_space_left').value + att('half_space_right').value) /
    (att('half_space_left').actions + att('half_space_right').actions)
  const centreRate = att('centre').value / att('centre').actions
  const wideRate =
    (att('wide_left').value + att('wide_right').value) /
    (att('wide_left').actions + att('wide_right').actions)
  const hsActions = att('half_space_left').actions + att('half_space_right').actions

  return (
    <section
      id="chapter-4"
      className="scroll-mt-16 border-t-2 py-16 sm:py-20"
      style={{ borderColor: 'var(--color-ink)' }}
    >
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <p className="label">04 · The half-spaces</p>
        <h2 className="mt-4 max-w-[22ch] text-4xl leading-[1.05] sm:text-5xl">
          The chapter this site is named after
        </h2>
        <p
          className="mt-5 max-w-[58ch] text-[17px] leading-relaxed"
          style={{ color: 'var(--color-ink-soft)' }}
        >
          Five channels, three thirds, every progressive action in the corpus placed by where it
          started. The centre pays best and is defended accordingly. The wings are open and cheap.
          The channels in between — the half-spaces — are where the trade gets interesting.
        </p>

        <div className="mt-8 flex flex-wrap items-center gap-2">
          {MODES.map((m) => {
            const on = m.id === mode
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id)}
                className="rounded-md border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-[var(--color-wash)]"
                style={{
                  borderColor: on ? 'var(--color-ink)' : 'var(--color-line)',
                  background: on ? 'var(--color-ink)' : undefined,
                  color: on ? 'var(--color-paper)' : 'var(--color-ink-soft)',
                }}
              >
                {m.label}
              </button>
            )
          })}
        </div>

        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
          <div>
            <svg
              viewBox={`-19 -2 ${PITCH_L + 23} ${PITCH_W + 10}`}
              className="w-full"
              role="img"
              aria-label={`Progression ${MODES.find((m) => m.id === mode)!.label.toLowerCase()} by third and channel, fifteen cells. Highest: ${best.third} ${CHANNEL_LABEL[best.channel]}.`}
            >
              {THIRDS.map((third, ti) =>
                CHANNELS.map((channel, ci) => {
                  const c = cellOf(cells, third, channel)
                  const t = valueOf(c) / max
                  const isBest = c === best
                  return (
                    <g key={`${third}-${channel}`}>
                      <rect
                        x={(ti * PITCH_L) / 3}
                        y={(ci * PITCH_W) / 5}
                        width={PITCH_L / 3}
                        height={PITCH_W / 5}
                        fill={`color-mix(in oklab, var(--color-paoe) ${(t * 88).toFixed(1)}%, var(--color-paper))`}
                        style={{ transition: 'fill 300ms var(--ease-out-strong)' }}
                      />
                      <text
                        x={(ti * PITCH_L) / 3 + PITCH_L / 6}
                        y={(ci * PITCH_W) / 5 + PITCH_W / 10 + 1.2}
                        textAnchor="middle"
                        fontSize={3.4}
                        className="tnum"
                        fill={t > 0.55 ? 'var(--color-paper)' : 'var(--color-ink)'}
                        fontWeight={isBest ? 700 : 400}
                      >
                        {fmt(c)}
                      </text>
                    </g>
                  )
                })
              )}

              {/* Grid + pitch frame. */}
              <g stroke="var(--color-ink)" strokeWidth={0.25} fill="none" opacity={0.55}>
                <rect x={0} y={0} width={PITCH_L} height={PITCH_W} />
                <line x1={PITCH_L / 3} y1={0} x2={PITCH_L / 3} y2={PITCH_W} />
                <line x1={(2 * PITCH_L) / 3} y1={0} x2={(2 * PITCH_L) / 3} y2={PITCH_W} />
                {[1, 2, 3, 4].map((i) => (
                  <line key={i} x1={0} y1={(i * PITCH_W) / 5} x2={PITCH_L} y2={(i * PITCH_W) / 5} />
                ))}
                <rect x={PITCH_L - 16.5} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
                <rect x={0} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
              </g>

              {/* Row labels in the left margin; the half-spaces are named. */}
              {CHANNELS.map((ch, ci) => (
                <text
                  key={`row-${ch}`}
                  x={-1.6}
                  y={(ci * PITCH_W) / 5 + PITCH_W / 10 + 1}
                  textAnchor="end"
                  fontSize={2.7}
                  className="tnum"
                  fill={isHalfSpace(ch) ? 'var(--color-ink)' : 'var(--color-ink-faint)'}
                  fontWeight={isHalfSpace(ch) ? 700 : 400}
                >
                  {CHANNEL_LABEL[ch]}
                </text>
              ))}

              <text x={0} y={PITCH_W + 5.5} fontSize={3} className="tnum" fill="var(--color-ink-faint)">
                own goal
              </text>
              <text x={PITCH_L} y={PITCH_W + 5.5} textAnchor="end" fontSize={3} className="tnum" fill="var(--color-ink-faint)">
                attacking goal →
              </text>
            </svg>
          </div>

          <div>
            <p className="text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
              {MODES.find((m) => m.id === mode)!.caption}
            </p>

            <div className="mt-6 border-t-2 pt-4" style={{ borderColor: 'var(--color-ink)' }}>
              <p className="label">Highest on this measure</p>
              <p className="mt-2 font-display text-xl" style={{ color: 'var(--color-ink)' }}>
                The {best.third} {CHANNEL_LABEL[best.channel]}
              </p>
              <p className="tnum mt-1 text-sm" style={{ color: 'var(--color-paoe-text)' }}>
                {fmt(best)}
              </p>
            </div>

            <p className="mt-6 text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
              In the attacking third, a progression that starts in a half-space returns{' '}
              <span className="tnum">{hsRate.toFixed(4)}</span> per action —{' '}
              {((hsRate / centreRate) * 100).toFixed(0)}% of the centre&apos;s rate, against{' '}
              {((wideRate / centreRate) * 100).toFixed(0)}% out wide. But defences ration the centre
              far harder than they ration the half-spaces:{' '}
              <span className="tnum">{hsActions.toLocaleString()}</span> actions started there
              against <span className="tnum">{att('centre').actions.toLocaleString()}</span>
              {' '}through the middle. Most of the centre&apos;s price at{' '}
              <span className="tnum">{(hsActions / att('centre').actions).toFixed(1)}×</span>
              {' '}the access — that trade is
              why the modern game is played in these two corridors, and why this site is named
              after them.
            </p>

            <p className="tnum mt-6 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
              {corridors.n_actions.toLocaleString()} progressive actions ·{' '}
              {corridors.total_value.toFixed(0)} total xT created
            </p>
            <p className="mt-2 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
              {corridors.channels_5.definition}
            </p>
          </div>
        </div>
      </div>
    </section>
  )
}
