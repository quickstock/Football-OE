'use client'

import { useState } from 'react'
import { motion } from 'motion/react'
import { corridors } from '@/lib/data'
import type { CorridorCell } from '@/lib/types'

const PITCH_L = 105
const PITCH_W = 68
const EASE = [0.23, 1, 0.32, 1] as const

const THIRDS = ['defensive', 'middle', 'attacking'] as const
/** Top of the SVG is y=0, which is the RIGHT channel in the SPADL frame. */
const CHANNELS = ['right', 'centre', 'left'] as const

type Mode = 'value' | 'actions' | 'per'

const MODES: { id: Mode; label: string; caption: string }[] = [
  { id: 'value', label: 'Total value', caption: 'Summed xT gain created from each corridor.' },
  { id: 'actions', label: 'Volume', caption: 'How many progressive actions started in each corridor.' },
  {
    id: 'per',
    label: 'Value per action',
    caption: 'Total value divided by volume: how much a single progression from here is worth.',
  },
]

function cellOf(cells: CorridorCell[], third: string, channel: string) {
  const c = cells.find((x) => x.third === third && x.channel === channel)
  if (!c) throw new Error(`corridors.json is missing the ${third}/${channel} cell.`)
  return c
}

/**
 * Chapter 4 -- where value actually gets created.
 *
 * The brief's concept 4: progression value by channel and third, laid over the
 * pitch geometry rather than in an abstract grid, so "corridor" means a place on
 * a pitch and not a category on an axis.
 *
 * Three views on one geometry, and the point of the chapter is that they
 * disagree. Volume says the middle third; value per action says the attacking
 * centre, which carries a fraction of the volume. A chart showing only one of
 * them would be quietly making an argument the data does not support on its own.
 */
export function ChapterCorridors() {
  const [mode, setMode] = useState<Mode>('value')
  const cells = corridors.cells

  const valueOf = (c: CorridorCell) =>
    mode === 'value' ? c.value : mode === 'actions' ? c.actions : c.value / c.actions
  const max = Math.max(...cells.map(valueOf))
  const fmt = (c: CorridorCell) =>
    mode === 'value'
      ? valueOf(c).toFixed(0)
      : mode === 'actions'
        ? (c.actions / 1000).toFixed(0) + 'k'
        : (c.value / c.actions).toFixed(4)

  const best = [...cells].sort((a, b) => valueOf(b) - valueOf(a))[0]

  return (
    <section id="chapter-4" className="scroll-mt-16 border-t py-16 sm:py-24" style={{ borderColor: 'var(--color-line)' }}>
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <p className="label">Chapter four · Corridors</p>
        <h2 className="mt-4 max-w-[20ch] text-4xl leading-[1.02] sm:text-5xl">
          Where the value is actually made
        </h2>
        <p className="mt-5 max-w-[58ch] text-[17px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          Every progressive action in the corpus, sorted by the third and channel it started in.
          Switch the measure and the answer changes, which is the useful part: the busiest corridor
          and the most valuable one are not the same place.
        </p>

        <div className="mt-8 flex flex-wrap items-center gap-2">
          {MODES.map((m) => {
            const on = m.id === mode
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id)}
                className="rounded-md border px-3 py-1.5 text-xs font-medium transition-colors duration-150"
                style={{
                  borderColor: on ? 'var(--color-ink)' : 'var(--color-line)',
                  background: on ? 'var(--color-ink)' : 'transparent',
                  color: on ? 'var(--color-paper)' : 'var(--color-ink-soft)',
                }}
              >
                {m.label}
              </button>
            )
          })}
        </div>

        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
          <div
            className="rounded-xl border p-4 sm:p-6"
            style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
          >
            <svg
              viewBox={`-2 -2 ${PITCH_L + 4} ${PITCH_W + 4}`}
              className="w-full"
              role="img"
              aria-label={`Progression ${MODES.find((m) => m.id === mode)!.label.toLowerCase()} by corridor. Highest: ${best.third} ${best.channel}.`}
            >
              {THIRDS.map((third, ti) =>
                CHANNELS.map((channel, ci) => {
                  const c = cellOf(cells, third, channel)
                  const t = valueOf(c) / max
                  const isBest = c === best
                  return (
                    <g key={`${third}-${channel}`}>
                      <motion.rect
                        x={(ti * PITCH_L) / 3}
                        y={(ci * PITCH_W) / 3}
                        width={PITCH_L / 3}
                        height={PITCH_W / 3}
                        initial={false}
                        animate={{ fill: `color-mix(in oklab, var(--color-paoe) ${(t * 88).toFixed(1)}%, var(--color-wash))` }}
                        transition={{ duration: 0.45, ease: EASE }}
                      />
                      <text
                        x={(ti * PITCH_L) / 3 + PITCH_L / 6}
                        y={(ci * PITCH_W) / 3 + PITCH_W / 6 + 1}
                        textAnchor="middle"
                        fontSize={4.4}
                        className="tnum"
                        fill={t > 0.55 ? 'var(--color-wash)' : 'var(--color-ink)'}
                        fontWeight={isBest ? 700 : 400}
                      >
                        {fmt(c)}
                      </text>
                    </g>
                  )
                })
              )}

              <g stroke="var(--color-line)" strokeWidth={0.3} fill="none">
                <rect x={0} y={0} width={PITCH_L} height={PITCH_W} />
                <line x1={PITCH_L / 3} y1={0} x2={PITCH_L / 3} y2={PITCH_W} />
                <line x1={(2 * PITCH_L) / 3} y1={0} x2={(2 * PITCH_L) / 3} y2={PITCH_W} />
                <line x1={0} y1={PITCH_W / 3} x2={PITCH_L} y2={PITCH_W / 3} />
                <line x1={0} y1={(2 * PITCH_W) / 3} x2={PITCH_L} y2={(2 * PITCH_W) / 3} />
                <rect x={PITCH_L - 16.5} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
                <rect x={0} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
              </g>

              <text x={0} y={PITCH_W + 5} fontSize={3.4} className="tnum" fill="var(--color-ink-faint)">
                own goal
              </text>
              <text x={PITCH_L} y={PITCH_W + 5} textAnchor="end" fontSize={3.4} className="tnum" fill="var(--color-ink-faint)">
                attacking goal &rarr;
              </text>
            </svg>
          </div>

          <div>
            <p className="text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
              {MODES.find((m) => m.id === mode)!.caption}
            </p>

            <div className="mt-6 border-t pt-4" style={{ borderColor: 'var(--color-line)' }}>
              <p className="label">Highest on this measure</p>
              <p className="mt-2 text-xl" style={{ color: 'var(--color-ink)' }}>
                The {best.third} {best.channel}
              </p>
              <p className="tnum mt-1 text-sm" style={{ color: 'var(--color-paoe)' }}>
                {fmt(best)}
              </p>
            </div>

            <p className="mt-6 text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
              The attacking centre is the clearest case. It carries a small share of the volume,
              because defences are organised precisely to stop entries there, and by far the most
              value per action when a player does get in. Wide areas are the opposite trade.
            </p>

            <p className="tnum mt-6 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
              {corridors.n_actions.toLocaleString()} progressive actions ·{' '}
              {corridors.total_value.toFixed(0)} total xT created
            </p>
            <p className="mt-2 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
              {corridors.definition}
            </p>
          </div>
        </div>
      </div>
    </section>
  )
}
