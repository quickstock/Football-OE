'use client'

import { useMemo, useState } from 'react'
import Link from 'next/link'
import { motion } from 'motion/react'
import { rankings } from '@/lib/data'
import { formatSigned, positionGroupLabel } from '@/lib/format'
import type { RankingRow } from '@/lib/types'

const EASE = [0.23, 1, 0.32, 1] as const
const WIDTH = 880
const ROW_H = 34
const PAD_T = 26
const LABEL_W = 190

/**
 * Chapter 3 -- expected against actual, as a drawn distance.
 *
 * The brief's concept 3: the whole point of an over-expected metric is the GAP,
 * so the gap is a physical length here rather than a number in a column. Each
 * player is one row: a hollow dot at what the model expected, a filled dot at
 * what they produced, and a connector whose length IS the metric.
 *
 * Deliberately a dumbbell and not a radar or a bar. A bar of the residual alone
 * would hide the level a player was measured against -- two players with the
 * same +0.15 are different stories if one was expected to produce 0.2 and the
 * other 0.6, and this chart shows that difference for free.
 *
 * The reader can flip the position group, because PAOE is not comparable across
 * groups (the model under-predicts wingers, a documented and unfixed defect), so
 * a single pooled top-ten would be the one view this project must not publish.
 */
export function ChapterGap() {
  const groups = useMemo(() => {
    const order = ['CM', 'W', 'CF', 'FB', 'CB']
    const present = new Set(rankings.map((r) => r.position_group))
    return order.filter((g) => present.has(g))
  }, [])
  const [group, setGroup] = useState(groups[0] ?? 'CM')

  const rows = useMemo(() => {
    const inGroup = rankings.filter((r) => r.position_group === group)
    return [...inGroup].sort((a, b) => b.paoe_per90 - a.paoe_per90).slice(0, 8)
  }, [group])

  // Fixed domain across ALL players of the group, so switching the filter never
  // silently rescales the axis under a reader who is comparing two views.
  const [domMin, domMax] = useMemo(() => {
    const inGroup = rankings.filter((r) => r.position_group === group)
    const vals = inGroup.flatMap((r) => [
      (r.paoe_expected / r.minutes) * 90,
      (r.paoe_actual / r.minutes) * 90,
    ])
    const lo = Math.min(...vals)
    const hi = Math.max(...vals)
    const pad = (hi - lo) * 0.08
    return [lo - pad, hi + pad]
  }, [group])

  const plotL = LABEL_W
  const plotW = WIDTH - LABEL_W - 92
  const x = (v: number) => plotL + ((v - domMin) / (domMax - domMin || 1)) * plotW
  const height = PAD_T + rows.length * ROW_H + 34

  const per90 = (r: RankingRow, k: 'paoe_expected' | 'paoe_actual') => (r[k] / r.minutes) * 90

  return (
    <section id="chapter-3" className="scroll-mt-16 border-t py-16 sm:py-24" style={{ borderColor: 'var(--color-line)' }}>
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <p className="label">Chapter three · The gap</p>
        <h2 className="mt-4 max-w-[20ch] text-4xl leading-[1.02] sm:text-5xl">
          The number is the distance between two dots
        </h2>
        <p className="mt-5 max-w-[58ch] text-[17px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          A model that never sees who is on the ball predicts how much progression a player in that
          role, league, team and game state should produce. The hollow dot is that prediction. The
          filled dot is what actually happened. Everything this project publishes is the line
          between them.
        </p>

        <div className="mt-8 flex flex-wrap items-center gap-2">
          <span className="label mr-1">Position group</span>
          {groups.map((g) => {
            const on = g === group
            return (
              <button
                key={g}
                type="button"
                onClick={() => setGroup(g)}
                className="rounded-md border px-3 py-1.5 text-xs font-medium transition-colors duration-150"
                style={{
                  borderColor: on ? 'var(--color-ink)' : 'var(--color-line)',
                  background: on ? 'var(--color-ink)' : 'transparent',
                  color: on ? 'var(--color-paper)' : 'var(--color-ink-soft)',
                }}
              >
                {positionGroupLabel(g)}s
              </button>
            )
          })}
        </div>

        <div
          className="mt-8 overflow-x-auto rounded-xl border p-4 sm:p-6"
          style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
        >
          <svg
            viewBox={`0 0 ${WIDTH} ${height}`}
            className="w-full min-w-[620px]"
            role="img"
            aria-label={`Expected against actual progression per 90 for the top eight ${positionGroupLabel(group)}s. ${rows
              .map((r) => `${r.player_name}: expected ${per90(r, 'paoe_expected').toFixed(2)}, actual ${per90(r, 'paoe_actual').toFixed(2)}`)
              .join('. ')}`}
          >
            <text x={plotL} y={14} fontSize={10} className="tnum" fill="var(--color-ink-faint)">
              expected
            </text>
            <text x={plotL + plotW} y={14} textAnchor="end" fontSize={10} className="tnum" fill="var(--color-ink-faint)">
              actual, per 90
            </text>

            {rows.map((r, i) => {
              const cy = PAD_T + i * ROW_H + ROW_H / 2
              const xe = x(per90(r, 'paoe_expected'))
              const xa = x(per90(r, 'paoe_actual'))
              return (
                <g key={r.player_id}>
                  <text x={0} y={cy - 3} fontSize={12.5} fill="var(--color-ink)">
                    {r.player_name}
                  </text>
                  <text x={0} y={cy + 10} fontSize={10} className="tnum" fill="var(--color-ink-faint)">
                    {r.team_name}
                  </text>

                  <motion.line
                    x1={xe}
                    x2={xe}
                    y1={cy}
                    y2={cy}
                    stroke="var(--color-paoe)"
                    strokeWidth={2.5}
                    strokeLinecap="round"
                    initial={{ x2: xe }}
                    whileInView={{ x2: xa }}
                    viewport={{ once: true, amount: 0 }}
                    transition={{ duration: 0.7, delay: i * 0.05, ease: EASE }}
                  />
                  {/* Expected: hollow, so it reads as the reference not a value. */}
                  <circle cx={xe} cy={cy} r={4} fill="var(--color-wash)" stroke="var(--color-line)" strokeWidth={1.5} />
                  <motion.circle
                    cy={cy}
                    r={5}
                    fill="var(--color-paoe)"
                    initial={{ cx: xe }}
                    whileInView={{ cx: xa }}
                    viewport={{ once: true, amount: 0 }}
                    transition={{ duration: 0.7, delay: i * 0.05, ease: EASE }}
                  />
                  <text
                    x={WIDTH - 8}
                    y={cy + 4}
                    textAnchor="end"
                    fontSize={12}
                    className="tnum"
                    fill="var(--color-ink)"
                  >
                    {formatSigned(r.paoe_per90, 3)}
                  </text>
                </g>
              )
            })}
          </svg>
        </div>

        <p className="mt-5 max-w-[62ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          Note how far apart the hollow dots are. Players are not measured against one league
          average; each is measured against a prediction built for their own circumstances, which is
          why a full-back and a winger can both be above their own line.{' '}
          <Link href="/methodology" className="underline underline-offset-4" style={{ color: 'var(--color-paoe)' }}>
            What the model conditions on
          </Link>
          .
        </p>
      </div>
    </section>
  )
}
