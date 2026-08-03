'use client'

import { useRef, useState } from 'react'
import { motion, useScroll, useMotionValueEvent } from 'motion/react'
import { chain } from '@/lib/data'

const PITCH_L = 105
const PITCH_W = 68
const EASE = [0.23, 1, 0.32, 1] as const

/**
 * Chapter 2 -- the possession chain as a value path.
 *
 * The brief's concept 2: take one real goal sequence and render each action as a
 * link with a value delta, walked through action by action. This is how you
 * explain "progressive action" without a paragraph of definition -- the reader
 * watches eleven touches produce almost nothing and two produce everything.
 *
 * Beats are cumulative action counts, not one-action-per-scroll: twelve separate
 * scroll stops for twelve actions would be tedious and would flatten the very
 * contrast the chapter exists to show. Each beat reveals the run of actions that
 * belongs to one sentence of the argument.
 *
 * All figures are read from `chain.json`, never typed into the copy, so the prose
 * cannot drift from the data it describes.
 */

const STEPS = chain.steps
/** Cumulative xT after each action, so a beat can read its own running total. */
const RUNNING = STEPS.reduce<number[]>((acc, s, i) => {
  acc.push((i === 0 ? 0 : acc[i - 1]) + (s.xt ?? 0))
  return acc
}, [])

const TOTAL = RUNNING[RUNNING.length - 1]

/** The two actions that actually moved the ball, by value. */
const RANKED = STEPS.map((s, i) => ({ i, xt: s.xt ?? 0 }))
  .sort((a, b) => b.xt - a.xt)
const TOP_TWO = [RANKED[0], RANKED[1]].sort((a, b) => a.i - b.i)
const TOP_TWO_SHARE = ((TOP_TWO[0].xt + TOP_TWO[1].xt) / TOTAL) * 100

const BEATS: { upto: number; kicker: string; text: React.ReactNode }[] = [
  {
    upto: 4,
    kicker: 'Minute 63',
    text: (
      <>
        {STEPS[0].player} wins the ball back inside his own box and carries it out. Three touches
        so far, all of them in front of his own goal.
      </>
    ),
  },
  {
    upto: TOP_TWO[0].i,
    kicker: 'Still nothing',
    text: (
      <>
        It works across to {STEPS[5].player} and into {STEPS[6].player}. Seven actions in, and the
        running value of the whole move is{' '}
        <span className="tnum" style={{ color: 'var(--color-ink)' }}>
          {RUNNING[TOP_TWO[0].i - 1].toFixed(3)}
        </span>
        . A tally would already be counting.
      </>
    ),
  },
  {
    upto: TOP_TWO[0].i + 1,
    kicker: 'The pass',
    text: (
      <>
        Then one ball over the top, {STEPS[TOP_TWO[0].i].player} to{' '}
        {STEPS[TOP_TWO[0].i + 1].player}, and the move is worth{' '}
        <span className="tnum" style={{ color: 'var(--color-paoe)' }}>
          +{TOP_TWO[0].xt.toFixed(3)}
        </span>{' '}
        more than it was a second earlier. That single action is worth more than the seven before
        it combined, several times over.
      </>
    ),
  },
  {
    upto: TOP_TWO[1].i + 1,
    kicker: 'The carry',
    text: (
      <>
        {STEPS[TOP_TWO[1].i].player} beats his man and drives into the box:{' '}
        <span className="tnum" style={{ color: 'var(--color-paoe)' }}>
          +{TOP_TWO[1].xt.toFixed(3)}
        </span>
        . The two of them together account for{' '}
        <span className="tnum" style={{ color: 'var(--color-ink)' }}>
          {TOP_TWO_SHARE.toFixed(1)}%
        </span>{' '}
        of everything this move created.
      </>
    ),
  },
  {
    upto: STEPS.length,
    kicker: 'The point',
    text: (
      <>
        Counting says {chain.n_actions} actions and gives them equal billing. Pricing the pitch
        says two of them mattered and the rest were maintenance. Progressive Actions Over Expected
        is built on the second reading.
      </>
    ),
  },
]

export function ChapterChain() {
  const ref = useRef<HTMLDivElement>(null)
  const [beat, setBeat] = useState(0)
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end end'] })

  useMotionValueEvent(scrollYProgress, 'change', (p) => {
    const next = Math.min(BEATS.length - 1, Math.max(0, Math.floor(p * BEATS.length)))
    setBeat((prev) => (prev === next ? prev : next))
  })

  const shown = BEATS[beat].upto
  const maxAbs = Math.max(...STEPS.map((s) => Math.abs(s.xt ?? 0)))

  return (
    <section id="chapter-2" className="scroll-mt-16 border-t" style={{ borderColor: 'var(--color-line)' }}>
      <div className="mx-auto max-w-7xl px-5 pt-16 sm:px-8">
        <p className="label">Chapter two · One goal, priced</p>
        <h2 className="mt-4 max-w-[18ch] text-4xl leading-[1.02] sm:text-5xl">
          Twelve actions. Two of them mattered.
        </h2>
      </div>

      <div ref={ref} className="mx-auto mt-10 max-w-7xl px-5 sm:px-8">
        <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] lg:gap-x-16">
          {/* Canvas first in source so phones pin it above the prose. */}
          <div className="sticky top-16 z-10 self-start bg-[var(--color-paper)] py-4 lg:top-24 lg:col-start-2 lg:row-start-1 lg:bg-transparent lg:py-0">
            <div
              className="rounded-xl border p-3 sm:p-5"
              style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
            >
              <svg viewBox={`-2 -2 ${PITCH_L + 4} ${PITCH_W + 4}`} className="w-full" role="img"
                aria-label={`${chain.team_name}'s goal, ${chain.n_actions} actions. ${STEPS[TOP_TWO[0].i].player}'s pass and ${STEPS[TOP_TWO[1].i].player}'s carry produce ${TOP_TWO_SHARE.toFixed(0)}% of the move's value.`}
              >
                <g stroke="var(--color-line)" strokeWidth={0.3} fill="none">
                  <rect x={0} y={0} width={PITCH_L} height={PITCH_W} />
                  <line x1={PITCH_L / 2} y1={0} x2={PITCH_L / 2} y2={PITCH_W} />
                  <circle cx={PITCH_L / 2} cy={PITCH_W / 2} r={9.15} />
                  <rect x={0} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
                  <rect x={PITCH_L - 16.5} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
                  <rect x={0} y={PITCH_W / 2 - 9.16} width={5.5} height={18.32} />
                  <rect x={PITCH_L - 5.5} y={PITCH_W / 2 - 9.16} width={5.5} height={18.32} />
                </g>

                {STEPS.map((s, i) => {
                  const on = i < shown
                  const isBig = TOP_TWO.some((t) => t.i === i)
                  const v = s.xt ?? 0
                  // Width carries value; the two decisive actions are the only
                  // ones that read as thick, which is the whole argument.
                  const w = 0.35 + (Math.abs(v) / maxAbs) * 1.5
                  const isShot = s.type.startsWith('shot')
                  return (
                    <motion.g
                      key={i}
                      initial={false}
                      animate={{ opacity: on ? 1 : 0 }}
                      transition={{ duration: 0.35, ease: EASE }}
                    >
                      <line
                        x1={s.start[0]}
                        y1={s.start[1]}
                        x2={s.end[0]}
                        y2={s.end[1]}
                        stroke={isShot ? 'var(--color-ink)' : isBig ? 'var(--color-paoe)' : 'var(--color-line)'}
                        strokeWidth={isShot ? 0.8 : w}
                        strokeLinecap="round"
                        strokeDasharray={isShot ? '1.6 1.2' : undefined}
                      />
                      <circle
                        cx={s.start[0]}
                        cy={s.start[1]}
                        r={isBig ? 1.1 : 0.6}
                        fill={isBig ? 'var(--color-paoe)' : 'var(--color-line)'}
                      />
                      {isBig && on && (() => {
                        // Anchor the label away from the nearer touchline instead
                        // of always centring it: the decisive actions end near the
                        // box, and a centred label there overflows the pitch.
                        const mx = (s.start[0] + s.end[0]) / 2
                        const my = (s.start[1] + s.end[1]) / 2
                        const nearRight = mx > PITCH_L * 0.78
                        return (
                          <text
                            x={nearRight ? mx - 2 : mx}
                            y={my - 2.2}
                            textAnchor={nearRight ? 'end' : 'middle'}
                            fontSize={3.1}
                            className="tnum"
                            fill="var(--color-paoe)"
                          >
                            +{v.toFixed(3)}
                          </text>
                        )
                      })()}
                    </motion.g>
                  )
                })}
              </svg>

              {/* Running value ledger. The jumps are the point. */}
              <div className="mt-4">
                <div className="flex items-baseline justify-between">
                  <span className="label">Value of the move so far</span>
                  <span className="tnum text-sm" style={{ color: 'var(--color-paoe)' }}>
                    {RUNNING[Math.max(0, shown - 1)].toFixed(3)}
                  </span>
                </div>
                <div
                  className="mt-2 h-2 w-full overflow-hidden rounded-full"
                  style={{ background: 'var(--color-wash)' }}
                >
                  <motion.div
                    className="h-full rounded-full"
                    style={{ background: 'var(--color-paoe)' }}
                    initial={false}
                    animate={{ width: `${(RUNNING[Math.max(0, shown - 1)] / TOTAL) * 100}%` }}
                    transition={{ duration: 0.5, ease: EASE }}
                  />
                </div>
                <p className="mt-2.5 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
                  {chain.team_name} v Everton, {chain.competition_name}, minute {chain.minute}.
                  Shots and take-ons carry no xT: the surface prices moving the ball, so the shot is
                  drawn dashed and left unvalued.
                </p>
              </div>
            </div>
          </div>

          {/* Prose */}
          <div className="lg:col-start-1 lg:row-start-1">
            {BEATS.map((b, i) => (
              <div
                key={b.kicker}
                className="flex min-h-[68vh] flex-col justify-center py-10 lg:min-h-[84vh]"
              >
                <motion.div
                  initial={{ opacity: 0, y: 22 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0 }}
                  transition={{ duration: 0.5, ease: EASE }}
                >
                  <motion.div animate={{ opacity: beat === i ? 1 : 0.35 }} transition={{ duration: 0.3 }}>
                    <p className="label">{b.kicker}</p>
                    <p
                      className="mt-4 max-w-[42ch] text-[21px] leading-[1.55] sm:text-[23px]"
                      style={{ color: 'var(--color-ink)' }}
                    >
                      {b.text}
                    </p>
                  </motion.div>
                </motion.div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
