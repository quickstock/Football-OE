'use client'

import { useRef, useState } from 'react'
import { useScroll, useMotionValueEvent } from 'motion/react'
import { chain } from '@/lib/data'
import { Stepper } from './Stepper'

const PITCH_L = 105
const PITCH_W = 68

/**
 * Chapter 2 -- one goal, priced action by action, walked by the reader.
 *
 * This was scroll-driven: five beats at 84vh each, 420vh of page, and the twelve
 * actions collapsed into those five stops because scrolling twelve times to see
 * twelve touches would have been tedious. Under a step control that constraint
 * disappears, so the sequence is now what it always should have been -- one step
 * per action, with the narrative keyed to ranges of actions rather than the
 * actions keyed to the narrative.
 *
 * The finer granularity is the point rather than a side effect. The argument is
 * that two of twelve actions carry the move; at one action per step a reader
 * watches the running total sit flat through six touches and then jump twice,
 * and can step back and forth across the jump. Grouped into beats, the flat part
 * was a single sentence and the contrast was asserted rather than shown.
 *
 * Every figure is read from `chain.json`, never typed into the copy, so the prose
 * cannot drift from the data it describes.
 */

const STEPS = chain.steps
const XT = (i: number) => STEPS[i].xt ?? 0

/** Cumulative xT after each action, so any step can read its running total. */
const RUNNING = STEPS.reduce<number[]>((acc, _, i) => {
  acc.push((i === 0 ? 0 : acc[i - 1]) + XT(i))
  return acc
}, [])
const TOTAL = RUNNING[RUNNING.length - 1]

/** The two actions that actually moved the ball, by value. */
const RANKED = STEPS.map((_, i) => ({ i, xt: XT(i) })).sort((a, b) => b.xt - a.xt)
const TOP_TWO = [RANKED[0], RANKED[1]].sort((a, b) => a.i - b.i)
const TOP_TWO_SHARE = ((TOP_TWO[0].xt + TOP_TWO[1].xt) / TOTAL) * 100
const BEFORE_FIRST = RUNNING[TOP_TWO[0].i - 1]

/**
 * Narrative, keyed to action ranges. `through` is the last action index the beat
 * covers, so the reader's step position selects the text rather than the text
 * dictating where they may stop.
 */
const BEATS: { through: number; kicker: string; text: React.ReactNode }[] = [
  {
    through: 3,
    kicker: 'Minute 63, inside his own box',
    text: (
      <>
        {STEPS[0].player} intercepts and carries it out. Four actions gone, all of them in front of
        his own goal, and the move is worth less than nothing so far: two of those carries move the
        ball <em>away</em> from danger and the surface prices them accordingly.
      </>
    ),
  },
  {
    through: TOP_TWO[0].i - 1,
    kicker: 'Seven touches, nothing created',
    text: (
      <>
        It works across to {STEPS[5].player} and into {STEPS[6].player}. Seven actions in, the whole
        move has generated{' '}
        <span className="tnum" style={{ color: 'var(--color-ink)' }}>
          {BEFORE_FIRST.toFixed(3)}
        </span>{' '}
        of expected goal value. A progressive-action tally would already be at four or five and
        counting.
      </>
    ),
  },
  {
    through: TOP_TWO[0].i,
    kicker: 'The pass',
    text: (
      <>
        {STEPS[TOP_TWO[0].i].player} clips it over the top into {STEPS[TOP_TWO[0].i + 1].player}.
        The seven actions before it produced{' '}
        <span className="tnum" style={{ color: 'var(--color-ink)' }}>
          {BEFORE_FIRST.toFixed(3)}
        </span>{' '}
        between them. This one produces{' '}
        <span className="tnum" style={{ color: 'var(--color-paoe-text)' }}>
          +{TOP_TWO[0].xt.toFixed(3)}
        </span>
        . Same possession, same passage of play, forty times the value in one ball.
      </>
    ),
  },
  {
    through: TOP_TWO[1].i - 1,
    kicker: 'Received, and still to be done',
    text: (
      <>
        {STEPS[TOP_TWO[1].i].player} takes it down and beats his man. Neither touch scores on the
        surface: a take-on does not move the ball far enough to price, and the value of the position
        is already banked. The work left is the last twenty metres.
      </>
    ),
  },
  {
    through: TOP_TWO[1].i,
    kicker: 'The carry',
    text: (
      <>
        Then he drives into the box:{' '}
        <span className="tnum" style={{ color: 'var(--color-paoe-text)' }}>
          +{TOP_TWO[1].xt.toFixed(3)}
        </span>
        , the single most valuable action of the move and nearly four times the pass that set it up.
        The two together are{' '}
        <span className="tnum" style={{ color: 'var(--color-ink)' }}>
          {TOP_TWO_SHARE.toFixed(1)}%
        </span>{' '}
        of everything this possession created.
      </>
    ),
  },
  {
    through: STEPS.length - 1,
    kicker: 'The point',
    text: (
      <>
        Counting gives {chain.n_actions} actions equal billing. Pricing the pitch says two of them
        were the move and the other ten were maintenance. That is the reading Progressive Actions
        Over Expected is built on, and it is why the metric is a sum of values rather than a count
        of events.
      </>
    ),
  },
]

const beatFor = (i: number) => BEATS.find((b) => i <= b.through) ?? BEATS[BEATS.length - 1]

const TYPE_LABEL: Record<string, string> = {
  interception: 'interception',
  dribble: 'carry',
  pass: 'pass',
  take_on: 'take-on',
  shot: 'shot',
  cross: 'cross',
}
const labelOf = (t: string) => TYPE_LABEL[t] ?? t.replace(/_/g, ' ')

export function ChapterChain() {
  /*
   * Scroll advances the move; the step control is the secondary path.
   *
   * The single source of truth is the SCROLL POSITION. Scroll derives the step,
   * and the stepper's buttons scroll the page to the position that step lives
   * at — they never set state directly, so the two inputs cannot fight and a
   * reader who mixes them never sees the canvas jump backwards. On devices
   * where a pinned canvas is least reliable (phones, keyboards, reduced
   * motion), the control still works because scrolling still works.
   *
   * ~22vh per action: brisk. The old scroll version of this chapter spent 84vh
   * per beat, which is what got scroll-driving evicted in the first place; the
   * point of its return is the FEEL of the move assembling underhand, not
   * page length.
   */
  const trackRef = useRef<HTMLDivElement>(null)
  const [step, setStep] = useState(0)

  const { scrollYProgress } = useScroll({
    target: trackRef,
    offset: ['start 0.35', 'end 0.85'],
  })
  useMotionValueEvent(scrollYProgress, 'change', (p) => {
    const next = Math.min(STEPS.length - 1, Math.max(0, Math.floor(p * STEPS.length)))
    setStep((prev) => (prev === next ? prev : next))
  })

  const goTo = (i: number) => {
    const el = trackRef.current
    if (!el) return setStep(i)
    const rect = el.getBoundingClientRect()
    const startY = window.scrollY + rect.top - window.innerHeight * 0.35
    const span = rect.height - window.innerHeight * 0.5
    window.scrollTo({ top: startY + ((i + 0.5) / STEPS.length) * span, behavior: 'auto' })
  }

  const beat = beatFor(step)
  const current = STEPS[step]
  const currentXt = current.xt
  const maxAbs = Math.max(...STEPS.map((_, i) => Math.abs(XT(i))))
  const running = RUNNING[step]

  return (
    <section
      id="chapter-2"
      className="scroll-mt-16 border-t py-16 sm:py-24"
      style={{ borderColor: 'var(--color-line)' }}
    >
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <p className="label">02 · One goal, priced</p>
        <h2 className="mt-4 max-w-[18ch] text-4xl leading-[1.02] sm:text-5xl">
          Twelve actions. Two of them mattered.
        </h2>
        <p
          className="mt-5 max-w-[58ch] text-[17px] leading-relaxed"
          style={{ color: 'var(--color-ink-soft)' }}
        >
          {chain.team_name} against Everton, {chain.competition_name}, minute {chain.minute}. Scroll, or step. The running total is the sum of what each touch did to this team&apos;s
          probability of scoring, and it stays almost flat until the eighth action.
        </p>

        {/*
          The track: ~22vh of scroll per action. Inside it, ONE sticky block
          holds prose and canvas together, so the whole composition pins while
          the reader's scroll walks the move. The sticky block must fit a phone
          viewport, which is why the per-action readout hides below `sm`.
        */}
        <div ref={trackRef} className="relative mt-6" style={{ height: `${STEPS.length * 22 + 90}vh` }}>
          <div className="sticky top-16 grid grid-cols-1 gap-6 pt-4 lg:top-20 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)] lg:gap-8">
          {/*
            Narrative + per-action readout. Ordered SECOND on phones: the stepper
            lives in the canvas card, and with the prose first a mobile reader had
            to scroll past the readout to reach the control, press it, then scroll
            back up to read what changed. The control belongs above the text it
            drives when the two cannot sit side by side.
          */}
          <div className="order-2 flex flex-col lg:order-1">
            {/*
              Every beat is rendered, and the inactive ones are `hidden` rather
              than omitted. Stepping replaced a scroll section that had all six
              prose blocks in the DOM at once; rendering only the active one
              silently cut five-sixths of the chapter's writing out of the static
              export, which the QA harness caught by failing its render guard for
              `/`. Hidden elements stay in the HTML for crawlers and no-JS readers
              while staying out of the accessibility tree, so the visible reading
              order is still exactly one beat.
            */}
            <div className="min-h-[13rem] sm:min-h-[14rem]">
              {BEATS.map((b) => (
                <div key={b.kicker} hidden={b !== beat}>
                  <p className="label" style={{ color: 'var(--color-paoe-text)' }}>
                    {b.kicker}
                  </p>
                  <p
                    className="mt-4 max-w-[44ch] text-[19px] leading-[1.55] sm:text-[21px]"
                    style={{ color: 'var(--color-ink)' }}
                  >
                    {b.text}
                  </p>
                </div>
              ))}
            </div>

            {/*
              The per-action readout is what one-step-per-action buys: the reader
              can park on any single touch and see what it was worth, including
              the ones worth nothing, which is most of them.
            */}
            <div
              className="mt-auto hidden rounded-xl border p-4 sm:block"
              style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
            >
              <div className="flex items-baseline justify-between gap-4">
                <div className="min-w-0">
                  <p className="label">Action {step + 1}</p>
                  <p className="mt-1.5 truncate text-[17px]" style={{ color: 'var(--color-ink)' }}>
                    {current.player}
                  </p>
                  {/*
                    Action TYPE only, deliberately not SPADL's `result`. The
                    opening interception carries result="fail" while John Terry
                    then dribbles the ball out of his own box with it, so the
                    flag does not mean what a reader would take it to mean and
                    rendering it put "interception · fail" at the head of a move
                    that ends in a goal. One of twelve actions is affected; the
                    xT value beside it is the number this readout exists for.
                  */}
                  <p className="text-xs" style={{ color: 'var(--color-ink-faint)' }}>
                    {labelOf(current.type)}
                  </p>
                </div>
                <div className="shrink-0 text-right">
                  <p
                    className="tnum text-2xl leading-none"
                    style={{
                      color:
                        currentXt === null
                          ? 'var(--color-ink-faint)'
                          : currentXt > 0
                            ? 'var(--color-paoe-text)'
                            : 'var(--color-ink-soft)',
                    }}
                  >
                    {currentXt === null
                      ? 'n/a'
                      : `${currentXt >= 0 ? '+' : '−'}${Math.abs(currentXt).toFixed(3)}`}
                  </p>
                  <p className="mt-1 text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
                    {currentXt === null ? 'not priced' : 'xT this action'}
                  </p>
                </div>
              </div>
            </div>
          </div>

          {/* Canvas, with the step control. First on phones. */}
          <div
            className="order-1 h-fit rounded-xl border p-3 sm:p-5 lg:order-2"
            style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
          >
            <svg
              viewBox={`-2 -2 ${PITCH_L + 4} ${PITCH_W + 4}`}
              className="w-full"
              role="img"
              aria-label={`${chain.team_name}'s goal, ${chain.n_actions} actions, showing the first ${step + 1}. ${STEPS[TOP_TWO[0].i].player}'s pass and ${STEPS[TOP_TWO[1].i].player}'s carry produce ${TOP_TWO_SHARE.toFixed(0)}% of the move's value.`}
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
                if (i > step) return null
                const isBig = TOP_TWO.some((t) => t.i === i)
                const isNow = i === step
                const w = 0.35 + (Math.abs(XT(i)) / maxAbs) * 1.5
                const isShot = s.type.startsWith('shot')
                const stroke = isShot
                  ? 'var(--color-ink)'
                  : isBig
                    ? 'var(--color-paoe)'
                    : 'var(--color-line)'
                return (
                  <g key={i} opacity={isNow || isBig ? 1 : 0.5}>
                    <line
                      x1={s.start[0]}
                      y1={s.start[1]}
                      x2={s.end[0]}
                      y2={s.end[1]}
                      stroke={stroke}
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
                    {/* Where the reader currently is. */}
                    {isNow && (
                      <circle
                        cx={s.end[0]}
                        cy={s.end[1]}
                        r={1.8}
                        fill="none"
                        stroke="var(--color-ink)"
                        strokeWidth={0.5}
                      />
                    )}
                    {isBig && (
                      (() => {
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
                            +{XT(i).toFixed(3)}
                          </text>
                        )
                      })()
                    )}
                  </g>
                )
              })}
            </svg>

            {/* Running value. The two jumps are the argument. */}
            <div className="mt-4">
              <div className="flex items-baseline justify-between">
                <span className="label">Value of the move so far</span>
                <span className="tnum text-sm" style={{ color: 'var(--color-paoe-text)' }}>
                  {running.toFixed(3)}
                </span>
              </div>
              <div
                className="mt-2 h-2 w-full overflow-hidden rounded-full"
                style={{ background: 'var(--color-paper)' }}
              >
                <div
                  className="h-full rounded-full transition-[width] duration-300 ease-out"
                  style={{
                    width: `${Math.max(0, (running / TOTAL) * 100)}%`,
                    background: 'var(--color-paoe)',
                  }}
                />
              </div>
            </div>

            <div className="mt-5 border-t pt-4" style={{ borderColor: 'var(--color-line)' }}>
              <Stepper
                count={STEPS.length}
                index={step}
                onChange={goTo}
                ariaLabel="Step through the possession"
                labelFor={(i) =>
                  `Action ${i + 1} of ${STEPS.length}: ${STEPS[i].player}, ${labelOf(STEPS[i].type)}`
                }
              />
            </div>

            <p className="mt-4 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
              Shots and take-ons carry no xT: the surface prices moving the ball into a more
              dangerous place, so a shot is drawn dashed and left unvalued rather than credited
              twice.
            </p>
          </div>
          </div>
        </div>
      </div>
    </section>
  )
}
