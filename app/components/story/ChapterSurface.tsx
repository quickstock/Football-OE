'use client'

import { useRef, useState } from 'react'
import { motion, useScroll, useMotionValueEvent } from 'motion/react'
import { PitchGrid } from '../PitchGrid'
import { xtGrid } from '@/lib/data'

/**
 * Chapter 1 -- the xT surface as hero.
 *
 * The brief's priority-one visualization: an animated value grid over the pitch
 * that builds as the reader scrolls. Four beats of prose hand off to one sticky
 * canvas which inks column by column, left to right, so the surface grows toward
 * goal exactly as the argument does.
 *
 * The canvas is `sticky`, not pinned by a library: the scrollbar keeps its
 * normal meaning. Hijacked scroll is the most common way these sections break on
 * trackpads and phones, and the brief is explicit that a stuttering scroll story
 * is a failed one.
 *
 * On phones the canvas pins to the top of the viewport above the prose rather
 * than beside it -- designed for that width, not degraded into it.
 */

const BEATS = [
  {
    kicker: 'The problem',
    text: (
      <>
        A pass moves the ball forty metres upfield. Conventional counting has one verdict
        available: <em>one progressive pass</em>. The same verdict whether it ended somewhere
        dangerous or somewhere harmless.
      </>
    ),
  },
  {
    kicker: 'The idea',
    text: (
      <>
        So price the pitch instead. Every cell carries the probability that a possession starting
        there ends as a goal.
      </>
    ),
  },
  {
    kicker: 'The shape',
    text: (
      <>
        Value does not rise evenly up the pitch. It stays nearly flat across a player&apos;s own
        half, then climbs steeply in the last twenty metres and concentrates hard in the centre of
        the box.
      </>
    ),
  },
  {
    kicker: 'The consequence',
    text: (
      <>
        Which means a pass is worth the difference between where it ended and where it started. Two
        forty-metre passes can differ by an order of magnitude, and now the number says so.
      </>
    ),
  },
]

export function ChapterSurface() {
  const ref = useRef<HTMLDivElement>(null)
  const [beat, setBeat] = useState(0)
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end end'] })

  useMotionValueEvent(scrollYProgress, 'change', (p) => {
    const next = Math.min(BEATS.length - 1, Math.max(0, Math.floor(p * BEATS.length)))
    setBeat((prev) => (prev === next ? prev : next))
  })

  // Beat 0 shows the empty grid; the surface inks from beat 1 onward and is
  // complete by the last beat.
  const build = beat === 0 ? 0 : Math.min(1, (beat / (BEATS.length - 1)) * 1.15)
  const max = Math.max(...xtGrid.grid.flat())

  return (
    <section id="chapter-1" className="scroll-mt-16">
      <div ref={ref} className="mx-auto max-w-7xl px-5 sm:px-8">
        {/*
          Block flow on phones, two columns from `lg`. This is deliberate, not a
          breakpoint accident.

          On a phone the canvas is FIRST in the DOM and sticks to the top of the
          viewport while the prose scrolls under it. That requires the canvas and
          the prose to share one tall scrolling parent -- as separate rows of a
          stacked grid the canvas cell is only as tall as itself, sticky has zero
          travel, and it silently scrolls away (measured: it sat 1285px above the
          viewport). `self-start` is what lets it stick inside the taller grid row
          at `lg`; without it the cell stretches to full row height and, again,
          never sticks.
        */}
        <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] lg:gap-x-16">
          {/* Canvas. First in source so phones pin it above the prose. */}
          <div className="sticky top-16 z-10 self-start bg-[var(--color-paper)] py-4 lg:top-24 lg:col-start-2 lg:row-start-1 lg:bg-transparent lg:py-0">
            <div
              className="rounded-xl border p-3 sm:p-5"
              style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
            >
              <PitchGrid variant="surface" markings progress={build} className="w-full" />

              {/* Legend. States the sqrt scale rather than hiding it. */}
              <div className="mt-3 flex items-center gap-3 sm:mt-4">
                <span className="tnum text-[10px]" style={{ color: 'var(--color-ink-faint)' }}>
                  0
                </span>
                <div className="flex h-1.5 flex-1 gap-px">
                  {Array.from({ length: 24 }, (_, i) => (
                    <div
                      key={i}
                      className="flex-1"
                      style={{
                        background: `color-mix(in oklab, var(--color-paoe) ${((i + 1) / 24) * 92}%, var(--color-wash))`,
                      }}
                    />
                  ))}
                </div>
                <span className="tnum text-[10px]" style={{ color: 'var(--color-ink-faint)' }}>
                  {max.toFixed(2)}
                </span>
              </div>
              {/* Provenance is desktop-only: on a phone it costs a third of the
                  pinned panel's height and pushes the pitch itself out of view. */}
              <p
                className="mt-2.5 hidden text-[11px] leading-snug sm:block"
                style={{ color: 'var(--color-ink-faint)' }}
              >
                Goal probability per possession, {xtGrid.w} &times; {xtGrid.l} cells, fitted on{' '}
                <span className="tnum">{xtGrid.n_actions.toLocaleString()}</span> actions from{' '}
                <span className="tnum">{xtGrid.n_games.toLocaleString()}</span> matches. Square-root
                colour scale: the surface is steep enough that a linear ramp renders midfield blank.
              </p>
            </div>
          </div>

          {/* Prose column */}
          <div className="lg:col-start-1 lg:row-start-1">
            {BEATS.map((b, i) => (
              <div
                key={b.kicker}
                className="flex min-h-[68vh] flex-col justify-center py-10 lg:min-h-[86vh]"
              >
                <motion.div
                  initial={{ opacity: 0, y: 22 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0 }}
                  transition={{ duration: 0.5, ease: [0.23, 1, 0.32, 1] }}
                >
                  <motion.div animate={{ opacity: beat === i ? 1 : 0.35 }} transition={{ duration: 0.3 }}>
                    <p className="label">
                      {String(i + 1).padStart(2, '0')} · {b.kicker}
                    </p>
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
