'use client'

import { useRef } from 'react'
import Link from 'next/link'
import { motion, useScroll, useTransform } from 'motion/react'
import { PitchGrid } from '../PitchGrid'

/**
 * The front door.
 *
 * No stats in the hero, per the brief: one statement of what this is and why it
 * exists. The pitch grid sits behind the type as a ghost, so the identity motif
 * is present from the first frame without competing with the headline -- the
 * inked version of the same grid is the payoff in chapter one.
 *
 * `min-h-[100dvh]`, never `h-screen`: mobile Safari's address bar makes `100vh`
 * taller than the visible viewport, which pushes the CTA under the fold on
 * exactly the devices where roughly half this traffic lives.
 */
export function Hero({ eyebrow }: { eyebrow: string }) {
  const ref = useRef<HTMLElement>(null)
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end start'] })

  const y = useTransform(scrollYProgress, [0, 1], [0, 90])
  const opacity = useTransform(scrollYProgress, [0, 0.8], [1, 0])
  const gridY = useTransform(scrollYProgress, [0, 1], [0, -50])
  const cue = useTransform(scrollYProgress, [0, 0.12], [1, 0])

  return (
    <section
      ref={ref}
      className="relative flex min-h-[100dvh] flex-col justify-center overflow-hidden px-5 sm:px-8"
    >
      <motion.div
        aria-hidden
        style={{ y: gridY }}
        className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 opacity-[0.5]"
      >
        <PitchGrid variant="ghost" markings className="mx-auto w-full max-w-6xl" />
      </motion.div>

      <motion.div style={{ y, opacity }} className="relative mx-auto w-full max-w-6xl">
        <p className="label">{eyebrow}</p>

        <h1 className="display-xl mt-7 text-[clamp(3rem,13vw,9.5rem)]">
          <span className="block">Over</span>
          <span className="block" style={{ color: 'var(--color-paoe)' }}>
            Expected
          </span>
        </h1>

        <p
          className="mt-9 max-w-[44ch] text-lg leading-[1.6] sm:text-xl"
          style={{ color: 'var(--color-ink-soft)' }}
        >
          Football counts what players do. It rarely asks what they were already
          likely to do. This is an attempt at the second question.
        </p>

        <div className="mt-11 flex flex-wrap items-center gap-x-8 gap-y-4">
          <Link
            href="#chapter-1"
            className="rounded-md px-6 py-3 text-sm font-medium transition-transform duration-150 ease-out hover:-translate-y-px active:scale-[0.98]"
            style={{ background: 'var(--color-ink)', color: 'var(--color-paper)' }}
          >
            Start reading
          </Link>
          <Link
            href="/rankings"
            className="text-sm underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
            style={{ color: 'var(--color-ink-soft)' }}
          >
            Skip to the numbers
          </Link>
        </div>
      </motion.div>

      <motion.div
        style={{ opacity: cue }}
        className="absolute inset-x-0 bottom-8 flex justify-center"
        aria-hidden
      >
        <span className="label">Scroll</span>
      </motion.div>
    </section>
  )
}
