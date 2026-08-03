'use client'

import Link from 'next/link'
import { motion } from 'motion/react'
import { GridRule } from '../PitchGrid'
import { rankings } from '@/lib/data'

const EASE = [0.23, 1, 0.32, 1] as const

/**
 * The handoff from story mode to tool mode.
 *
 * The brief calls for "a clear moment where the story ends and the site says go
 * deeper" -- so this is styled as an ending, not another chapter: the grid rule
 * closes the narrative, the type states plainly that the argument is over, and
 * the two doors out are the tool's two entry points. No chart here on purpose;
 * after five chapters of charts, the absence is what marks the ending.
 */
export function Transition() {
  return (
    <section className="border-t" style={{ borderColor: 'var(--color-line)' }}>
      <div className="mx-auto max-w-7xl px-5 py-24 sm:px-8 sm:py-32">
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0 }}
          transition={{ duration: 0.6, ease: EASE }}
        >
          <p className="label">End of the story</p>
          <h2 className="display-xl mt-6 max-w-[16ch] text-[clamp(2.4rem,7vw,4.8rem)]">
            That was the argument. Here is the evidence.
          </h2>
          <p className="mt-6 max-w-[54ch] text-[17px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
            Every chart above was drawn from one table:{' '}
            <span className="tnum">{rankings.length.toLocaleString()}</span> player-seasons, both
            layers, every figure with its interval. The tool is that table with the story stripped
            out: dense, sortable, and built for people who want to check the working or find
            their own.
          </p>

          <div className="mt-10 flex flex-wrap items-center gap-x-8 gap-y-4">
            <Link
              href="/rankings"
              className="rounded-md px-6 py-3 text-sm font-medium transition-transform duration-150 ease-out hover:-translate-y-px active:scale-[0.98]"
              style={{ background: 'var(--color-ink)', color: 'var(--color-paper)' }}
            >
              Open the rankings
            </Link>
            <Link
              href="/methodology"
              className="text-sm underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
              style={{ color: 'var(--color-ink-soft)' }}
            >
              Read the methodology
            </Link>
          </div>
        </motion.div>
      </div>
      <GridRule className="mx-auto max-w-7xl" />
    </section>
  )
}
