'use client'

import { motion } from 'motion/react'

export interface StabilityRow {
  label: string
  value: number
  color: string
  /** Muted/secondary variant of the same metric family (opacity, not a new hue). */
  muted?: boolean
}

const container = {
  hidden: {},
  show: { transition: { staggerChildren: 0.08 } },
}

/**
 * Horizontal bar chart for split-half Pearson r across metric variants --
 * the direct evidence for the endogeneity finding (conditioning on more
 * produced a better-fitting model that replicated worse). Four rows, each
 * directly labeled, so no hover/tooltip layer is needed (dataviz guidance:
 * direct labels are enough at this count). The 0.2 hard-fail line is the
 * project's own published stability floor, not a decorative reference.
 */
export function StabilityChart({ rows, threshold }: { rows: StabilityRow[]; threshold: number }) {
  const domainMax = 1
  const width = 100

  return (
    <div role="img" aria-label={`Split-half Pearson r by metric: ${rows.map((r) => `${r.label} ${r.value}`).join(', ')}`}>
      <motion.div
        className="space-y-3"
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, amount: 0 }}
        variants={container}
      >
        {/*
          Label stacks ABOVE the bar below `sm`. Side-by-side, the 16rem label column
          eats most of a 390px viewport and leaves every bar a few unreadable pixels
          wide (confirmed in a real 390px browser during QA) -- the bar has to own the
          full width once the viewport is narrow.
        */}
        {rows.map((row) => (
          <div key={row.label} className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:gap-3">
            <span className="text-sm sm:w-64 sm:shrink-0" style={{ color: 'var(--color-ink-soft)' }}>
              {row.label}
            </span>
            <div className="flex flex-1 items-center gap-3">
              <div className="relative h-3 flex-1 rounded-full" aria-hidden="true">
                <div className="absolute inset-0 rounded-full" style={{ background: row.color, opacity: 0.14 }} />
                <motion.div
                  className="absolute inset-y-0 left-0 rounded-full"
                  style={{ background: row.color, opacity: row.muted ? 0.55 : 1 }}
                  variants={{
                    hidden: { width: '0%' },
                    show: { width: `${(row.value / domainMax) * width}%` },
                  }}
                  transition={{ duration: 0.6, ease: [0.23, 1, 0.32, 1] }}
                />
                <div
                  className="absolute inset-y-[-3px] w-px"
                  style={{ left: `${(threshold / domainMax) * 100}%`, background: 'var(--color-line)' }}
                />
              </div>
              <span
                className="w-14 shrink-0 text-right font-[family-name:var(--font-mono)] text-sm font-medium"
                style={{ color: 'var(--color-ink)' }}
              >
                {row.value.toFixed(4)}
              </span>
            </div>
          </div>
        ))}
      </motion.div>
      <p className="mt-3 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
        The reference line at {threshold.toFixed(1)}{' '}
        is the project&apos;s published hard-fail threshold for split-half stability. Every row here
        clears it by a wide margin.
      </p>
    </div>
  )
}
