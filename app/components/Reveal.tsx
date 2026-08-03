'use client'

import { motion } from 'motion/react'

/**
 * A section enters once, on scroll, translating up slightly while fading in.
 * Purpose: sequence a long narrative page (hero -> distribution -> table) so
 * each section arrives as its own beat, rather than the whole page popping in
 * at once. `viewport={{ once: true }}` means it never re-triggers on scroll
 * back up, and the underlying content is present in the DOM either way (this
 * is a reveal, not a visibility gate).
 */
export function Reveal({
  children,
  delay = 0,
  className,
}: {
  children: React.ReactNode
  delay?: number
  className?: string
}) {
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y: 20 }}
      whileInView={{ opacity: 1, y: 0 }}
      // `amount: 0` (any pixel intersecting, not a visible-area ratio) on purpose:
      // an area-ratio threshold silently never fires for content taller than the
      // viewport (confirmed the hard way -- see app/page.tsx's rankings-table
      // comment), and section length inside a <Reveal> isn't guaranteed to stay
      // short as this component gets reused.
      viewport={{ once: true, amount: 0 }}
      transition={{ duration: 0.5, delay, ease: [0.23, 1, 0.32, 1] }}
    >
      {children}
    </motion.div>
  )
}
