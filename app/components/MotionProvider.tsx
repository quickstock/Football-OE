'use client'

import { MotionConfig } from 'motion/react'

/**
 * `reducedMotion="user"` makes every motion.* component in the tree respect
 * `prefers-reduced-motion` automatically (transforms are stripped, durations
 * collapse) -- one place to satisfy the accessibility requirement instead of
 * a `useReducedMotion()` check in every component that animates.
 */
export function MotionProvider({ children }: { children: React.ReactNode }) {
  return <MotionConfig reducedMotion="user">{children}</MotionConfig>
}
