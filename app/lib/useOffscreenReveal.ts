'use client'

import { useEffect, useState, type RefObject } from 'react'
import { useInView, useReducedMotion } from 'motion/react'

/**
 * Arms a reveal animation ONLY when it cannot lie about a real number.
 *
 * This project has now shipped the same data-integrity bug twice. `CountUp` once
 * initialised its display to 0, so the exported static HTML carried `+0.000` as a
 * player's headline figure. It was fixed there and the rule written down -- and
 * then `ChapterGap` reintroduced it in SVG: its filled "actual" dot animated from
 * the expected position via `whileInView`, so every row of the exported page had
 * the two dots on top of each other. Measured on the built `out/index.html`: all
 * eight rows shipped `gap drawn = 0.00px`, and eight of ten connector lines were
 * zero-length, on the one chapter whose entire argument is that the gap is the
 * number.
 *
 * A component-local fix got fixed once and regressed once. So the rule is a hook:
 *
 *  - `armed` is false on the server, under reduced motion, and whenever the
 *    element is already on screen at mount. In every one of those cases the
 *    caller must render the TRUE value, and the animation simply does not exist.
 *  - `play` turns true only after an armed element scrolls into view.
 *
 * Callers therefore default to the real value and treat motion as the exception,
 * which is the only ordering where a first paint, a crawler and a no-JS reader
 * all see the same figure the chart is about.
 */
export function useOffscreenReveal(ref: RefObject<Element | null>) {
  const inView = useInView(ref, { once: true, margin: '-10% 0px' })
  const prefersReducedMotion = useReducedMotion()
  const [armed, setArmed] = useState(false)

  useEffect(() => {
    if (prefersReducedMotion) return
    const el = ref.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const offscreen = rect.top > window.innerHeight || rect.bottom < 0
    if (offscreen) setArmed(true)
  }, [prefersReducedMotion, ref])

  return { armed, play: armed && inView }
}
