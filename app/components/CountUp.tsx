'use client'

import { useEffect, useRef, useState } from 'react'
import { useInView, useReducedMotion, animate } from 'motion/react'
import { formatSigned } from '@/lib/format'

/**
 * A number that counts up to its final value when it scrolls into view.
 *
 * The true value is the DEFAULT, not the animation's end state. This matters
 * more here than it would on a marketing page: an earlier version initialised
 * the display to 0, which meant the exported static HTML shipped `+0.000` as a
 * player's headline actual-minus-expected figure, contradicting the accessible
 * label on the whisker beside it. Crawlers, no-JS readers and anything that
 * scrapes text saw a wrong number. A reveal must enhance a correct default, so:
 *
 *  - SSR / no-JS / reduced-motion render the real value immediately.
 *  - The count-up only arms if the number is OFFSCREEN when the component
 *    mounts. If the reader is already looking at it, resetting to 0 to animate
 *    would flash a wrong figure at them, so it simply stays correct.
 */
export function CountUp({
  value,
  digits,
  signed = false,
  className,
  style,
}: {
  value: number
  digits: number
  signed?: boolean
  className?: string
  style?: React.CSSProperties
}) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true, margin: '-10% 0px' })
  const prefersReducedMotion = useReducedMotion()
  const [display, setDisplay] = useState(value)
  const [armed, setArmed] = useState(false)

  useEffect(() => {
    if (prefersReducedMotion) return
    const el = ref.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const offscreen = rect.top > window.innerHeight || rect.bottom < 0
    if (!offscreen) return
    setDisplay(0)
    setArmed(true)
  }, [prefersReducedMotion])

  useEffect(() => {
    if (!armed || !inView) return
    const controls = animate(0, value, {
      duration: 0.8,
      ease: [0.23, 1, 0.32, 1],
      onUpdate: (v) => setDisplay(v),
    })
    return () => controls.stop()
  }, [armed, inView, value])

  const text = signed ? formatSigned(display, digits) : display.toFixed(digits)
  return (
    <span ref={ref} className={className} style={style}>
      {text}
    </span>
  )
}
