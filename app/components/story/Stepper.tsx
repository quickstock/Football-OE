'use client'

import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react'

/**
 * A reader-driven step control: the replacement for scroll-driven sequencing.
 *
 * Scroll is a bad verb for "walk me through twelve things". It couples pace to
 * the scrollbar, spends several screen-heights of page on content that fits in
 * one, and gives a reader no way back a step without hunting for the pixel where
 * the previous beat fired. This does the same job in a fixed-height panel:
 * previous/next, one mark per step, arrow keys, and a play control for readers
 * who would rather watch than click.
 *
 * The marks are one composite widget, not N tab stops: a roving `tabIndex` puts a
 * single stop on the active mark and the arrow keys move between them, which is
 * the standard pattern and keeps a twelve-step control from costing a keyboard
 * reader twelve tabs to get past.
 */
export function Stepper({
  count,
  index,
  onChange,
  labelFor,
  ariaLabel,
  playable = true,
  intervalMs = 1100,
}: {
  count: number
  index: number
  onChange: (next: number) => void
  /** Accessible name for step i, e.g. "Action 7 of 12: pass". */
  labelFor: (i: number) => string
  ariaLabel: string
  playable?: boolean
  intervalMs?: number
}) {
  const [playing, setPlaying] = useState(false)

  // `onChange` and `index` are read through a ref so the interval is created once
  // per play rather than torn down and rebuilt on every step, which would make
  // the first tick after each advance shorter than the rest.
  const latest = useRef({ index, onChange, count })
  latest.current = { index, onChange, count }

  useEffect(() => {
    if (!playing) return
    const id = window.setInterval(() => {
      const { index: i, onChange: fire, count: n } = latest.current
      if (i >= n - 1) {
        setPlaying(false) // stop at the end; looping would restart the argument
        return
      }
      fire(i + 1)
    }, intervalMs)
    return () => window.clearInterval(id)
  }, [playing, intervalMs])

  const go = (next: number) => {
    setPlaying(false)
    onChange(Math.max(0, Math.min(count - 1, next)))
  }

  const onKeyDown = (e: React.KeyboardEvent) => {
    const moves: Record<string, number> = {
      ArrowRight: index + 1,
      ArrowDown: index + 1,
      ArrowLeft: index - 1,
      ArrowUp: index - 1,
      Home: 0,
      End: count - 1,
    }
    if (e.key in moves) {
      e.preventDefault()
      go(moves[e.key])
    }
  }

  const btn =
    'flex h-8 w-8 items-center justify-center rounded-md border transition-colors duration-150 hover:text-ink disabled:pointer-events-none disabled:opacity-30'
  const btnStyle = { borderColor: 'var(--color-line)', color: 'var(--color-ink-soft)' }

  const atEnd = index >= count - 1

  return (
    <div className="flex items-center gap-3" role="group" aria-label={ariaLabel} onKeyDown={onKeyDown}>
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => go(index - 1)}
          disabled={index === 0}
          aria-label="Previous action"
          className={btn}
          style={btnStyle}
        >
          <ChevronLeft size={15} strokeWidth={2} />
        </button>
        <button
          type="button"
          onClick={() => go(index + 1)}
          disabled={atEnd}
          aria-label="Next action"
          className={btn}
          style={btnStyle}
        >
          <ChevronRight size={15} strokeWidth={2} />
        </button>
        {playable && (
          <button
            type="button"
            onClick={() => {
              if (playing) return setPlaying(false)
              if (atEnd) onChange(0) // replay from the top rather than doing nothing
              setPlaying(true)
            }}
            aria-label={playing ? 'Pause' : atEnd ? 'Replay the move' : 'Play through the move'}
            className={btn}
            style={btnStyle}
          >
            {playing ? <Pause size={13} strokeWidth={2} /> : <Play size={13} strokeWidth={2} />}
          </button>
        )}
      </div>

      {/* One mark per step. The mark is 3px; the hit target is 24px tall. */}
      <div className="flex flex-1 items-center gap-[3px]">
        {Array.from({ length: count }, (_, i) => (
          <button
            key={i}
            type="button"
            onClick={() => go(i)}
            tabIndex={i === index ? 0 : -1}
            aria-label={labelFor(i)}
            aria-current={i === index ? 'step' : undefined}
            className="group flex h-6 flex-1 items-center"
          >
            {/*
              The current step is taller and darker, not outlined. An outline on a
              3px bar with an offset draws a rounded rectangle around it, which at
              this size reads as a blob rather than a position marker.
            */}
            <span
              className="w-full rounded-full transition-all duration-150 group-focus-visible:ring-2 group-focus-visible:ring-offset-2"
              style={{
                height: i === index ? 7 : 3,
                background:
                  i === index
                    ? 'var(--color-ink)'
                    : i < index
                      ? 'var(--color-paoe)'
                      : 'var(--color-line)',
              }}
            />
          </button>
        ))}
      </div>

      <span className="tnum shrink-0 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
        {index + 1}/{count}
      </span>
    </div>
  )
}
