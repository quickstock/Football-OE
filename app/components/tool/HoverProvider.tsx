'use client'

import { createContext, useContext, useMemo, useState } from 'react'

interface HoverState {
  /** The player currently under the pointer, or pinned by tap/keyboard. */
  id: number | null
  /** True when the id was pinned rather than hovered, so it survives pointer-out. */
  pinned: boolean
  hover: (id: number | null) => void
  togglePin: (id: number) => void
}

const Ctx = createContext<HoverState | null>(null)

/**
 * Cross-chart brushing.
 *
 * The brief's interaction principle: hovering a player anywhere highlights them
 * everywhere on screen. One context carrying one player id, which every chart
 * and every row subscribes to -- no library, and no per-chart wiring.
 *
 * Pinning exists for touch and keyboard. On a phone there is no hover, so a tap
 * pins; a pinned id survives pointer-out so the reader can move to another chart
 * and still see the highlight. Hover never clears a pin, which is what makes
 * "tap a dot, then read the table" work at all.
 */
export function HoverProvider({ children }: { children: React.ReactNode }) {
  const [id, setId] = useState<number | null>(null)
  const [pinned, setPinned] = useState(false)

  const value = useMemo<HoverState>(
    () => ({
      id,
      pinned,
      hover: (next) => {
        // A hover must not fight a pin: while something is pinned, pointer
        // movement is ignored until the pin is released.
        setPinned((isPinned) => {
          if (!isPinned) setId(next)
          return isPinned
        })
      },
      togglePin: (next) => {
        setPinned((wasPinned) => {
          const samePlayer = next === id
          const nowPinned = !(wasPinned && samePlayer)
          setId(nowPinned ? next : null)
          return nowPinned
        })
      },
    }),
    [id, pinned]
  )

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

/**
 * Throws outside a provider rather than returning a no-op. A chart that silently
 * stops highlighting is far harder to notice than a build that fails.
 */
export function useHover(): HoverState {
  const ctx = useContext(Ctx)
  if (!ctx) throw new Error('useHover must be used inside <HoverProvider>.')
  return ctx
}
