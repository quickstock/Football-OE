'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import { rankings } from '@/lib/data'
import { Delta } from './ui/Delta'
import { positionGroupLabel } from '@/lib/format'
import type { RankingRow } from '@/lib/types'

/** Accent-folded, lowercased, for forgiving name matching. */
function searchKey(s: string): string {
  return s.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '')
}

/**
 * Global player search, ported from Basket OE's CommandK.
 *
 * Cmd+K (or Ctrl+K on Windows/Linux) opens it; the header button opens it too,
 * which is what makes it reachable on touch where there is no keyboard shortcut.
 * Arrow keys move, Enter navigates, Escape closes.
 *
 * Accent-folded matching matters here specifically: this cohort is full of names
 * like Özil, Kanté and Fàbregas, and a reader typing "ozil" or "kante" on an
 * English keyboard must find them.
 */
export function CommandK({ open, onClose }: { open: boolean; onClose: () => void }) {
  const router = useRouter()
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)

  const results = useMemo(() => {
    const q = searchKey(query.trim())
    if (q.length < 2) return []
    return rankings
      .filter((r) => searchKey(r.player_name).includes(q))
      .sort((a, b) => b.minutes - a.minutes)
      .slice(0, 10)
  }, [query])

  useEffect(() => {
    if (!open) return
    setQuery('')
    setActive(0)
    requestAnimationFrame(() => inputRef.current?.focus())
  }, [open])

  useEffect(() => setActive(0), [results.length])

  if (!open) return null

  const go = (r: RankingRow) => {
    onClose()
    router.push(`/player/${r.player_id}`)
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-ink/20 px-4 pt-[12vh] backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-label="Find a player"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md overflow-hidden rounded-lg border border-line bg-paper shadow-lg"
        onClick={(e) => e.stopPropagation()}
      >
        <input
          ref={inputRef}
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') onClose()
            if (e.key === 'ArrowDown') {
              e.preventDefault()
              setActive((a) => Math.min(a + 1, results.length - 1))
            }
            if (e.key === 'ArrowUp') {
              e.preventDefault()
              setActive((a) => Math.max(a - 1, 0))
            }
            if (e.key === 'Enter' && results[active]) go(results[active])
          }}
          placeholder="Find a player…"
          aria-label="Find a player"
          className="w-full border-b border-line bg-paper px-4 py-3.5 font-display text-[15px] text-ink placeholder:text-ink-faint focus:outline-none"
        />

        {results.length > 0 && (
          <ul className="max-h-80 overflow-y-auto py-1">
            {results.map((r, i) => (
              <li key={r.player_id}>
                <button
                  type="button"
                  onClick={() => go(r)}
                  onPointerEnter={() => setActive(i)}
                  className={`flex w-full items-baseline justify-between gap-3 px-4 py-2.5 text-left transition-colors duration-100 ${
                    i === active ? 'bg-wash' : ''
                  }`}
                >
                  <span className="min-w-0">
                    <span className="block truncate font-display text-[15px] font-semibold text-ink">
                      {r.player_name}
                    </span>
                    <span className="block truncate text-xs text-ink-soft">
                      {r.team_name} · {positionGroupLabel(r.position_group)} ·{' '}
                      {r.minutes.toLocaleString()} min
                    </span>
                  </span>
                  <Delta value={r.paoe_per90} metric="paoe" decimals={3} className="text-base" />
                </button>
              </li>
            ))}
          </ul>
        )}

        {query.trim().length >= 2 && results.length === 0 && (
          <p className="px-4 py-6 text-center text-sm text-ink-faint">No qualified player matches.</p>
        )}
      </div>
    </div>
  )
}
