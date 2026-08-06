'use client'

import { useEffect, useState } from 'react'
import Link from 'next/link'
import { Search } from 'lucide-react'
import { CommandK } from './CommandK'
import { Mark } from './brand/Mark'
import { meta } from '@/lib/data'

function shortSeason(season: string): string {
  const m = season.match(/^(\d{4})\/(\d{4})$/)
  return m ? `${m[1]}/${m[2].slice(2)}` : season
}

/**
 * Thin chrome with the search entry point at the top, after Basket OE's Nav.
 *
 * The shortcut is bound here rather than inside CommandK so it works from any
 * page without the dialog being mounted-but-hidden everywhere. Both Cmd (macOS)
 * and Ctrl (Windows/Linux) are handled, and the visible button is what makes the
 * search reachable on touch, where there is no shortcut at all.
 */
export function SiteHeader() {
  const [searchOpen, setSearchOpen] = useState(false)
  const { competitions, season } = meta.corpus
  const ordered = ['Premier League', 'La Liga'].filter((c) => competitions.includes(c))

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearchOpen((v) => !v)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <>
      <header className="sticky top-0 z-40 border-b border-line bg-paper/85 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-6xl items-center gap-4 px-5 sm:px-8">
          <Link href="/" className="flex shrink-0 items-center gap-2.5">
            <Mark size={22} />
            <span
              className="font-display text-[15px] font-bold text-ink"
              style={{ fontVariationSettings: "'wdth' 118", letterSpacing: '-0.01em' }}
            >
              Half-Spaces
            </span>
          </Link>

          <span className="tnum hidden shrink-0 rounded-full border border-line px-2.5 py-1 font-mono text-[10.5px] text-ink-faint md:inline-block">
            {ordered.join(' + ')} · {shortSeason(season)}
          </span>

          <div className="ml-auto flex items-center gap-4">
            <button
              type="button"
              onClick={() => setSearchOpen(true)}
              className="flex items-center gap-2 rounded-md border border-line px-2.5 py-1.5 text-ink-faint transition-colors duration-150 hover:text-ink"
              aria-label="Find a player"
            >
              <Search size={13} strokeWidth={2} />
              <span className="hidden text-[13px] sm:inline">Search</span>
              <kbd className="tnum hidden font-mono text-[10px] text-ink-faint sm:inline">⌘K</kbd>
            </button>
            <nav className="flex items-center gap-4 text-sm text-ink-soft">
              <Link href="/rankings" className="transition-colors duration-150 hover:text-ink">
                Rankings
              </Link>
              <Link href="/methodology" className="transition-colors duration-150 hover:text-ink">
                Methodology
              </Link>
            </nav>
          </div>
        </div>
      </header>

      <CommandK open={searchOpen} onClose={() => setSearchOpen(false)} />
    </>
  )
}
