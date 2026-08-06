'use client'

import { useState } from 'react'

/**
 * The lens switch: Progression / Defence. Modeled on the reference card's lens
 * chips (its season chips don't apply — this corpus is one season).
 *
 * Both panels arrive as SERVER-RENDERED children and the inactive one is
 * `hidden`, not unmounted: stepped/tabbed content on this project must render
 * every panel, because unmounting once cut five-sixths of a chapter's prose
 * out of the static export. Crawlers and no-JS readers get both lenses; a
 * browser reader gets one at a time.
 *
 * Real tablist behaviour (roving tabindex, arrow keys), not just the roles —
 * the findings chapter shipped role="tab" with none of the behaviour once.
 */
export function LensTabs({
  progression,
  defence,
}: {
  progression: React.ReactNode
  defence: React.ReactNode
}) {
  const [lens, setLens] = useState<'paoe' | 'daoe'>('paoe')

  const TABS = [
    { id: 'paoe' as const, label: 'Progression', hue: 'var(--color-paoe)' },
    { id: 'daoe' as const, label: 'Defence', hue: 'var(--color-daoe)' },
  ]

  return (
    <div>
      <div
        role="tablist"
        aria-label="Metric lens"
        className="flex gap-2"
        onKeyDown={(e) => {
          if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return
          e.preventDefault()
          const next = lens === 'paoe' ? 'daoe' : 'paoe'
          setLens(next)
          document.getElementById(`lens-tab-${next}`)?.focus()
        }}
      >
        {TABS.map((t) => {
          const on = lens === t.id
          return (
            <button
              key={t.id}
              id={`lens-tab-${t.id}`}
              role="tab"
              aria-selected={on}
              aria-controls={`lens-panel-${t.id}`}
              tabIndex={on ? 0 : -1}
              onClick={() => setLens(t.id)}
              className="flex items-center gap-2 rounded-md border px-3.5 py-2 text-sm font-medium transition-colors duration-150 hover:bg-[var(--color-wash)]"
              style={{
                borderColor: on ? 'var(--color-ink)' : 'var(--color-line)',
                background: on ? 'var(--color-ink)' : undefined,
                color: on ? 'var(--color-paper)' : 'var(--color-ink-soft)',
              }}
            >
              <span
                aria-hidden
                className="inline-block h-2.5 w-2.5 rounded-[2px]"
                style={{ background: t.hue }}
              />
              {t.label}
            </button>
          )
        })}
      </div>

      <div
        id="lens-panel-paoe"
        role="tabpanel"
        aria-labelledby="lens-tab-paoe"
        hidden={lens !== 'paoe'}
      >
        {progression}
      </div>
      <div
        id="lens-panel-daoe"
        role="tabpanel"
        aria-labelledby="lens-tab-daoe"
        hidden={lens !== 'daoe'}
      >
        {defence}
      </div>
    </div>
  )
}
