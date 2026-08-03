import { formatShare } from '@/lib/format'

export interface BreakdownRow {
  label: string
  count: number
  /** Short description shown under the label -- what this count actually measures. */
  description?: string
  /** Extra muted annotation under the label, e.g. a subset breakdown. */
  annotation?: string
}

/**
 * A row-per-category breakdown table, deliberately NOT a shared-scale bar
 * chart. Defensive event counts span nearly two orders of magnitude
 * (pressures dominate at roughly half of all defensive events; interceptions
 * and dribbled-past sit far below), so one bar axis across categories would
 * make the small ones vanish (dataviz anti-pattern: forcing unrelated
 * magnitudes onto one scale). A table has no such scale to distort, and when
 * `showShare` is set, each row's inline meter is scaled to its OWN bounded
 * 0-100% share of the group total -- not to the other rows' raw counts -- so
 * a 3% share still reads honestly as a small share, not as "vanishing" next
 * to an unrelated unit.
 */
export function ComponentBreakdown({
  title,
  color,
  rows,
  showShare = false,
  footnote,
}: {
  title: string
  color: string
  rows: BreakdownRow[]
  showShare?: boolean
  footnote?: React.ReactNode
}) {
  const total = rows.reduce((sum, r) => sum + r.count, 0)

  return (
    <div>
      <h4 className="text-sm font-semibold" style={{ color: 'var(--color-ink)' }}>
        {title}
      </h4>
      <table className="mt-2 w-full border-collapse text-sm">
        <tbody>
          {rows.map((row) => {
            const share = total > 0 ? (row.count / total) * 100 : 0
            return (
              <tr key={row.label} className="border-b" style={{ borderColor: 'var(--color-line-soft)' }}>
                <td className="py-1.5 pr-3 align-top">
                  <div style={{ color: 'var(--color-ink)' }}>{row.label}</div>
                  {row.description && (
                    <div className="text-xs" style={{ color: 'var(--color-ink-faint)' }}>
                      {row.description}
                    </div>
                  )}
                  {row.annotation && (
                    <div className="text-xs" style={{ color: 'var(--color-ink-faint)' }}>
                      {row.annotation}
                    </div>
                  )}
                </td>
                <td className="w-16 py-1.5 text-right align-top tabular-nums" style={{ color: 'var(--color-ink)' }}>
                  {row.count.toLocaleString()}
                </td>
                {showShare && (
                  <td className="w-32 py-1.5 pl-3 align-top">
                    <div className="flex items-center gap-2">
                      <div className="relative h-2 flex-1 rounded-full" aria-hidden="true">
                        <div className="absolute inset-0 rounded-full" style={{ background: color, opacity: 0.16 }} />
                        <div
                          className="absolute inset-y-0 left-0 rounded-full"
                          style={{ width: `${share}%`, background: color }}
                        />
                      </div>
                      <span className="w-9 shrink-0 text-right text-xs tabular-nums" style={{ color: 'var(--color-ink-soft)' }}>
                        {formatShare(share)}
                      </span>
                    </div>
                  </td>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
      {footnote && (
        <p className="mt-2 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
          {footnote}
        </p>
      )}
    </div>
  )
}
