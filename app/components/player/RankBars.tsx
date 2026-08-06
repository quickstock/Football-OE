import { formatPercentile } from '@/lib/format'

/**
 * Where they rank — percentile bars in the reference card's grammar: a
 * recessive track, a filled run to the percentile, the percentile in a pill at
 * the end and the underlying figure on the right.
 *
 * Percentile scoping is load-bearing on this project and each bar SAYS its
 * cohort: PAOE within position group (the model is measurably wrong about
 * wingers, so cross-position comparison is invalid), DAOE within league (the
 * league feature corrects the mean, not the tail). The scope text is part of
 * the component's contract, not a caption someone can drop in a redesign.
 */
export interface RankRow {
  label: string
  scope: string
  percentile: number
  valueText: string
  color: string
  colorText: string
  secondary?: boolean
}

export function RankBars({ rows }: { rows: RankRow[] }) {
  return (
    <div className="space-y-3.5">
      {rows.map((r) => (
        <div key={r.label}>
          <div className="flex items-baseline justify-between gap-3">
            <span
              className="text-[13px]"
              style={{ color: r.secondary ? 'var(--color-ink-faint)' : 'var(--color-ink)' }}
            >
              {r.label} <span style={{ color: 'var(--color-ink-faint)' }}>· {r.scope}</span>
            </span>
            {r.valueText && (
              <span className="tnum shrink-0 text-[13px]" style={{ color: r.colorText }}>
                {r.valueText}
              </span>
            )}
          </div>
          <div className="relative mt-1.5 h-2 rounded-full" style={{ background: 'var(--color-wash)' }}>
            <div
              className="absolute inset-y-0 left-0 rounded-full"
              style={{
                width: `${r.percentile}%`,
                background: r.color,
                opacity: r.secondary ? 0.45 : 0.9,
              }}
            />
            <span
              className="tnum absolute top-1/2 -translate-y-1/2 rounded-full border px-1.5 py-0.5 text-[10px] leading-none"
              style={{
                left: `min(max(${r.percentile}% - 14px, 0px), calc(100% - 34px))`,
                background: 'var(--color-paper)',
                borderColor: 'var(--color-line)',
                color: 'var(--color-ink)',
              }}
            >
              {formatPercentile(r.percentile)}
            </span>
          </div>
        </div>
      ))}
    </div>
  )
}
