import { formatPercentile } from '@/lib/format'

/**
 * "A single ratio against a limit" -> a meter (dataviz skill, choosing-a-form.md):
 * the fill carries the value, the unfilled track is the SAME hue at low opacity
 * (a lighter step of the same ramp) rather than a separate gray, so identity
 * still reads from the fill alone. A 50th-percentile reference tick gives the
 * fill a fixed point of comparison (the middle of the cohort) rather than only
 * a bare bar with no scale memory.
 */
export function PercentileMeter({
  percentile,
  color,
  contextLabel,
}: {
  percentile: number
  /** CSS color value, e.g. "var(--color-paoe)". Identity color for the metric. */
  color: string
  /** e.g. "within position group (W)" or "within league (Premier League)". */
  contextLabel: string
}) {
  const pct = Math.min(100, Math.max(0, percentile))
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline gap-2">
        <span
          className="font-[family-name:var(--font-mono)] text-lg font-semibold tabular-nums"
          style={{ color: 'var(--color-ink)' }}
        >
          {formatPercentile(pct)}
        </span>
        <span className="text-sm" style={{ color: 'var(--color-ink-soft)' }}>
          percentile {contextLabel}
        </span>
      </div>
      <div
        className="relative h-2.5 w-full max-w-xs overflow-visible rounded-full"
        role="img"
        aria-label={`${formatPercentile(pct)} percentile ${contextLabel}`}
      >
        {/* Track: the same hue at low opacity, so the fill's identity carries through. */}
        <div className="absolute inset-0 rounded-full" style={{ background: color, opacity: 0.16 }} />
        {/* Fill: full-strength hue up to the percentile. */}
        <div
          className="absolute inset-y-0 left-0 rounded-full"
          style={{ width: `${pct}%`, background: color }}
        />
        {/* 50th-percentile reference tick. */}
        <div
          className="absolute inset-y-0"
          style={{ left: '50%', width: 1, background: 'var(--color-wash)', opacity: 0.9 }}
        />
      </div>
    </div>
  )
}
