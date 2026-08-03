'use client'

import { CIWhisker } from './CIWhisker'
import { PercentileMeter } from './PercentileMeter'
import { InfoDisclosure } from './InfoDisclosure'
import { CountUp } from './CountUp'
import { formatSigned, formatPercentile } from '@/lib/format'

/**
 * The core of the player page: actual vs expected, both layers, with the
 * interval -- never just the residual. Two small single-axis panels stacked
 * in one card (never a shared/dual axis, per the dataviz skill's hardest
 * rule): a level comparison (Expected vs Actual, one hue, two opacities --
 * the "before/after" recipe for a single hue) and, below it, the gap itself
 * (Actual - Expected) with its 90% interval on the existing CIWhisker.
 */
export function ActualExpectedPanel({
  title,
  icon,
  subtitle,
  unitSuffix,
  actualPer90,
  expectedPer90,
  actualTotal,
  expectedTotal,
  valueDigits,
  ciLowerPer90,
  ciUpperPer90,
  color,
  percentile,
  percentileContext,
  secondaryPercentile,
  secondaryPercentileLabel,
  whatExpectedConditionsOn,
  caveat,
}: {
  /**
   * Plain text, and the `icon` below is passed separately on purpose. Handing
   * this component a ready-made <span>{icon}{text}</span> instead makes React
   * treat the two children as a dynamic array and log a spurious missing-`key`
   * warning against this file. Composing them here keeps it static JSX.
   */
  title: string
  icon?: React.ReactNode
  subtitle: string
  unitSuffix: string
  actualPer90: number
  expectedPer90: number
  actualTotal: number
  expectedTotal: number
  valueDigits: number
  ciLowerPer90: number
  ciUpperPer90: number
  color: string
  percentile: number
  percentileContext: string
  secondaryPercentile: number
  secondaryPercentileLabel: string
  whatExpectedConditionsOn: React.ReactNode
  caveat?: React.ReactNode
}) {
  const valuePer90 = actualPer90 - expectedPer90

  // Level bars: independent of the whisker's scale -- these two numbers only.
  const levelMin = Math.min(0, actualPer90, expectedPer90)
  const levelMax = Math.max(actualPer90, expectedPer90) || 1
  const levelSpan = levelMax - levelMin || 1
  const levelPct = (v: number) => `${Math.min(100, Math.max(0, ((v - levelMin) / levelSpan) * 100))}%`
  const zeroPct = levelPct(0)

  // Whisker scale: pad around the CI so the mark never touches the edge.
  const whiskerSpan = Math.max(Math.abs(ciLowerPer90), Math.abs(ciUpperPer90), Math.abs(valuePer90)) * 1.3 || 1

  function Bar({ label, value, opacity }: { label: string; value: number; opacity: number }) {
    const barLeft = value >= 0 ? zeroPct : levelPct(value)
    const barWidth = `${Math.abs(parseFloat(levelPct(value)) - parseFloat(zeroPct))}%`
    return (
      <div className="flex items-center gap-3">
        <span className="w-20 shrink-0 text-xs" style={{ color: 'var(--color-ink-soft)' }}>
          {label}
        </span>
        <div className="relative h-3.5 flex-1" aria-hidden="true">
          <div
            className="absolute inset-y-0 rounded-r-sm"
            style={{ left: barLeft, width: barWidth, background: color, opacity }}
          />
        </div>
        <span
          className="w-16 shrink-0 text-right font-[family-name:var(--font-mono)] text-xs tabular-nums"
          style={{ color: 'var(--color-ink)' }}
        >
          {value.toFixed(valueDigits)}
        </span>
      </div>
    )
  }

  return (
    <section
      className="rounded-xl border p-4"
      style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
    >
      {/* `items-start` with a nudge, not `items-center`: the title wraps to two
          lines on a phone, and centring floats the icon into the gap between
          them instead of sitting against the first line. */}
      <h3 className="flex items-start gap-2 text-lg font-semibold" style={{ color: 'var(--color-ink)' }}>
        <span className="mt-[0.2em] shrink-0">{icon}</span>
        {title}
      </h3>
      {/* min-height keeps the two panels' bars and headline figures on the same
          baseline when one subtitle wraps to two lines and the other does not. */}
      <p className="mt-1 min-h-[2.75rem] text-sm" style={{ color: 'var(--color-ink-soft)' }}>
        {subtitle}
      </p>

      <div className="mt-4 space-y-1.5">
        <Bar label="Expected" value={expectedPer90} opacity={0.45} />
        <Bar label="Actual" value={actualPer90} opacity={1} />
      </div>
      <p className="mt-1 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
        {unitSuffix} &middot; season total {actualTotal.toFixed(valueDigits)} actual vs{' '}
        {expectedTotal.toFixed(valueDigits)} expected
      </p>

      <div className="mt-5 flex items-center gap-3">
        <CountUp
          value={valuePer90}
          digits={valueDigits}
          signed
          className="font-[family-name:var(--font-mono)] text-2xl font-semibold tabular-nums"
          style={{ color: 'var(--color-ink)' }}
        />
        <CIWhisker
          value={valuePer90}
          lo={ciLowerPer90}
          hi={ciUpperPer90}
          domainMin={-whiskerSpan}
          domainMax={whiskerSpan}
          color={color}
          label={`Actual minus expected, ${unitSuffix}: ${formatSigned(valuePer90, valueDigits)}, 90% interval ${formatSigned(
            ciLowerPer90,
            valueDigits
          )} to ${formatSigned(ciUpperPer90, valueDigits)}`}
          width={140}
        />
      </div>
      <p className="text-xs" style={{ color: 'var(--color-ink-faint)' }}>
        actual − expected, {unitSuffix}, with the 90% interval
      </p>

      <div className="mt-4">
        <PercentileMeter percentile={percentile} color={color} contextLabel={percentileContext} />
        <p className="mt-1 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
          {secondaryPercentileLabel}: {formatPercentile(secondaryPercentile)} percentile (secondary)
        </p>
      </div>

      {caveat}

      <InfoDisclosure summary="What does &quot;expected&quot; condition on?">
        {whatExpectedConditionsOn}
      </InfoDisclosure>
    </section>
  )
}
