'use client'

import { metricColor, metricText, scaleMax } from '@/lib/color'
import type { Metric } from '@/lib/color'
import { formatSigned } from '@/lib/format'

/**
 * The signed metric numeral. The one place vivid colour appears as text, so
 * every figure routes through here and none can drift off the encoding.
 */
export function Delta({
  value,
  metric,
  decimals = 2,
  className = '',
}: {
  value: number
  metric: Metric
  decimals?: number
  className?: string
}) {
  return (
    <span className={`font-mono tnum ${className}`} style={{ color: metricText(value, metric) }}>
      {formatSigned(value, decimals)}
    </span>
  )
}

/**
 * Diverging bar centred on zero. Ported from Basket OE's `DivBar`: the centre
 * line is the expectation baseline, and the bar grows left or right from it, so
 * the sign is a direction rather than a symbol to decode.
 */
export function DeltaBar({
  value,
  metric,
  className = 'w-20',
}: {
  value: number
  metric: Metric
  className?: string
}) {
  const t = Math.min(Math.abs(value), scaleMax(metric)) / scaleMax(metric)
  const fill: React.CSSProperties = {
    background: metricColor(value, metric),
    width: `${(t * 50).toFixed(2)}%`,
  }
  if (value >= 0) fill.left = '50%'
  else fill.right = '50%'

  return (
    <span className={`relative block h-1.5 ${className}`} aria-hidden="true">
      <span className="absolute inset-y-0 left-1/2 w-px bg-line" />
      <span className="absolute top-0 h-full rounded-full" style={fill} />
    </span>
  )
}
