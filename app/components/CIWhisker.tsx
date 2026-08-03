/**
 * A single-mark whisker: a horizontal 90% confidence interval around a point
 * estimate, on a fixed shared scale (domainMin/domainMax) so widths are
 * comparable across every row of the same column.
 *
 * This exists because a bare number invites over-reading a 0.01 difference.
 * The whisker is the thing that shows whether that difference is inside the
 * noise -- most legibly when the interval straddles the zero line.
 */
interface CIWhiskerProps {
  value: number
  lo: number
  hi: number
  domainMin: number
  domainMax: number
  /** CSS color value, e.g. "var(--color-paoe)". Identity color for the metric, not sign. */
  color: string
  /** Full text description for the accessible name and the hover/focus tooltip. */
  label: string
  width?: number
  height?: number
}

export function CIWhisker({
  value,
  lo,
  hi,
  domainMin,
  domainMax,
  color,
  label,
  width = 108,
  height = 22,
}: CIWhiskerProps) {
  const span = domainMax - domainMin || 1
  const scale = (v: number) => Math.min(width, Math.max(0, ((v - domainMin) / span) * width))

  const xLo = scale(lo)
  const xHi = scale(hi)
  const xVal = scale(value)
  const midY = height / 2
  const showZero = domainMin < 0 && domainMax > 0
  const xZero = showZero ? scale(0) : null

  return (
    <span
      className="group/whisker relative inline-flex items-center align-middle"
      tabIndex={0}
      role="img"
      aria-label={label}
    >
      <svg width={width} height={height} className="overflow-visible" aria-hidden="true">
        {xZero !== null && (
          <line
            x1={xZero}
            x2={xZero}
            y1={1}
            y2={height - 1}
            stroke="var(--color-line)"
            strokeWidth={1}
          />
        )}
        <line
          x1={xLo}
          x2={xHi}
          y1={midY}
          y2={midY}
          stroke={color}
          strokeWidth={2}
          strokeLinecap="round"
        />
        <circle cx={xVal} cy={midY} r={5} fill={color} stroke="var(--color-wash)" strokeWidth={2} />
      </svg>
      <span
        role="tooltip"
        /*
         * Right-anchored on phones, centred from `sm` up. Centring a
         * `whitespace-nowrap` tooltip on an element near the viewport edge pushes
         * it past the edge, and html carries `overflow-x: clip` -- so it is not
         * scrolled to, it is cut off and unreachable. The max-width keeps a long
         * interval label inside the viewport whatever the anchor position.
         */
        className="pointer-events-none absolute -top-1 right-0 z-20 max-w-[calc(100vw-2rem)] -translate-y-full rounded border px-2 py-1 text-xs opacity-0 shadow-sm transition-opacity duration-100 group-hover/whisker:opacity-100 group-focus/whisker:opacity-100 sm:left-1/2 sm:right-auto sm:-translate-x-1/2 sm:whitespace-nowrap"
        style={{
          borderColor: 'var(--color-line)',
          background: 'var(--color-wash)',
          color: 'var(--color-ink)',
        }}
      >
        {label}
      </span>
    </span>
  )
}
