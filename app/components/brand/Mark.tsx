/**
 * The Half-Spaces mark: a pitch divided into its five vertical channels, with
 * the two half-spaces — the channels between full-back and centre-back, the
 * ones the name is about — filled, one per metric. Ochre for progression,
 * indigo for defence. It is the site's thesis as a glyph: the interesting part
 * of the pitch is not the middle and not the wing.
 *
 * Pure presentational SVG; label it at the call site when it stands alone.
 */
export function Mark({ size = 20, className }: { size?: number; className?: string }) {
  const w = size
  const h = size * 0.78
  const ch = w / 5
  return (
    <svg
      width={w}
      height={h}
      viewBox={`0 0 ${w} ${h}`}
      className={className}
      aria-hidden="true"
      focusable="false"
    >
      <rect
        x={0.5}
        y={0.5}
        width={w - 1}
        height={h - 1}
        fill="none"
        stroke="var(--color-ink)"
        strokeWidth={1}
      />
      <rect x={ch} y={0.5} width={ch} height={h - 1} fill="var(--color-paoe)" />
      <rect x={ch * 3} y={0.5} width={ch} height={h - 1} fill="var(--color-daoe)" />
      {[2, 4].map((i) => (
        <line
          key={i}
          x1={ch * i}
          y1={0.5}
          x2={ch * i}
          y2={h - 0.5}
          stroke="var(--color-ink)"
          strokeWidth={0.5}
          opacity={0.35}
        />
      ))}
    </svg>
  )
}
