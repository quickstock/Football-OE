/**
 * The metric encoding.
 *
 * Ported from Basket OE's `lib/color.ts`, with one deliberate difference. There,
 * warm/cool is a DIVERGING scale: one pole for above the league rate, one for
 * below, neutral at zero. Here the two hues are CATEGORICAL metric identity —
 * PAOE is always blue, DAOE always orange — because this project publishes two
 * separate layers that are never combined into one score, and a reader must be
 * able to tell which layer a mark belongs to before they read its sign.
 *
 * Sign is still encoded, but within a metric's own hue: intensity rises with
 * distance from zero, so a big positive and a big negative both read as "far
 * from baseline" in the layer's colour, and position against a labelled zero
 * carries the direction.
 */

export type Metric = 'paoe' | 'daoe'

/** Where each metric's scale saturates, in its own per-90 units. */
const SCALE: Record<Metric, number> = { paoe: 0.25, daoe: 10 }

/*
 * The Half-Spaces poles: exactly the validated series hexes, converted to OKLCH
 * (standard OKLab math, computed not eyeballed):
 *   paoe  #ca8a04 -> oklch(0.681 0.142  75.8)
 *   daoe  #4338ca -> oklch(0.457 0.215 277.0)
 * Change these ONLY together with globals.css, and re-run the palette
 * validator on the hex pair first.
 */
const POLE: Record<Metric, { l: number; c: number; h: number }> = {
  paoe: { l: 0.681, c: 0.142, h: 75.8 },
  daoe: { l: 0.457, c: 0.215, h: 277 },
}

const NEUTRAL_L = 0.72

const clamp01 = (t: number) => Math.max(0, Math.min(1, t))

export const scaleMax = (m: Metric) => SCALE[m]

/** Solid fill for marks, bars and chips. Intensity tracks distance from zero. */
export function metricColor(value: number, m: Metric): string {
  const t = clamp01(Math.abs(value) / SCALE[m])
  const p = POLE[m]
  const l = NEUTRAL_L + (p.l - NEUTRAL_L) * t
  const c = 0.008 + (p.c - 0.008) * t
  return `oklch(${l.toFixed(3)} ${c.toFixed(3)} ${p.h})`
}

/** Light tint for row washes and area fills. */
export function metricTint(value: number, m: Metric, maxAlpha = 0.16): string {
  const t = clamp01(Math.abs(value) / SCALE[m])
  const p = POLE[m]
  return `oklch(${p.l} ${p.c} ${p.h} / ${(t * maxAlpha).toFixed(3)})`
}

/**
 * Dark enough for body-size text on paper (WCAG AA). Text must never use
 * `metricColor` directly — at low intensity it lands near L 0.72, which does
 * not clear 4.5:1 on the paper ground.
 */
export function metricText(value: number, m: Metric): string {
  // Clamp to the text-safe lightness: the ochre pole at L 0.681 is 2.60:1 on
  // this paper. L 0.518 is the measured lightness of --paoe-text (#8a5f03,
  // 5.01:1); the indigo pole is already below the clamp and passes at 7.01:1.
  const p = POLE[m]
  const l = Math.min(p.l, 0.518)
  return `oklch(${l} ${p.c} ${p.h})`
}
