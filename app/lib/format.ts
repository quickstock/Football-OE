/** Formatting helpers shared by the rankings table and (later) the player page. */

/** Signed, fixed-precision number: "+0.022", "-9.07". */
export function formatSigned(value: number, digits: number): string {
  const fixed = value.toFixed(digits)
  return value >= 0 ? `+${fixed}` : fixed
}

/** "63rd", "7th", "11th", "1st" -- English ordinal suffix for a whole number. */
export function formatOrdinal(n: number): string {
  const mod100 = n % 100
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`
  switch (n % 10) {
    case 1:
      return `${n}st`
    case 2:
      return `${n}nd`
    case 3:
      return `${n}rd`
    default:
      return `${n}th`
  }
}

/**
 * Percentiles FLOOR, they do not round.
 *
 * A percentile is "better than n% of the group", so 99.702 is the 99th, not the
 * 100th. Rounding hands out a top spot nobody holds: Kanté sits at 99.702 among
 * Premier League central midfielders and printed as "100th" -- read as best in
 * the league, while he is 4th of 86. Two players in this dataset round up
 * falsely; only a genuine 100.0 (the top of its own group) prints 100th.
 */
export function formatPercentile(value: number): string {
  return formatOrdinal(Math.floor(value))
}

/** "48%" -- a share, rounded to a whole percent. Input is already 0-100, not 0-1. */
export function formatShare(value: number): string {
  return `${Math.round(value)}%`
}

const POSITION_GROUP_LABELS: Record<string, string> = {
  GK: 'goalkeeper',
  CB: 'centre-back',
  FB: 'full-back',
  CM: 'central midfielder',
  W: 'winger',
  CF: 'centre-forward',
}

/** "CM" -> "central midfielder". Falls back to the raw code for anything unmapped. */
export function positionGroupLabel(code: string): string {
  return POSITION_GROUP_LABELS[code] ?? code
}
