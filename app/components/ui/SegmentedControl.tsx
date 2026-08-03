'use client'

interface Option {
  value: string
  label: string
  /** Compact label below the sm breakpoint (e.g. "'15-16"). */
  shortLabel?: string
}

/**
 * Ported from Basket OE. The degrade-to-select branch is what makes it work as
 * the season selector this project now needs: with a dozen seasons the chip row
 * stops scaling and would wrap into two lines on a phone, so past seven options
 * it becomes a native select with the same API. That is exactly the case the
 * brief flagged as needing a design decision, and the reference already had the
 * right answer.
 */
export function SegmentedControl({
  options,
  value,
  onChange,
  ariaLabel,
  className = '',
}: {
  options: Option[]
  value: string
  onChange: (value: string) => void
  ariaLabel: string
  className?: string
}) {
  if (options.length > 7) {
    return (
      <select
        aria-label={ariaLabel}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`rounded-md border border-line bg-paper px-3 py-1.5 font-display text-[13px] font-medium text-ink ${className}`}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    )
  }

  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className={`inline-flex overflow-hidden rounded-md border border-line ${className}`}
    >
      {options.map((o) => {
        const on = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            onClick={() => onChange(o.value)}
            aria-pressed={on}
            className={`px-3 py-1.5 font-display text-[13px] font-medium transition-colors duration-150 ${
              on ? 'bg-ink text-paper' : 'text-ink-soft hover:text-ink'
            }`}
          >
            {o.shortLabel ? (
              <>
                <span className="sm:hidden">{o.shortLabel}</span>
                <span className="hidden sm:inline">{o.label}</span>
              </>
            ) : (
              o.label
            )}
          </button>
        )
      })}
    </div>
  )
}
