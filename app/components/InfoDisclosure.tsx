import { ChevronRight } from 'lucide-react'

/**
 * A plain-language explanation, reachable without hover -- a native
 * <details>/<summary> disclosure rather than a hover-only tooltip. Per the
 * dataviz skill's interaction rules, tooltips must enhance, never gate: a
 * <details> element is keyboard-operable and screen-reader friendly with no
 * extra ARIA wiring, and its content is always in the DOM (not hidden behind
 * `:hover`), so it satisfies "reachable without hover" for free.
 */
export function InfoDisclosure({
  summary,
  children,
}: {
  summary: string
  children: React.ReactNode
}) {
  return (
    <details className="group mt-2 text-sm">
      <summary
        className="inline-flex cursor-pointer select-none items-center gap-1 font-medium underline decoration-dotted underline-offset-4"
        style={{ color: 'var(--color-ink-soft)' }}
      >
        <ChevronRight
          size={12}
          strokeWidth={2}
          className="transition-transform duration-150 ease-out group-open:rotate-90"
        />
        {summary}
      </summary>
      <div className="mt-2 max-w-prose" style={{ color: 'var(--color-ink-soft)' }}>
        {children}
      </div>
    </details>
  )
}
