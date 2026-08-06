/**
 * Formerly a scroll-triggered fade-and-rise. Now a plain wrapper, deliberately.
 *
 * Two reasons, and the second is why this is not just a preference:
 *
 * 1. It was decorative. Every section on the page got the same entrance, which
 *    is the uniform reflex rather than motion that means anything. Removing it
 *    costs the page nothing.
 *
 * 2. It hid content. `initial={{opacity: 0}}` + `whileInView` gates visibility on
 *    a scroll event, and several renderers never fire one: full-page screenshots,
 *    print, and crawlers that execute JS once and read the frame. Measured on the
 *    player page, a full-page capture showed "Component breakdown" and "Per
 *    match" as an empty ~700px void, headings and charts included, while the page
 *    looked perfect to anyone scrolling.
 *
 *    A first attempt at fixing this kept the animation but armed it only when the
 *    element was offscreen at mount. That fixed the static HTML -- zero
 *    `opacity: 0` in the export -- and still failed at runtime, because "offscreen
 *    at mount" describes exactly the elements whose reveal a non-scrolling
 *    renderer will never trigger. The animation hid them a frame after paint and
 *    then waited forever. Half-fixing a visibility gate leaves a visibility gate.
 *
 * The component is kept rather than deleted so the ~10 call sites stay readable
 * as section boundaries, and so nobody reintroduces the animation by reaching for
 * a name that is still in the codebase.
 */
export function Reveal({
  children,
  className,
}: {
  children: React.ReactNode
  /** Accepted and ignored: call sites used it to stagger the old entrance. */
  delay?: number
  className?: string
}) {
  return <div className={className}>{children}</div>
}
