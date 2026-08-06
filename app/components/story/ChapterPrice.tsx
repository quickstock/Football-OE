import { PricePass } from './PricePass'

/**
 * Chapter 1 — the pricing model, playable.
 *
 * This seat used to hold a 344vh scroll-driven build of the xT surface, judged
 * "useless — brings nothing to the reader" and cut. The surface itself stays,
 * because everything on the site is priced by it; it just stopped being a
 * lecture. Two clicks teach what four scroll beats explained.
 */
export function ChapterPrice() {
  return (
    <section
      id="chapter-1"
      className="scroll-mt-16 border-t-2 py-16 sm:py-20"
      style={{ borderColor: 'var(--color-ink)' }}
    >
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <p className="label">01 · The price of ground</p>
        <h2 className="mt-4 max-w-[24ch] text-4xl leading-[1.05] sm:text-5xl">
          Every blade of grass has a price. Go on — price a pass.
        </h2>
        <p
          className="mt-5 max-w-[58ch] text-[17px] leading-relaxed"
          style={{ color: 'var(--color-ink-soft)' }}
        >
          The shading is the probability that a possession starting there becomes a goal, fitted on
          three million real actions. A pass is worth the difference between where it lands and
          where it began. Click twice and see for yourself — everything else on this site follows
          from that one subtraction.
        </p>

        <div className="mt-10">
          <PricePass />
        </div>
      </div>
    </section>
  )
}
