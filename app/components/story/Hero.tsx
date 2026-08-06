import Link from 'next/link'
import { GapComb } from './GapComb'
import { meta, rankings } from '@/lib/data'

/**
 * The Half-Spaces masthead.
 *
 * No pitch-diagram wallpaper (rejected), no parallax, no reveal animation
 * (twice-shipped hazard). The first screen is the wordmark, one thesis
 * sentence, and the Gap Comb — all 679 published players drawn as hairlines
 * from expectation to reality. The site's whole argument is on screen before
 * anyone scrolls, and it is fully rendered in the static HTML.
 */
export function Hero() {
  const season = meta.corpus.season.replace(/^(\d{4})\/\d{2}(\d{2})$/, '$1/$2')
  const ordered = ['Premier League', 'La Liga'].filter((c) =>
    meta.corpus.competitions.includes(c)
  )

  return (
    <section className="border-b" style={{ borderColor: 'var(--color-line)' }}>
      <div className="mx-auto grid max-w-7xl grid-cols-1 gap-x-14 gap-y-10 px-5 pb-14 pt-14 sm:px-8 sm:pt-20 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] lg:items-center">
        <div>
          <p className="label">
            {ordered.join(' + ')} · {season} · StatsBomb open data
          </p>

          <h1 className="display-xl mt-8 text-[clamp(3.2rem,9.5vw,7rem)]">
            Half-
            <br />
            Spaces
          </h1>

          <p
            className="mt-8 max-w-[40ch] text-xl leading-[1.55] sm:text-[22px]"
            style={{ color: 'var(--color-ink-soft)' }}
          >
            Football counts what players do. We price what they were already likely to do, and
            publish the difference for <span className="tnum">{rankings.length}</span> players, with
            the uncertainty attached.
          </p>

          <div className="mt-10 flex flex-wrap items-center gap-x-7 gap-y-4">
            <Link
              href="#chapter-1"
              className="rounded-md px-6 py-3 text-sm font-medium transition-transform duration-150 ease-out hover:-translate-y-px active:scale-[0.98]"
              style={{ background: 'var(--color-ink)', color: 'var(--color-paper)' }}
            >
              Read the argument
            </Link>
            <Link
              href="/rankings"
              className="text-sm underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
              style={{ color: 'var(--color-ink-soft)' }}
            >
              Straight to the table
            </Link>
          </div>
        </div>

        {/* The comb. Taller than the text column on purpose: it is the image. */}
        <GapComb heightClass="h-[380px] sm:h-[440px] lg:h-[540px]" />
      </div>
    </section>
  )
}
