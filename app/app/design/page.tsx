import type { Metadata } from 'next'
import { PitchGrid, GridRule } from '@/components/PitchGrid'
import { xtGrid } from '@/lib/data'

export const metadata: Metadata = {
  title: 'Design system · Half-Spaces',
  description: 'Tokens, type scale and the pitch-grid motif. Internal reference.',
}

/**
 * Build-order step 2, made lookable.
 *
 * This page exists so the design system can be reacted to before anything is
 * built on top of it. It is a real page rendering the real tokens and the real
 * fitted grid -- not a description of them, and not a screenshot that can drift
 * from the code. It stays in the repo as the reference for what the system is.
 */

function Swatch({ token, hex, note, ratio }: { token: string; hex: string; note: string; ratio?: string }) {
  return (
    <div>
      <div
        className="h-16 w-full rounded"
        style={{ background: `var(${token})`, border: '1px solid var(--color-line)' }}
      />
      <p className="tnum mt-2 text-[11px]" style={{ color: 'var(--color-ink)' }}>
        {token}
      </p>
      <p className="tnum text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
        {hex}
        {ratio ? ` · ${ratio}` : ''}
      </p>
      <p className="mt-1 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
        {note}
      </p>
    </div>
  )
}

function Row({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-16">
      <GridRule />
      <h2 className="mt-6 text-2xl" style={{ color: 'var(--color-ink)' }}>
        {title}
      </h2>
      <div className="mt-6">{children}</div>
    </section>
  )
}

export default function DesignPage() {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-28 pt-14 sm:px-8">
      <p className="label">Internal reference · build-order step 2</p>
      <h1 className="display-xl mt-5 text-[clamp(2.5rem,8vw,5rem)]">Design system</h1>
      <p className="mt-5 max-w-[62ch] text-[17px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
        Prestige-light on vanilla. Every colour below is measured, every family is free, and the
        pitch grid is the same 16 &times; 12 geometry the expected-threat surface is fitted on.
      </p>

      <Row title="Ground and ink">
        <div className="grid grid-cols-2 gap-5 sm:grid-cols-4">
          <Swatch token="--paper" hex="#f6f3e9" note="Page ground. Warm vanilla, L 0.964." />
          <Swatch token="--surface" hex="#faf8f2" note="Lifted card and chart plate." />
          <Swatch token="--surface-sunk" hex="#efe9da" note="Inset, slider track, grid ghost." />
          <Swatch token="--rule" hex="#ded7c5" note="Hairline. Sections, table rows." />
        </div>
        <div className="mt-6 grid grid-cols-2 gap-5 sm:grid-cols-4">
          <Swatch token="--ink" hex="#1c1a17" ratio="15.64:1" note="Headlines, figures." />
          <Swatch token="--ink-2" hex="#4a463d" ratio="8.46:1" note="Body prose." />
          <Swatch token="--ink-3" hex="#6b665a" ratio="5.15:1" note="Captions, axes. Still AA body." />
          <Swatch token="--baseline" hex="#c9c1ac" note="Chart baselines, pitch markings." />
        </div>
        <p className="mt-5 max-w-[70ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          Beige is the most over-used ground in this space, so the usual companions are absent on
          purpose: there is no brass, clay or oxblood anywhere in the system. Warmth lives in the
          paper. The only saturated colours on the site are the two data hues, and they carry
          information.
        </p>
      </Row>

      <Row title="Data hues">
        <div className="grid grid-cols-2 gap-5 sm:grid-cols-4">
          <Swatch token="--paoe" hex="#2a78d6" ratio="3.98:1" note="Progression. Identity, never sign." />
          <Swatch token="--daoe" hex="#e6602c" ratio="3.11:1" note="Defensive volume. Identity." />
        </div>
        <p className="mt-5 max-w-[70ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          Carried over unchanged and re-validated against both the vanilla ground and the lifted
          plate: 5/5 on the colourblind checker, worst adjacent separation &Delta;E 25.1 protan and
          33.1 tritan. Both clear 3:1 against the ground, so they are legal as marks; neither is used
          for small text. Changing either means re-running that checker.
        </p>
      </Row>

      <Row title="Type scale">
        <div className="space-y-8">
          <div>
            <p className="label">display-xl · Archivo 800 · wdth 78</p>
            <p className="display-xl mt-3 text-[clamp(2.5rem,8vw,5rem)]">Over Expected</p>
          </div>
          <div>
            <p className="label">h1 · Archivo 700 · wdth 86</p>
            <h1 className="mt-3 text-5xl">A pass is not a tally</h1>
          </div>
          <div>
            <p className="label">h2 · Archivo 700 · wdth 86</p>
            <h2 className="mt-3 text-3xl">Where value actually gets created</h2>
          </div>
          <div>
            <p className="label">body · Inter · 17px / 1.65</p>
            <p className="mt-3 max-w-[62ch] text-[17px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
              One player receives in his own half and finds a teammate in the right channel, well
              inside the final third. Conventional counting has a single verdict available here: one
              progressive pass.
            </p>
          </div>
          <div>
            <p className="label">data · JetBrains Mono · tabular</p>
            <p className="tnum mt-3 text-2xl" style={{ color: 'var(--color-paoe-text)' }}>
              +0.375 &nbsp; &minus;10.13 &nbsp; 3,106,541
            </p>
          </div>
        </div>
        <p className="mt-8 max-w-[70ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          Archivo variable, free under the SIL Open Font License. The width axis is what earns it
          the display slot: narrowing to <span className="tnum">wdth 78</span> gives the condensed
          poster cut that normally costs money, from the same file that sets expanded text. No
          licensed face is required anywhere on this site.
        </p>
      </Row>

      <Row title="The pitch grid, as identity">
        <p className="mb-6 max-w-[70ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          Every use below is the same {xtGrid.w} &times; {xtGrid.l} geometry the surface is fitted on,
          drawn by one component. The decorative uses are the analytical object at low opacity, not a
          pattern that resembles it.
        </p>

        <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
          <figure className="m-0">
            <div className="rounded-xl border p-4" style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}>
              <PitchGrid variant="surface" markings className="w-full" />
            </div>
            <figcaption className="mt-3 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
              variant=&quot;surface&quot; — the fitted value grid, {xtGrid.n_actions.toLocaleString()}{' '}
              actions. The hero moment.
            </figcaption>
          </figure>

          <figure className="m-0">
            <div className="rounded-xl border p-4" style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}>
              <PitchGrid variant="ghost" markings className="w-full" />
            </div>
            <figcaption className="mt-3 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
              variant=&quot;ghost&quot; — the empty grid, for backdrops and empty states.
            </figcaption>
          </figure>
        </div>

        <div className="mt-10">
          <p className="label mb-3">GridRule — section divider</p>
          <GridRule />
          <p className="mt-3 text-xs" style={{ color: 'var(--color-ink-faint)' }}>
            One lane of the same surface, used instead of a plain hairline so the motif recurs
            structurally.
          </p>
        </div>
      </Row>

      <Row title="Surfaces and controls">
        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            className="rounded-md px-5 py-2.5 text-sm font-medium transition-transform duration-150 ease-out hover:-translate-y-px active:scale-[0.98]"
            style={{ background: 'var(--color-ink)', color: 'var(--color-paper)' }}
          >
            Primary action
          </button>
          <button
            type="button"
            className="rounded-md border px-5 py-2.5 text-sm font-medium transition-colors duration-150"
            style={{ borderColor: 'var(--color-line)', color: 'var(--color-ink)' }}
          >
            Secondary
          </button>
          <a href="#" className="text-sm underline underline-offset-4" style={{ color: 'var(--color-paoe-text)' }}>
            A link
          </a>
        </div>
        <p className="mt-5 max-w-[70ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          The primary action is ink on vanilla, not a coloured button: on a warm ground a saturated
          CTA competes with the data for attention, and the quieter move is the more expensive-looking
          one. Blue is reserved for links and for progression.
        </p>
      </Row>
    </div>
  )
}
