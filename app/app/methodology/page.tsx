import Link from 'next/link'
import type { Metadata } from 'next'
import { meta, rankings, xtGrid } from '@/lib/data'
import { formatOrdinal } from '@/lib/format'

export const metadata: Metadata = {
  title: 'Methodology — Football OE',
  description: 'How PAOE and DAOE are built, what they condition on, and what they do not mean.',
}

/**
 * Methodology, rebuilt after Basket OE's: a single narrow prose column
 * (`max-w-2xl`), serif body, display headings, no cards and no chrome. The
 * content is Football OE's; the presentation follows the reference.
 *
 * Figures are computed from the exported data at build time wherever possible
 * rather than typed into the copy, so the page cannot drift from what shipped.
 */

function H2({ children }: { children: React.ReactNode }) {
  return (
    <h2 className="mt-14 font-display text-xl font-semibold tracking-tight text-ink sm:text-2xl">
      {children}
    </h2>
  )
}

function P({ children }: { children: React.ReactNode }) {
  return <p className="mt-4 font-serif text-[15px] leading-relaxed text-ink-soft">{children}</p>
}

/** A disclosed limitation. Deliberately not a card — it reads as body text,
    because boxing a limitation is a way of letting the reader skip it. */
function Limit({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="mt-6 border-l-2 border-line pl-4">
      <p className="font-display text-[15px] font-semibold text-ink">{title}</p>
      <p className="mt-1.5 font-serif text-[15px] leading-relaxed text-ink-soft">{children}</p>
    </div>
  )
}

export default function MethodologyPage() {
  const straddling = rankings.filter(
    (r) => r.paoe_ci_lower_per90 < 0 && r.paoe_ci_upper_per90 > 0
  ).length
  const straddlePct = Math.round((straddling / rankings.length) * 100)

  return (
    <article className="mx-auto max-w-2xl px-5 py-12 sm:px-8 sm:py-16">
      <h1 className="font-display text-3xl font-bold tracking-tight text-ink sm:text-5xl">
        Methodology
      </h1>
      <P>
        Two metrics, built the same way: measure what a player actually did, subtract what a
        comparable player in the same circumstances was expected to do, and publish the difference
        with its uncertainty. {meta.corpus.description}
      </P>

      <H2>Why not a percentile</H2>
      <P>
        The standard way to rank players is against a league-wide average. That flattens context: a
        defensive midfielder is compared to a winger, and a player at a possession-dominant side is
        compared to a squad player at a relegation candidate. Both comparisons are mostly measuring
        circumstance.
      </P>
      <P>
        Instead, a model predicts how much a player in that role, league, team context and game
        state should produce. It never sees which player is on the ball, so nobody is predicted from
        their own identity. Actual minus expected is the metric.
      </P>

      <H2>The value backbone</H2>
      <P>
        Before anything can be “over expected”, an action needs a price. Every on-ball action is
        valued as a change in scoring probability, using an expected-threat grid fitted on{' '}
        <span className="font-mono tnum">{xtGrid.n_actions.toLocaleString()}</span> actions from{' '}
        <span className="font-mono tnum">{xtGrid.n_games.toLocaleString()}</span>{' '}
        matches, alongside a VAEP-style action-value model. Value is steeply concentrated: it stays nearly flat across a
        team&apos;s own half and climbs hard in the last twenty metres.
      </P>

      <H2>Progression over expected</H2>
      <P>
        PAOE sums the possession-value gain of every successful pass, cross or dribble that advances
        the ball more than five metres toward goal, then subtracts the expectation model&apos;s
        prediction for that player-match. Failed actions never count — a pass that does not arrive
        progressed nothing.
      </P>

      <H2>Defensive volume over expected</H2>
      <P>
        DAOE sums eight disjoint defensive event types — pressures, ball recoveries, duels,
        clearances, blocks, fouls committed, interceptions and being dribbled past — and subtracts
        the same kind of prediction. All eight are used rather than pressures alone because that is
        what makes the strongest available ground-truth check work: N&apos;Golo Kanté ranks{' '}
        {formatOrdinal(meta.ground_truth.kante.rank_all_eight)} of{' '}
        {meta.ground_truth.kante.cohort_size} Premier League central midfielders on the full set in
        2015/16, but only {formatOrdinal(meta.ground_truth.kante.rank_pressures_only)} on pressures
        alone.
      </P>
      <P>
        A data-engineering note that shaped the layer: SPADL, the standard action format, drops
        pressure events entirely, and pressures are 47.9% of all defensive events in this corpus. DAOE
        is therefore built from the raw StatsBomb JSON rather than from SPADL.
      </P>

      <H2>The decision that matters most</H2>
      <P>
        The expectation models deliberately exclude touch volume and the pitch zones a player
        operates in, even though including them fits better. Four feature sets were prototyped end to
        end. Conditioning on more produced a model with a higher R² and a <em>worse</em> metric:
        split-half stability fell and known elite progressors dropped out of the top decile.
      </P>
      <P>
        The cause is endogeneity. Touch volume and zone occupancy are partly <em>caused by</em>{' '}
        being a good progressor, so conditioning on them subtracts a player&apos;s own quality from their
        own baseline — the classic bad-control problem. The published models condition on less, on
        purpose, and the better-fitting variant ships as a clearly-labelled secondary view.
      </P>

      <H2>What these numbers do not support</H2>

      <Limit title="Neither layer is a rating.">
        Progression measures moving the ball; defensive volume measures visible defensive work.
        Nothing on this site combines them into one score, because a single number across both would
        imply a trade-off the data cannot support.
      </Limit>

      <Limit title="Defensive volume is not defensive quality.">
        Event data records actions, never positioning. A defender who reads the pass and stands in
        the lane so it is never attempted generates no event at all. A low figure is weak evidence of
        anything; a high one is decent evidence of a lot of visible work.
      </Limit>

      <Limit title="Progression is not comparable across position groups.">
        The model measurably under-predicts wingers, and three attempted fixes failed to move it. It
        is published as a known defect rather than patched over, and every progression percentile on
        this site is computed within a position group, never pooled.
      </Limit>

      <Limit title={`${straddlePct}% of the cohort is inside its own noise.`}>
        {straddling} of {rankings.length} players have a 90% interval that contains zero, meaning
        they are not measurably different from their own baseline. Ranking them against each other to
        the decimal is theatre, which is why every figure ships with its interval.
      </Limit>

      <Limit title="The corpus is historical.">
        {meta.corpus.season.replace(/\/\d{2}(\d{2})$/, '/$1')}, from StatsBomb&apos;s open data.
        Not current form, and no free source publishes event data for a recent season.
      </Limit>

      <H2>Uncertainty</H2>
      <P>
        Every season figure carries a 90% confidence interval from{' '}
        <span className="font-mono tnum">
          {meta.confidence_intervals.n_resamples.toLocaleString()}
        </span>{' '}
        bootstrap resamples at a fixed seed, resampled at the player-match level because
        match-to-match variation is the uncertainty a reader actually cares about.
      </P>

      <H2>Data</H2>
      <P>
        {meta.licenses.statsbomb.attribution_text}
      </P>
      <P>{meta.licenses.wyscout.attribution_text}</P>

      <p className="mt-10 border-t border-line pt-6 font-serif text-sm text-ink-soft">
        <Link
          href="/rankings"
          className="underline underline-offset-2 transition-colors duration-150 hover:text-ink"
        >
          Back to the rankings
        </Link>
      </p>
    </article>
  )
}
