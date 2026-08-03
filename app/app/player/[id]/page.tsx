import Link from 'next/link'
import type { Metadata } from 'next'
import { TrendingUp, ShieldCheck } from 'lucide-react'
import { playerIds } from '@/lib/data'
import { getPlayerDetail } from '@/lib/players'
import { formatSigned, positionGroupLabel } from '@/lib/format'
import { ActualExpectedPanel } from '@/components/ActualExpectedPanel'
import { ComponentBreakdown } from '@/components/ComponentBreakdown'
import { MatchScatterChart } from '@/components/MatchScatterChart'
import { Reveal } from '@/components/Reveal'
import type { MatchPoint } from '@/components/MatchScatterChart'

export function generateStaticParams() {
  return playerIds().map((id) => ({ id: String(id) }))
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ id: string }>
}): Promise<Metadata> {
  const { id } = await params
  const player = getPlayerDetail(Number(id))
  return {
    title: `${player.player_name} · Football OE`,
    description: `PAOE and DAOE, actual vs expected, for ${player.player_name} (${player.team_name}, ${player.competition_name}, 2015/16).`,
  }
}

/** Shared across both layers: what the expectation model conditions on, and what it excludes. */
const WHAT_EXPECTED_CONDITIONS_ON = (
  <>
    <p>
      &quot;Expected&quot; comes from a model trained across the whole corpus that never sees
      which player is on the ball, so a player cannot be predicted from their own identity. It
      conditions on:
    </p>
    <ul className="mt-1 list-disc space-y-0.5 pl-5">
      <li>Role: position group and detailed position</li>
      <li>League: which competition the match was played in</li>
      <li>Team style: both sides&apos; possession share, field tilt, PPDA and block height</li>
      <li>Game situation: home or away, starter or substitute, and the score state</li>
      <li>Minutes played</li>
    </ul>
    <p className="mt-2">
      It deliberately does <strong>not</strong> condition on touch volume or the pitch zones a
      player operates in. Both are partly <em>caused by</em>{' '}
      a player&apos;s own quality, so
      conditioning on them would subtract a good player&apos;s own contribution from their own
      baseline (tested directly, see the methodology page). A player is compared to what a
      similar player, in a similar role, league, team context and game state, would be expected
      to produce, never to a flat league-wide average.
    </p>
  </>
)

const DAOE_CAVEAT = (
  <div
    className="mt-4 rounded border px-3 py-2 text-xs"
    style={{ borderColor: 'var(--color-line)', background: 'var(--color-paper)', color: 'var(--color-ink-soft)' }}
  >
    <strong style={{ color: 'var(--color-ink)' }}>A low DAOE is weak evidence of anything.</strong>{' '}
    Event data records defensive actions, not positioning, and a positionally excellent defender
    rarely required to act ranks low here without that meaning anything about their quality. See{' '}
    <Link href="/methodology#daoe-positioning" className="underline">
      the methodology page
    </Link>
    .
  </div>
)

export default async function PlayerPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const player = getPlayerDetail(Number(id))

  const paoeActualPer90 = (player.paoe.actual / player.minutes) * 90
  const paoeExpectedPer90 = (player.paoe.expected / player.minutes) * 90
  const daoeActualPer90 = (player.daoe.actual / player.minutes) * 90
  const daoeExpectedPer90 = (player.daoe.expected / player.minutes) * 90

  const paoePoints: MatchPoint[] = player.match_log.map((m, i) => ({
    index: i,
    isHome: m.is_home,
    minutes: m.minutes,
    value: m.paoe.value,
  }))
  const daoePoints: MatchPoint[] = player.match_log.map((m, i) => ({
    index: i,
    isHome: m.is_home,
    minutes: m.minutes,
    value: m.daoe.value,
  }))

  const totalDefensive =
    player.defensive_components.pressures +
    player.defensive_components.ball_recoveries +
    player.defensive_components.duels +
    player.defensive_components.clearances +
    player.defensive_components.blocks +
    player.defensive_components.fouls +
    player.defensive_components.dribbled_past +
    player.defensive_components.interceptions
  const counterpressureShare =
    player.defensive_components.pressures > 0
      ? Math.round((player.defensive_components.counterpressures / player.defensive_components.pressures) * 100)
      : 0

  const roleLabel = positionGroupLabel(player.position_group)

  return (
    <div className="mx-auto max-w-6xl px-5 pb-16 pt-12 sm:px-8">
      <Link href="/rankings" className="text-sm underline underline-offset-4" style={{ color: 'var(--color-ink-soft)' }}>
        &larr; All rankings
      </Link>

      <Reveal>
        <header className="mt-6">
          <p className="tnum text-xs" style={{ color: 'var(--color-ink-faint)' }}>
            {player.team_name} · {player.competition_name} · {roleLabel} · {player.matches} matches ·{' '}
            {player.minutes.toLocaleString()} minutes
          </p>
          <h1
            className="mt-4 text-4xl font-bold tracking-tight sm:text-5xl lg:text-6xl"
            style={{ color: 'var(--color-ink)' }}
          >
            {player.player_name}
          </h1>
          <p className="mt-5 max-w-[54ch] text-lg leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
            <span className="tnum" style={{ color: 'var(--color-ink)' }}>
              {formatSigned(paoeActualPer90 - paoeExpectedPer90, 3)}
            </span>{' '}
            progression over expected per 90, measured against a typical {roleLabel} in the same
            league, team context and game state.
          </p>
        </header>
      </Reveal>

      <div
        className="mt-8 rounded-xl border px-4 py-3 text-sm"
        style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)', color: 'var(--color-ink-soft)' }}
      >
        Neither metric below is a rating. PAOE measures ball progression and DAOE measures
        defensive volume, both against a role-and-context baseline, not overall quality. See the{' '}
        <Link href="/methodology" className="underline">
          methodology page
        </Link>{' '}
        for what each does and does not mean.
      </div>

      <section className="mt-8">
        <h3 className="sr-only">Actual vs expected</h3>
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <Reveal>
            <ActualExpectedPanel
              title="PAOE · progressive actions over expected"
              icon={<TrendingUp size={18} strokeWidth={2} style={{ color: 'var(--color-paoe)' }} />}
              subtitle="Possession-value contribution from progressive passes, crosses and dribbles."
              unitSuffix="per 90"
              actualPer90={paoeActualPer90}
              expectedPer90={paoeExpectedPer90}
              actualTotal={player.paoe.actual}
              expectedTotal={player.paoe.expected}
              valueDigits={3}
              ciLowerPer90={player.paoe.ci_lower_per90}
              ciUpperPer90={player.paoe.ci_upper_per90}
              color="var(--color-paoe)"
              percentile={player.paoe.percentile}
              percentileContext={`within position group (${player.position_group})`}
              secondaryPercentile={player.paoe.percentile_opportunity}
              secondaryPercentileLabel="Per-touch efficiency view"
              whatExpectedConditionsOn={WHAT_EXPECTED_CONDITIONS_ON}
            />
          </Reveal>
          <Reveal delay={0.1}>
            <ActualExpectedPanel
              title="DAOE · defensive actions over expected"
              icon={<ShieldCheck size={18} strokeWidth={2} style={{ color: 'var(--color-daoe)' }} />}
              subtitle="Volume of pressures, duels, recoveries and other defensive events."
              unitSuffix="per 90"
              actualPer90={daoeActualPer90}
              expectedPer90={daoeExpectedPer90}
              actualTotal={player.daoe.actual}
              expectedTotal={player.daoe.expected}
              valueDigits={2}
              ciLowerPer90={player.daoe.ci_lower_per90}
              ciUpperPer90={player.daoe.ci_upper_per90}
              color="var(--color-daoe)"
              percentile={player.daoe.percentile_competition}
              percentileContext={`within league (${player.competition_name})`}
              secondaryPercentile={player.daoe.percentile_position}
              secondaryPercentileLabel="Within-position view"
              whatExpectedConditionsOn={WHAT_EXPECTED_CONDITIONS_ON}
              caveat={DAOE_CAVEAT}
            />
          </Reveal>
        </div>
      </section>

      <Reveal>
      <section className="mt-10">
        <h3 className="text-xl font-semibold" style={{ color: 'var(--color-ink)' }}>
          Component breakdown
        </h3>
        <div className="mt-3 grid grid-cols-1 gap-8 md:grid-cols-2">
          <ComponentBreakdown
            title="Progression"
            color="var(--color-paoe)"
            rows={[
              {
                label: 'Progressive actions',
                count: player.progression_components.prog_count,
                description: 'Value-based: successful passes, crosses or dribbles gaining >5m toward goal. What PAOE is built on.',
              },
              {
                label: 'Final-third entries',
                count: player.progression_components.final_third_count,
                description: 'Conventional count, reported for comparability, not the primary definition.',
              },
              {
                label: 'Penalty-area entries',
                count: player.progression_components.box_entry_count,
                description: 'Conventional count, reported for comparability, not the primary definition.',
              },
            ]}
            footnote={
              <>
                These are three different definitions of &quot;progressed the ball,&quot; not
                parts of one whole, so they are not summed or shown as shares.{' '}
                {player.progression_components.touches.toLocaleString()} total touches this
                season, for context only (touches are excluded from the expectation model).
              </>
            }
          />
          <ComponentBreakdown
            title="Defensive events"
            color="var(--color-daoe)"
            showShare
            rows={[
              {
                label: 'Pressures',
                count: player.defensive_components.pressures,
                annotation: `of which ${player.defensive_components.counterpressures.toLocaleString()} counterpressures (${counterpressureShare}% of pressures)`,
              },
              { label: 'Ball recoveries', count: player.defensive_components.ball_recoveries },
              { label: 'Duels', count: player.defensive_components.duels },
              { label: 'Clearances', count: player.defensive_components.clearances },
              { label: 'Blocks', count: player.defensive_components.blocks },
              { label: 'Fouls committed', count: player.defensive_components.fouls },
              { label: 'Interceptions', count: player.defensive_components.interceptions },
              {
                label: 'Dribbled past',
                count: player.defensive_components.dribbled_past,
                description: 'Being beaten by an opponent, counted as a defensive event by volume, not a defensive success.',
              },
            ]}
            footnote={`Eight event types, matching DAOE's own target, and they sum to the ${totalDefensive.toLocaleString()} defensive actions above. Counterpressures are a subset of pressures, not an additional category.`}
          />
        </div>
      </section>
      </Reveal>

      <Reveal>
      <section className="mt-10">
        <h3 className="text-xl font-semibold" style={{ color: 'var(--color-ink)' }}>
          Per match
        </h3>
        <p className="mt-1 text-sm" style={{ color: 'var(--color-ink-soft)' }}>
          Actual minus expected, match by match: separates a steady contributor from one big
          game carrying the season total.
        </p>
        <div className="mt-4 grid grid-cols-1 gap-8 md:grid-cols-2">
          <div>
            <h4 className="text-sm font-semibold" style={{ color: 'var(--color-ink)' }}>
              PAOE per match
            </h4>
            <MatchScatterChart points={paoePoints} color="var(--color-paoe)" valueDigits={2} unitLabel="PAOE" />
          </div>
          <div>
            <h4 className="text-sm font-semibold" style={{ color: 'var(--color-ink)' }}>
              DAOE per match
            </h4>
            <MatchScatterChart points={daoePoints} color="var(--color-daoe)" valueDigits={1} unitLabel="DAOE" />
          </div>
        </div>
      </section>
      </Reveal>
    </div>
  )
}
