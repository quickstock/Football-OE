import Link from 'next/link'
import type { Metadata } from 'next'
import { meta, playerIds } from '@/lib/data'
import { getPlayerDetail } from '@/lib/players'
import { formatSigned, formatPercentile, positionGroupLabel } from '@/lib/format'
import { CIWhisker } from '@/components/CIWhisker'
import { ComponentBreakdown } from '@/components/ComponentBreakdown'
import { MatchScatterChart } from '@/components/MatchScatterChart'
import { InfoDisclosure } from '@/components/InfoDisclosure'
import { LensTabs } from '@/components/player/LensTabs'
import { RankBars } from '@/components/player/RankBars'
import { SeasonGap } from '@/components/player/SeasonGap'
import { FormLine } from '@/components/player/FormLine'
import { ZoneGrid } from '@/components/player/ZoneGrid'
import type { MatchPoint } from '@/components/MatchScatterChart'
import type { PlayerDetail } from '@/lib/types'

/**
 * The player card, rebuilt on the reference card grammar (overexpected.com's
 * player page), mapped to football and to this identity:
 *
 *   season chips        -> not applicable (one season); lens chips instead
 *   headline stat row   -> over-expected /90 with its interval, expected,
 *                          actual, percentile
 *   "where he ranks"    -> RankBars, scope stated per bar
 *   "season as a gap"   -> SeasonGap: cumulative actual vs expected
 *   "form"              -> FormLine: trailing-5 over-expected
 *   "where it happens"  -> ZoneGrid on the site's five-channel grid
 *   sample support      -> matches, minutes, both intervals, bootstrap method
 *
 * Both lenses are server-rendered and the inactive one is `hidden`, never
 * unmounted. Every disclosure the old page carried survives: not-a-rating,
 * DAOE volume-not-quality, percentile scoping, what "expected" conditions on.
 */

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
    title: `${player.player_name} · Half-Spaces`,
    description: `Progression and defensive work over expected for ${player.player_name} (${player.team_name}, ${player.competition_name}, 2015/16).`,
  }
}

const WHAT_EXPECTED_CONDITIONS_ON = (
  <>
    <p>
      &quot;Expected&quot; comes from a model trained across the whole corpus that never sees which
      player is on the ball, so a player cannot be predicted from their own identity. It conditions
      on:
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
      player operates in. Both are partly <em>caused by</em>
      {' '}a player&apos;s own quality, so
      conditioning on them would subtract a good player&apos;s own contribution from their own
      baseline (tested directly — see the methodology page). A player is compared to what a similar
      player in a similar role, league, team context and game state would produce, never to a flat
      league-wide average.
    </p>
  </>
)

function StatCell({
  label,
  value,
  detail,
  color,
}: {
  label: string
  value: string
  detail?: React.ReactNode
  color?: string
}) {
  return (
    <div className="border-t-2 pt-3" style={{ borderColor: 'var(--color-ink)' }}>
      <p className="label">{label}</p>
      <p className="tnum mt-2 text-[26px] leading-none sm:text-3xl" style={{ color: color ?? 'var(--color-ink)' }}>
        {value}
      </p>
      {detail && (
        <div className="mt-2 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
          {detail}
        </div>
      )}
    </div>
  )
}

function LensSection({
  player,
  lens,
}: {
  player: PlayerDetail
  lens: 'paoe' | 'daoe'
}) {
  const isPaoe = lens === 'paoe'
  const d = isPaoe ? player.paoe : player.daoe
  const digits = isPaoe ? 3 : 2
  const color = isPaoe ? 'var(--color-paoe)' : 'var(--color-daoe)'
  const colorText = isPaoe ? 'var(--color-paoe-text)' : 'var(--color-daoe-text)'
  const per90 = (v: number) => (v / player.minutes) * 90

  const primaryPct = isPaoe
    ? player.paoe.percentile
    : player.daoe.percentile_competition
  const primaryScope = isPaoe
    ? `${positionGroupLabel(player.position_group)}s`
    : player.competition_name
  const secondaryPct = isPaoe
    ? player.paoe.percentile_opportunity
    : player.daoe.percentile_position
  const secondaryLabel = isPaoe ? 'Per-touch efficiency view' : 'Within-position view'
  const secondaryScope = isPaoe
    ? `${positionGroupLabel(player.position_group)}s · secondary`
    : `${positionGroupLabel(player.position_group)}s · secondary`

  const points: MatchPoint[] = player.match_log.map((m, i) => ({
    index: i,
    isHome: m.is_home,
    minutes: m.minutes,
    value: m[lens].value,
  }))

  const ciSpan = Math.max(Math.abs(d.ci_lower_per90), Math.abs(d.ci_upper_per90), Math.abs(d.per90)) * 1.15

  return (
    <div className="mt-8">
      {/* Headline row — the reference's 4-up. */}
      <div className="grid grid-cols-2 gap-x-6 gap-y-6 lg:grid-cols-4">
        <StatCell
          label={isPaoe ? 'Progression OE / 90' : 'Defensive OE / 90'}
          value={formatSigned(d.per90, digits)}
          color={colorText}
          detail={
            <span className="flex items-center gap-2">
              <CIWhisker
                value={d.per90}
                lo={d.ci_lower_per90}
                hi={d.ci_upper_per90}
                domainMin={-ciSpan}
                domainMax={ciSpan}
                color={color}
                label={`90% interval ${formatSigned(d.ci_lower_per90, digits)} to ${formatSigned(d.ci_upper_per90, digits)}`}
              />
              <span>90% interval</span>
            </span>
          }
        />
        <StatCell label="Expected / 90" value={per90(d.expected).toFixed(digits)} detail="what the model priced this role and context at" />
        <StatCell label="Actual / 90" value={per90(d.actual).toFixed(digits)} detail={isPaoe ? 'possession value from progression' : 'defensive actions, eight event types'} />
        <StatCell
          label="Percentile"
          value={formatPercentile(primaryPct)}
          detail={`within ${primaryScope}`}
        />
      </div>

      {/* Where they rank. */}
      <div className="mt-10">
        <p className="label">Where they rank</p>
        <div className="mt-4 max-w-2xl">
          <RankBars
            rows={[
              {
                label: isPaoe ? 'Progression over expected' : 'Defensive volume over expected',
                scope: `within ${primaryScope}`,
                percentile: primaryPct,
                valueText: `${formatSigned(d.per90, digits)} /90`,
                color,
                colorText,
              },
              {
                label: secondaryLabel,
                scope: secondaryScope,
                percentile: secondaryPct,
                valueText: '', // the pill already carries the percentile

                color,
                colorText: 'var(--color-ink-faint)',
                secondary: true,
              },
            ]}
          />
        </div>
        <p className="mt-3 max-w-[62ch] text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
          {isPaoe
            ? 'Progression percentiles are computed within position group and never pooled: the model measurably under-predicts wingers, so cross-position comparison is invalid.'
            : 'Defensive percentiles are computed within league: the league feature corrects the per-competition mean but not the tail.'}
        </p>
      </div>

      {/* The season, drawn as a gap. */}
      <div className="mt-10">
        <p className="label">The season, drawn as a gap</p>
        <p className="mt-2 max-w-[60ch] text-sm" style={{ color: 'var(--color-ink-soft)' }}>
          Cumulative {isPaoe ? 'progression value' : 'defensive actions'} against what the model
          expected, match by match. The shaded area is the metric being earned — or not.
        </p>
        <div className="mt-4">
          <SeasonGap log={player.match_log} lens={lens} color={color} digits={digits} />
        </div>
      </div>

      {/* Form + where it happens. */}
      <div className="mt-10 grid grid-cols-1 gap-x-10 gap-y-8 md:grid-cols-2">
        <div>
          <p className="label">Form · trailing 5 matches</p>
          <div className="mt-3">
            <FormLine log={player.match_log} lens={lens} color={color} digits={digits} />
          </div>
        </div>
        {isPaoe ? (
          <div>
            <p className="label">Where it happens</p>
            <div className="mt-3">
              <ZoneGrid zones={player.progression_zones} playerName={player.player_name} />
            </div>
          </div>
        ) : (
          <div>
            <p className="label">Read this one carefully</p>
            <div
              className="mt-3 border-l-0 border-t px-0 pt-3 text-sm leading-relaxed"
              style={{ borderColor: 'var(--color-line)', color: 'var(--color-ink-soft)' }}
            >
              <strong style={{ color: 'var(--color-ink)' }}>
                A low defensive figure is weak evidence of anything.
              </strong>{' '}
              Event data records defensive actions, not positioning. A positionally excellent
              defender who is rarely required to act ranks low here without that meaning anything
              about their quality — and a high figure is decent evidence of a lot of visible work,
              not of good defending. See{' '}
              <Link href="/methodology#daoe-positioning" className="underline underline-offset-4">
                the methodology page
              </Link>
              .
            </div>
          </div>
        )}
      </div>

      {/* Per match. */}
      <div className="mt-10">
        <p className="label">Every match</p>
        <div className="mt-3 max-w-2xl">
          <MatchScatterChart points={points} color={color} valueDigits={isPaoe ? 2 : 1} unitLabel={isPaoe ? 'PAOE' : 'DAOE'} />
        </div>
      </div>
    </div>
  )
}

export default async function PlayerPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  const player = getPlayerDetail(Number(id))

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
      ? Math.round(
          (player.defensive_components.counterpressures / player.defensive_components.pressures) * 100
        )
      : 0

  const roleLabel = positionGroupLabel(player.position_group)
  const paoePer90Gap = (player.paoe.actual / player.minutes) * 90 - (player.paoe.expected / player.minutes) * 90

  return (
    <div className="mx-auto max-w-6xl px-5 pb-16 pt-10 sm:px-8">
      <Link
        href="/rankings"
        className="text-sm underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
        style={{ color: 'var(--color-ink-soft)' }}
      >
        &larr; All rankings
      </Link>

      <header className="mt-6">
        <p className="label">
          {player.team_name} · {player.competition_name} · {roleLabel} · {player.matches} matches ·{' '}
          {player.minutes.toLocaleString()} minutes
        </p>
        <h1 className="display-xl mt-4 text-[clamp(2.6rem,7vw,4.6rem)]">{player.player_name}</h1>
        <p className="mt-5 max-w-[54ch] text-lg leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          <span className="tnum" style={{ color: 'var(--color-ink)' }}>
            {formatSigned(paoePer90Gap, 3)}
          </span>{' '}
          progression over expected per 90, measured against a typical {roleLabel} in the same
          league, team context and game state.
        </p>
      </header>

      <p className="mt-7 max-w-[70ch] border-t pt-4 text-sm" style={{ borderColor: 'var(--color-line)', color: 'var(--color-ink-soft)' }}>
        Neither lens below is a rating. Progression measures moving the ball; defence measures
        visible defensive volume — both against a role-and-context baseline, not overall quality.{' '}
        <Link href="/methodology" className="underline underline-offset-4">
          What each does and does not mean
        </Link>
        .
      </p>

      <div className="mt-8">
        <LensTabs
          progression={<LensSection player={player} lens="paoe" />}
          defence={<LensSection player={player} lens="daoe" />}
        />
      </div>

      {/* Shared: components, sample support, conditioning. */}
      <section className="mt-14 border-t-2 pt-6" style={{ borderColor: 'var(--color-ink)' }}>
        <p className="label">Component breakdown</p>
        <div className="mt-4 grid grid-cols-1 gap-8 md:grid-cols-2">
          <ComponentBreakdown
            title="Progression"
            color="var(--color-paoe)"
            rows={[
              {
                label: 'Progressive actions',
                count: player.progression_components.prog_count,
                description:
                  'Value-based: successful passes, crosses or dribbles gaining >5m toward goal. What the progression lens is built on.',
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
                Three different definitions of &quot;progressed the ball,&quot; not parts of one
                whole, so they are not summed or shown as shares.{' '}
                {player.progression_components.touches.toLocaleString()} total touches this season,
                for context only (touches are excluded from the expectation model).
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
                description:
                  'Being beaten by an opponent, counted as a defensive event by volume, not a defensive success.',
              },
            ]}
            footnote={`Eight event types, matching the defensive lens's own target, and they sum to the ${totalDefensive.toLocaleString()} defensive actions above. Counterpressures are a subset of pressures, not an additional category.`}
          />
        </div>
      </section>

      <section className="mt-12 border-t-2 pt-6" style={{ borderColor: 'var(--color-ink)' }}>
        <p className="label">Does this sample support these numbers?</p>
        <div className="mt-4 grid grid-cols-2 gap-x-6 gap-y-6 md:grid-cols-4">
          <div>
            <p className="tnum text-2xl" style={{ color: 'var(--color-ink)' }}>
              {player.matches}
            </p>
            <p className="mt-1 text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
              matches
            </p>
          </div>
          <div>
            <p className="tnum text-2xl" style={{ color: 'var(--color-ink)' }}>
              {player.minutes.toLocaleString()}
            </p>
            <p className="mt-1 text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
              minutes · {meta.corpus.min_minutes_to_qualify}+ to qualify
            </p>
          </div>
          <div>
            <p className="tnum text-2xl" style={{ color: 'var(--color-paoe-text)' }}>
              ±{(((player.paoe.ci_upper_per90 - player.paoe.ci_lower_per90) / 2)).toFixed(3)}
            </p>
            <p className="mt-1 text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
              progression interval half-width, per 90
            </p>
          </div>
          <div>
            <p className="tnum text-2xl" style={{ color: 'var(--color-daoe-text)' }}>
              ±{(((player.daoe.ci_upper_per90 - player.daoe.ci_lower_per90) / 2)).toFixed(2)}
            </p>
            <p className="mt-1 text-[11px]" style={{ color: 'var(--color-ink-faint)' }}>
              defensive interval half-width, per 90
            </p>
          </div>
        </div>
        <p className="mt-4 max-w-[72ch] text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
          {meta.confidence_intervals.method} Intervals at the{' '}
          {Math.round(meta.confidence_intervals.level * 100)}% level. If an interval contains zero,
          the honest reading is that this player is not measurably different from their own
          baseline — roughly half the published cohort is in that position.
        </p>
        <div className="mt-4 max-w-[72ch]">
          <InfoDisclosure summary='What does "expected" condition on?'>
            {WHAT_EXPECTED_CONDITIONS_ON}
          </InfoDisclosure>
        </div>
      </section>

      <div className="mt-12 flex flex-wrap gap-x-8 gap-y-3 border-t pt-5" style={{ borderColor: 'var(--color-line)' }}>
        <Link href="/rankings" className="text-sm underline underline-offset-4" style={{ color: 'var(--color-ink-soft)' }}>
          See everyone →
        </Link>
        <Link href="/methodology" className="text-sm underline underline-offset-4" style={{ color: 'var(--color-ink-soft)' }}>
          How it is measured →
        </Link>
      </div>
    </div>
  )
}
