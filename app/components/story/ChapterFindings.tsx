'use client'

import { useMemo, useState } from 'react'
import Link from 'next/link'
import { motion } from 'motion/react'
import { rankings } from '@/lib/data'
import { formatSigned, formatPercentile, positionGroupLabel } from '@/lib/format'
import type { RankingRow } from '@/lib/types'

const EASE = [0.23, 1, 0.32, 1] as const
const WIDTH = 900
const HEIGHT = 300
const PAD = 20

type Metric = 'paoe' | 'daoe'

interface Finding {
  id: string
  kicker: string
  title: string
  metric: Metric
  /** Which players this finding is about. Everything else recedes. */
  match: (r: RankingRow) => boolean
  /** Named on the chart. */
  annotate: (rows: RankingRow[]) => RankingRow[]
  stat: { value: string; caption: string }
  blurb: React.ReactNode
  href: string
}

const by = (id: number) => (r: RankingRow) => r.player_id === id
const MESSI = 5503
const RONALDO = 5207
const KANTE = 3961

/**
 * Chapter 5 -- the findings, driven by the reader.
 *
 * The centrepiece, and the only chapter that is not scroll-driven: the reader
 * picks a finding and one shared canvas re-highlights to answer it. Scroll is
 * the wrong verb here -- these five results are not sequential, and forcing them
 * into an order would imply an argument that runs through them. They are five
 * separate things this corpus says.
 *
 * Every number below is computed from `rankings.json` at build time, never typed
 * into the copy. Percentiles keep their published scoping -- PAOE within
 * position group, DAOE within league -- because those are the only comparisons
 * these metrics support.
 */
export function ChapterFindings() {
  const facts = useMemo(() => {
    const straddling = rankings.filter(
      (r) => r.paoe_ci_lower_per90 < 0 && r.paoe_ci_upper_per90 > 0
    )
    const wingers = rankings.filter((r) => r.position_group === 'W')
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
    const kante = rankings.find(by(KANTE))
    const kanteGroup = kante
      ? rankings.filter(
          (r) => r.competition_name === kante.competition_name && r.position_group === kante.position_group
        )
      : []
    const kanteRank = kante
      ? [...kanteGroup].sort((a, b) => b.daoe_per90 - a.daoe_per90).findIndex(by(KANTE)) + 1
      : 0
    return {
      straddling,
      straddlePct: Math.round((straddling.length / rankings.length) * 100),
      wingerMean: mean(wingers.map((r) => r.paoe_per90)),
      poolMean: mean(rankings.map((r) => r.paoe_per90)),
      messi: rankings.find(by(MESSI)),
      ronaldo: rankings.find(by(RONALDO)),
      kante,
      kanteRank,
      kanteGroupSize: kanteGroup.length,
    }
  }, [])

  const FINDINGS: Finding[] = [
    {
      id: 'outlier',
      kicker: 'The outlier',
      title: 'Messi is not on the same distribution as everyone else',
      metric: 'paoe',
      match: by(MESSI),
      annotate: (rows) => rows.filter(by(MESSI)),
      stat: {
        value: formatSigned(facts.messi?.paoe_per90 ?? 0, 3),
        caption: `progression over expected per 90 · ${formatPercentile(facts.messi?.paoe_percentile ?? 0)} percentile of wingers`,
      },
      blurb: (
        <>
          The distance between him and the next winger is wider than the distance between that
          player and most of the group. His defensive figure sits in the bottom two percent of his
          league, which is the point of keeping the two layers apart: these are separate
          measurements, not one rating.
        </>
      ),
      href: `/player/${MESSI}`,
    },
    {
      id: 'noise',
      kicker: 'The honest part',
      title: 'Nearly half this cohort cannot be told apart from average',
      metric: 'paoe',
      match: (r) => r.paoe_ci_lower_per90 < 0 && r.paoe_ci_upper_per90 > 0,
      annotate: () => [],
      stat: {
        value: `${facts.straddlePct}%`,
        caption: `${facts.straddling.length} of ${rankings.length} players have a 90% interval containing zero`,
      },
      blurb: (
        <>
          Highlighted here is every player whose confidence interval still contains zero. For them
          the honest statement is that they are not measurably different from their own baseline,
          and ranking them 340th against 341st is theatre. Every figure on this site ships with its
          interval for exactly this reason.
        </>
      ),
      href: '/methodology',
    },
    {
      id: 'wingers',
      kicker: 'Where it breaks',
      title: 'The model is measurably wrong about wingers',
      metric: 'paoe',
      match: (r) => r.position_group === 'W',
      annotate: () => [],
      stat: {
        value: formatSigned(facts.wingerMean, 3),
        caption: `mean for wingers, against ${formatSigned(facts.poolMean, 4)} across the whole pool`,
      },
      blurb: (
        <>
          A calibrated model leaves the pool mean at zero, and it does. Split by position it does
          not: wingers sit clear of every other group. Three attempted fixes, including adding back
          the features the model deliberately excludes, failed to move it. It is published as a
          known defect, and no percentile on this site is ever pooled across positions.
        </>
      ),
      href: '/methodology#paoe-winger-bias',
    },
    {
      id: 'rating',
      kicker: 'The counter-example',
      title: 'Ronaldo rates in the bottom two percent of wingers',
      metric: 'paoe',
      match: (r) => r.player_id === RONALDO || r.player_id === MESSI,
      annotate: (rows) => rows.filter((r) => r.player_id === RONALDO || r.player_id === MESSI),
      stat: {
        value: formatSigned(facts.ronaldo?.paoe_per90 ?? 0, 3),
        caption: `${formatPercentile(facts.ronaldo?.paoe_percentile ?? 0)} percentile of wingers, same group and league as Messi`,
      },
      blurb: (
        <>
          Which is correct, and the clearest warning against reading any of this as a quality score.
          He was a finisher, not a progressor: paid to end possessions rather than advance them. The
          metric measures moving the ball, and it says so about the best player of his generation
          without embarrassment.
        </>
      ),
      href: `/player/${RONALDO}`,
    },
    {
      id: 'kante',
      kicker: 'The ground truth',
      title: 'It finds Kanté without being told who he is',
      metric: 'daoe',
      match: by(KANTE),
      annotate: (rows) => rows.filter(by(KANTE)),
      stat: {
        value: `${facts.kanteRank} of ${facts.kanteGroupSize}`,
        caption: `for defensive volume among ${facts.kante?.competition_name} central midfielders, ${formatSigned(facts.kante?.daoe_per90 ?? 0, 2)} per 90`,
      },
      blurb: (
        <>
          The strongest sanity check available in this corpus: a season everyone already agrees
          about, which any working defensive metric has to rate highly. The expectation model never
          sees player identity, so it has no way to flatter him. It rates him anyway.
        </>
      ),
      href: `/player/${KANTE}`,
    },
  ]

  const [activeId, setActiveId] = useState(FINDINGS[0].id)
  const active = FINDINGS.find((f) => f.id === activeId)!

  const valueOf = (r: RankingRow) => (active.metric === 'paoe' ? r.paoe_per90 : r.daoe_per90)
  const digits = active.metric === 'paoe' ? 3 : 2
  const color = active.metric === 'paoe' ? 'var(--color-paoe)' : 'var(--color-daoe)'
  // Text-safe twin: the chart ochre is 2.4:1 on the wash card, measured.
  const colorText =
    active.metric === 'paoe' ? 'var(--color-paoe-text)' : 'var(--color-daoe-text)'

  // Domain per metric, computed from the whole cohort so the axis is stable
  // across every finding that uses the same metric.
  const [domMin, domMax] = useMemo(() => {
    const vals = rankings.map(valueOf)
    const lo = Math.min(...vals)
    const hi = Math.max(...vals)
    const pad = (hi - lo) * 0.04
    return [lo - pad, hi + pad]
  }, [active.metric])

  const x = (v: number) => PAD + ((v - domMin) / (domMax - domMin || 1)) * (WIDTH - 2 * PAD)

  const laid = useMemo(() => {
    const laneLastX: number[] = []
    const assigned = [...rankings]
      .sort((a, b) => valueOf(a) - valueOf(b))
      .map((r) => {
        const px = x(valueOf(r))
        let lane = 0
        while (laneLastX[lane] !== undefined && px - laneLastX[lane] < 6.4) lane++
        laneLastX[lane] = px
        const off = lane === 0 ? 0 : lane % 2 === 1 ? Math.ceil(lane / 2) : -Math.ceil(lane / 2)
        return { r, x: px, off }
      })
    const reach = assigned.reduce((m, p) => Math.max(m, Math.abs(p.off)), 0)
    const gap = Math.min(7, (HEIGHT / 2 - 44) / Math.max(reach, 1))
    return assigned.map((p) => ({ ...p, y: HEIGHT / 2 + p.off * gap }))
  }, [active.metric, domMin, domMax])

  const annotated = active.annotate(rankings)
  const zeroX = domMin < 0 && domMax > 0 ? x(0) : null
  const nMatched = rankings.filter(active.match).length

  return (
    <section id="chapter-5" className="scroll-mt-16 border-t py-16 sm:py-24" style={{ borderColor: 'var(--color-line)' }}>
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <p className="label">05 · What it found</p>
        <h2 className="mt-4 max-w-[20ch] text-4xl leading-[1.02] sm:text-5xl">
          Five things this corpus says
        </h2>
        <p className="mt-5 max-w-[58ch] text-[17px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
          One chart, {rankings.length.toLocaleString()} players, five questions. Pick one and the
          cohort re-sorts to answer it. Two of the five are things the model gets wrong, which is
          the part most projects leave out.
        </p>

        <div className="mt-10 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.45fr)]">
          {/* Finding selector.
              A real tablist: roving tabindex plus arrow keys, so a keyboard
              reader spends one tab stop here instead of five, and the shared
              canvas is wired up as the panel these tabs actually control.
              Previously the roles were present with none of the behaviour, which
              announces a widget and then does not behave like one. */}
          <div
            role="tablist"
            aria-label="Findings"
            aria-orientation="vertical"
            className="flex flex-col"
            onKeyDown={(e) => {
              const i = FINDINGS.findIndex((f) => f.id === activeId)
              const to: Record<string, number> = {
                ArrowDown: i + 1,
                ArrowRight: i + 1,
                ArrowUp: i - 1,
                ArrowLeft: i - 1,
                Home: 0,
                End: FINDINGS.length - 1,
              }
              if (!(e.key in to)) return
              e.preventDefault()
              const next = Math.max(0, Math.min(FINDINGS.length - 1, to[e.key]))
              setActiveId(FINDINGS[next].id)
              document.getElementById(`finding-tab-${FINDINGS[next].id}`)?.focus()
            }}
          >
            {FINDINGS.map((f) => {
              const on = f.id === activeId
              return (
                <button
                  key={f.id}
                  id={`finding-tab-${f.id}`}
                  role="tab"
                  aria-selected={on}
                  aria-controls="findings-panel"
                  tabIndex={on ? 0 : -1}
                  onClick={() => setActiveId(f.id)}
                  className="border-t px-2 py-4 text-left transition-colors duration-150 hover:bg-[var(--color-wash)]"
                  style={{ borderColor: 'var(--color-line)', opacity: on ? 1 : 0.55 }}
                >
                  <div className="flex items-baseline gap-3">
                    <span
                      className="tnum text-[10px]"
                      style={{ color: on ? 'var(--color-paoe-text)' : 'var(--color-ink-faint)' }}
                    >
                      {String(FINDINGS.indexOf(f) + 1).padStart(2, '0')}
                    </span>
                    <span className="label" style={{ color: on ? 'var(--color-paoe-text)' : 'var(--color-ink-faint)' }}>
                      {f.kicker}
                    </span>
                  </div>
                  <p
                    className="mt-2 text-[17px] leading-snug"
                    style={{ color: 'var(--color-ink)', fontWeight: on ? 600 : 400 }}
                  >
                    {f.title}
                  </p>
                  {on && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      transition={{ duration: 0.35, ease: EASE }}
                      className="overflow-hidden"
                    >
                      <p className="mt-3 max-w-[46ch] text-sm leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
                        {f.blurb}
                      </p>
                      <Link
                        href={f.href}
                        className="mt-3 inline-block text-sm underline underline-offset-4"
                        style={{ color: 'var(--color-paoe-text)' }}
                      >
                        See the working &rarr;
                      </Link>
                    </motion.div>
                  )}
                </button>
              )
            })}
          </div>

          {/* Shared canvas -- the panel the tabs control. */}
          <div>
            <div
              id="findings-panel"
              role="tabpanel"
              aria-labelledby={`finding-tab-${activeId}`}
              tabIndex={0}
              className="rounded-xl border p-4 sm:p-6"
              style={{ borderColor: 'var(--color-line)', background: 'var(--color-wash)' }}
            >
              <div className="flex items-baseline justify-between gap-4">
                <div>
                  <p className="tnum text-3xl leading-none" style={{ color: colorText }}>
                    {active.stat.value}
                  </p>
                  <p className="mt-2 max-w-[40ch] text-xs leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
                    {active.stat.caption}
                  </p>
                </div>
                <p className="label shrink-0 text-right">
                  {active.metric === 'paoe' ? 'Progression' : 'Defensive'}
                  <br />
                  per 90
                </p>
              </div>

              <div className="mt-5 overflow-x-auto">
                <svg
                  viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
                  className="w-full min-w-[520px]"
                  role="img"
                  aria-label={`${active.title}. ${nMatched} of ${rankings.length} players highlighted.`}
                >
                  {zeroX !== null && (
                    <>
                      <line x1={zeroX} x2={zeroX} y1={24} y2={HEIGHT - 34} stroke="var(--color-line)" strokeWidth={1} />
                      <text x={zeroX} y={HEIGHT - 16} textAnchor="middle" fontSize={10} className="tnum" fill="var(--color-ink-faint)">
                        as expected
                      </text>
                    </>
                  )}

                  {laid.map((p) => {
                    const hit = active.match(p.r)
                    return (
                      <motion.circle
                        key={p.r.player_id}
                        cx={p.x}
                        cy={p.y}
                        initial={false}
                        animate={{ r: hit ? 4 : 2.6, opacity: hit ? 1 : 0.16 }}
                        transition={{ duration: 0.4, ease: EASE }}
                        fill={hit ? color : 'var(--color-ink-faint)'}
                      />
                    )
                  })}

                  {annotated.map((r) => {
                    const p = laid.find((q) => q.r.player_id === r.player_id)
                    if (!p) return null
                    const flip = p.x > WIDTH * 0.62
                    return (
                      <g key={`ann-${r.player_id}`}>
                        <line x1={p.x} y1={p.y} x2={p.x} y2={34} stroke="var(--color-line)" strokeWidth={0.75} />
                        <text
                          x={p.x + (flip ? -6 : 6)}
                          y={30}
                          textAnchor={flip ? 'end' : 'start'}
                          fontSize={12}
                          fill="var(--color-ink)"
                          fontWeight={600}
                        >
                          {r.player_name}
                        </text>
                        <text
                          x={p.x + (flip ? -6 : 6)}
                          y={17}
                          textAnchor={flip ? 'end' : 'start'}
                          fontSize={11}
                          className="tnum"
                          fill={colorText}
                        >
                          {formatSigned(valueOf(r), digits)}
                        </text>
                      </g>
                    )
                  })}

                  <text x={PAD} y={HEIGHT - 16} fontSize={10} className="tnum" fill="var(--color-ink-faint)">
                    {formatSigned(domMin, digits)}
                  </text>
                  <text x={WIDTH - PAD} y={HEIGHT - 16} textAnchor="end" fontSize={10} className="tnum" fill="var(--color-ink-faint)">
                    {formatSigned(domMax, digits)}
                  </text>
                </svg>
              </div>

              <p className="mt-3 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
                {nMatched.toLocaleString()} of {rankings.length.toLocaleString()} players highlighted.
                {active.metric === 'paoe'
                  ? ' Percentiles are within position group; progression is not comparable across groups.'
                  : ' Percentiles are within league.'}
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
