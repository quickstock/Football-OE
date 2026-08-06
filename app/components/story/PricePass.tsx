'use client'

import { useMemo, useRef, useState } from 'react'
import { chain, xtGrid } from '@/lib/data'
import { formatSigned } from '@/lib/format'

/**
 * PRICE A PASS — the signature interaction.
 *
 * The fitted xT surface, made playable: tap where a pass starts, tap where it
 * lands, and the model prices it in front of you. This replaced a scroll-driven
 * chapter that *explained* the surface; clicking two points teaches the same
 * idea faster and is the thing a reader shows someone else.
 *
 * Every number comes from `xt_grid.json` — the actual Phase 2 artifact,
 * re-exported, shape-asserted. Nothing is invented for the toy; the toy IS the
 * model.
 *
 * Interaction contract:
 *  - click/tap 1 sets the start, 2 sets the end and prices it, 3 starts over
 *  - hover previews the cell value under the cursor
 *  - presets (buttons, keyboard-reachable) replay three archetypal balls,
 *    including the real pass from the goal chapter below
 *  - the default state already shows a priced pass, so first paint teaches
 *    without demanding interaction and the static HTML carries a real verdict
 */

const PITCH_L = 105
const PITCH_W = 68

type Pt = { x: number; y: number }

const { l: GL, w: GW, grid } = xtGrid
const MAX = Math.max(...grid.flat())

function cellValue(p: Pt): number {
  const xi = Math.min(GL - 1, Math.max(0, Math.floor((p.x / PITCH_L) * GL)))
  const yi = Math.min(GW - 1, Math.max(0, Math.floor((p.y / PITCH_W) * GW)))
  return grid[yi][xi]
}

/* Two real actions from the goal chapter, read from chain.json: the best PASS
   and the best CARRY. The first version of this took max-xT overall and
   labelled it "ball over the top" — but the max-xT action is Costa's carry,
   so the label lied about what the reader was replaying. Type-filtered now. */
const bestOf = (type: string) =>
  chain.steps.reduce(
    (b, s) => (s.type === type && (s.xt ?? 0) > (b?.xt ?? 0) ? s : b),
    null as (typeof chain.steps)[number] | null
  )!
const PASS = bestOf('pass')
const CARRY = bestOf('dribble')

const PRESETS: { id: string; label: string; start: Pt; end: Pt }[] = [
  {
    id: 'pass',
    label: `${PASS.player.split(' ').slice(-1)[0]}’s ball over the top`,
    start: { x: PASS.start[0], y: PASS.start[1] },
    end: { x: PASS.end[0], y: PASS.end[1] },
  },
  {
    id: 'carry',
    label: `${CARRY.player.split(' ').slice(-1)[0]}’s carry into the box`,
    start: { x: CARRY.start[0], y: CARRY.start[1] },
    end: { x: CARRY.end[0], y: CARRY.end[1] },
  },
  {
    id: 'square',
    label: 'A safe square ball',
    start: { x: 50, y: 20 },
    end: { x: 48, y: 44 },
  },
  {
    id: 'cutback',
    label: 'The cut-back',
    start: { x: 102, y: 10 },
    end: { x: 94, y: 30 },
  },
]

export function PricePass() {
  const [start, setStart] = useState<Pt | null>(PRESETS[0].start)
  const [end, setEnd] = useState<Pt | null>(PRESETS[0].end)
  const [hoverPt, setHoverPt] = useState<Pt | null>(null)
  const svgRef = useRef<SVGSVGElement>(null)

  const toPitch = (e: React.PointerEvent<SVGSVGElement>): Pt | null => {
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect) return null
    return {
      x: ((e.clientX - rect.left) / rect.width) * PITCH_L,
      y: ((e.clientY - rect.top) / rect.height) * PITCH_W,
    }
  }

  const onClick = (e: React.PointerEvent<SVGSVGElement>) => {
    const p = toPitch(e)
    if (!p) return
    if (!start || (start && end)) {
      setStart(p)
      setEnd(null)
    } else {
      setEnd(p)
    }
  }

  const vStart = start ? cellValue(start) : null
  const vEnd = end ? cellValue(end) : null
  const delta = vStart !== null && vEnd !== null ? vEnd - vStart : null
  const ratio = vStart && vEnd ? vEnd / vStart : null

  const cellW = PITCH_L / GL
  const cellH = PITCH_W / GW

  const shade = useMemo(
    () =>
      grid.flatMap((row, yi) =>
        row.map((v, xi) => ({
          key: `${xi}-${yi}`,
          x: xi * cellW,
          y: yi * cellH,
          t: Math.sqrt(v / MAX),
        }))
      ),
    [cellW, cellH]
  )

  return (
    <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
      <div>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${PITCH_L} ${PITCH_W}`}
          className="w-full cursor-crosshair touch-none select-none"
          role="img"
          aria-label={
            'The fitted goal-probability surface. Click once for a pass’s start, again for its end, ' +
            'and the model prices the difference. Preset passes are available as buttons below.'
          }
          onPointerDown={onClick}
          onPointerMove={(e) => setHoverPt(toPitch(e))}
          onPointerLeave={() => setHoverPt(null)}
        >
          {/* The surface: sqrt-scaled single-hue ramp, stated in the caption. */}
          {shade.map((c) => (
            <rect
              key={c.key}
              x={c.x}
              y={c.y}
              width={cellW + 0.03}
              height={cellH + 0.03}
              fill={`color-mix(in oklab, var(--color-paoe) ${(c.t * 88).toFixed(1)}%, var(--color-paper))`}
            />
          ))}

          {/* Markings, recessive. */}
          <g stroke="var(--color-ink)" strokeWidth={0.28} fill="none" opacity={0.5}>
            <rect x={0.2} y={0.2} width={PITCH_L - 0.4} height={PITCH_W - 0.4} />
            <line x1={PITCH_L / 2} y1={0} x2={PITCH_L / 2} y2={PITCH_W} />
            <circle cx={PITCH_L / 2} cy={PITCH_W / 2} r={9.15} />
            <rect x={0.2} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
            <rect x={PITCH_L - 16.7} y={PITCH_W / 2 - 20.16} width={16.5} height={40.32} />
          </g>

          {/* Hover cell preview. */}
          {hoverPt && (
            <rect
              x={Math.floor((hoverPt.x / PITCH_L) * GL) * cellW}
              y={Math.floor((hoverPt.y / PITCH_W) * GW) * cellH}
              width={cellW}
              height={cellH}
              fill="none"
              stroke="var(--color-ink)"
              strokeWidth={0.35}
            />
          )}

          {/* The priced pass. */}
          {start && (
            <circle cx={start.x} cy={start.y} r={1.4} fill="var(--color-paper)" stroke="var(--color-ink)" strokeWidth={0.5} />
          )}
          {start && end && (
            <>
              <defs>
                <marker id="pp-arrow" viewBox="0 0 6 6" refX={5} refY={3} markerWidth={5} markerHeight={5} orient="auto-start-reverse">
                  <path d="M0,0 L6,3 L0,6 z" fill="var(--color-ink)" />
                </marker>
              </defs>
              <line
                x1={start.x}
                y1={start.y}
                x2={end.x}
                y2={end.y}
                stroke="var(--color-ink)"
                strokeWidth={0.55}
                markerEnd="url(#pp-arrow)"
              />
              <circle cx={end.x} cy={end.y} r={1.1} fill="var(--color-ink)" />
            </>
          )}
        </svg>

        <div className="mt-2 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <span className="label">goal probability per possession · √ colour scale</span>
          <span className="label">attacking →</span>
        </div>
      </div>

      <div className="flex flex-col">
        {/* The verdict. True values by default; no animation owns them. */}
        <div className="border-t-2 pt-4" style={{ borderColor: 'var(--color-ink)' }}>
          <p className="label">The verdict</p>
          {delta !== null && vStart !== null && vEnd !== null ? (
            <>
              <p className="tnum mt-3 text-5xl font-medium" style={{ color: 'var(--color-paoe-text)' }}>
                {formatSigned(delta, 3)}
              </p>
              <p className="mt-3 max-w-[36ch] text-[15px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
                From <span className="tnum">{vStart.toFixed(3)}</span> to{' '}
                <span className="tnum">{vEnd.toFixed(3)}</span>:{' '}
                {delta > 0 ? (
                  <>
                    this ball makes a goal{' '}
                    <span className="tnum" style={{ color: 'var(--color-ink)' }}>
                      {ratio!.toFixed(1)}×
                    </span>{' '}
                    more likely. A tally would count it as one progressive pass — the same as any
                    other.
                  </>
                ) : (
                  <>
                    the ball ends somewhere <em>safer</em> than it started, and the surface says so.
                    Possession kept, danger reduced. A tally counts nothing either way.
                  </>
                )}
              </p>
            </>
          ) : (
            <p className="mt-3 max-w-[36ch] text-[15px] leading-relaxed" style={{ color: 'var(--color-ink-soft)' }}>
              Click where the pass lands.
            </p>
          )}
        </div>

        <div className="mt-8 border-t pt-4" style={{ borderColor: 'var(--color-line)' }}>
          <p className="label">Or replay one</p>
          <div className="mt-3 flex flex-wrap gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setStart(p.start)
                  setEnd(p.end)
                }}
                className="rounded-md border px-3 py-1.5 text-[13px] transition-colors duration-150 hover:bg-[var(--color-wash)]"
                style={{ borderColor: 'var(--color-line)', color: 'var(--color-ink-soft)' }}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <p className="mt-auto pt-8 text-[11px] leading-snug" style={{ color: 'var(--color-ink-faint)' }}>
          The surface is the real fitted model — <span className="tnum">{GW}×{GL}</span> cells over{' '}
          <span className="tnum">{xtGrid.n_actions.toLocaleString()}</span> actions from{' '}
          <span className="tnum">{xtGrid.n_games.toLocaleString()}</span> matches. Your pass is
          priced by the same grid that prices every player on this site.
        </p>
      </div>
    </div>
  )
}
