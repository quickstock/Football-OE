# Design Brief — Football Analytics Site

## Core direction
Two-mode site: a scroll-driven narrative front door that sells the project like a piece of sports journalism, then a tab/section that opens into a real analytics tool (leaderboards, filters, deep stats) for the nerds. The scroll section earns trust and explains the "why" before anyone touches a table.

## Reference sites (why each one matters)

**ESPN — "How F1 has evolved since 1950"**
espn.com/espn/feature/story?id=43832710
The closest existing thing to what you're describing. Scroll narrative that gradually morphs into interactive charts. Study the handoff moment where prose stops and the chart takes over — that transition is the hard part to get right.

**The Pudding**
pudding.cool
Not football, but the reference for restraint. Peabody Award-winning data journalism outfit — visual essays, minimal text, the chart carries the argument instead of decorating it. Look at how little chrome/UI they use around each visualization. Read 2-3 random pieces for pacing, not just the football-tagged ones.

**FC Porto Memorial**
memorial.fcporto.pt
Awwwards Site of the Day. Club history through scroll — more emotional/editorial than statty. Reference for typography weight and how a football site can feel prestige rather than "stats nerd."

**"World Cup 2026, simplified"**
sheets.works/data-viz/world-cup-2026/index.html
Pure data-viz execution. Good reference for making stat-heavy content feel light instead of spreadsheet-y — relevant for your leaderboard/deep-stats tab specifically, not the scroll section.

## Structure to build

1. **Hero** — one clear statement of what the project is and why it exists (the Expected Threat + Progressive Actions Over Expected framing). No stats yet.
2. **Scroll narrative** — 4-6 sections, each introducing one concept (why xT, why progressive actions matter, what the combined model shows) with a supporting visualization that builds/animates as you scroll into it. Prose short, chart doing the explaining, per The Pudding's approach.
3. **Transition into the tool** — a clear moment where the story ends and the site says "go deeper" — this is the tab/mode switch into leaderboards.
4. **Deep-stats mode** — leaderboards, filters, player/team drill-downs. Dense, fast, no scroll-story pretense here — this is for people who already buy in.

## Technical notes for Claude Code
- Scroll mechanics: use **Scrollama.js** (IntersectionObserver-based, step-triggered) for the narrative sections — lighter weight than GSAP ScrollTrigger and better suited to "reveal chart on scroll" than scrub-tied animation. Reserve GSAP for isolated hero/transition moments only if needed.
- Keep the narrative section's charts custom-built (SVG/D3 or Canvas), not off-the-shelf chart library defaults — that's what separates "award-winning" from "template."
- The leaderboard/deep-stats tab can and should look completely different in interaction pattern from the scroll section — dense table/filter UI, not narrative pacing. Don't try to force scrollytelling into that part.
