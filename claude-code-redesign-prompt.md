# Redesign brief: football analytics site

## Read this first

Before writing any code, invoke the **taste**, **impeccable**, **emil-kowalski**, and **frontend-design** skills. This is a design-led task, not a feature task. If those skills conflict with anything below on a matter of craft, follow the skills.

Then do a discovery pass on the existing codebase and report back what's there before you touch anything. I want a plan, not a rewrite dump.

---

## What this is

A football analytics project built on StatsBomb open data (2015/16 Premier League and La Liga). The core model combines **Expected Threat (xT)** with **Progressive Actions Over Expected (PAOE)**, with Defensive Actions Over Expected coming later.

The current site is functional and ugly. The job is to make it feel like a piece of sports journalism that happens to contain a serious analytics tool, not a dashboard with a headline on top.

## The two-mode structure

**Mode 1: the story.** A scroll-driven narrative that explains why this model exists and what it reveals. Someone who knows nothing about xT should finish it understanding the idea and wanting to see more. This is the front door.

**Mode 2: the tool.** Leaderboards, filters, player and team drill-downs. Dense, fast, for people who already bought in. Reached via a clear transition at the end of the story, plus persistent navigation.

These two modes should look like they come from the same studio but behave completely differently. Do not force scrollytelling into the tool. Do not force dashboard density into the story.

---

## Reference sites

### FC Porto Memorial — https://memorial.fcporto.pt/
Awwwards Site of the Day. **What to extract:** the sense of occasion. Typographic scale and confidence, the pacing between sections, how it treats football as something with weight rather than something to be gamified. Study the type hierarchy specifically. **What not to extract:** it leans on archive photography I do not have rights to. See the assets section below.

### ESPN — How F1 has evolved since 1950 — https://www.espn.com/espn/feature/story?id=43832710
**What to extract:** the mechanic of prose handing off to an interactive chart and back again. The moment where reading becomes exploring is the hardest thing on this whole site to get right, and this piece solves it. Study how much text sits between charts, how charts are introduced, and how the reader knows when they can interact versus when they should keep scrolling.

### Supporting reference
The Pudding (pudding.cool) for restraint. The chart carries the argument. Minimal chrome, minimal decoration, very little text per idea.

---

## Stack

| Layer | Choice | Notes |
|---|---|---|
| Components | **KokonutUI** (kokonutui.com) | shadcn-based, installs via `npx shadcn@latest add @kokonutui/<name>`. Tailwind + Motion under the hood. |
| Dashboard charts | **Bklit UI** (bklit.com) | Also shadcn-based, built on visx. Use for the tool mode: area, bar, scatter, heatmap, sankey, radar. |
| Bespoke charts | **Observable Plot** (npm `@observablehq/plot`) | Use for anything football-specific that Bklit does not cover. Import as a library into React, style with our tokens. Do NOT use Observable notebooks or embeds. |
| Motion | **Motion** (motion.dev) | All animation. No GSAP unless there is a specific thing Motion cannot do, and if so, tell me why first. |
| Scroll triggering | Motion's `useScroll` / `useInView`, or Scrollama if a step-based model fits better | Your call, justify it. |

**Excluded on purpose:** Datawrapper and Flourish. Both produce iframe embeds that will not match a bespoke design, and Flourish scrollytelling is behind an Enterprise plan. If you think there is a case for either, argue it before using it.

Bklit and KokonutUI are both shadcn-based, so they share a token layer. Set up the design tokens once and make both consume them. Do not end up with two competing visual systems.

---

## The part that matters most: data visualization

This is the priority. I do not want leaderboards and spreadsheets with better fonts. I want people to see football data in ways they have not seen it.

Constraints on the visual vocabulary:
- **The pitch is the primary canvas.** xT is a value surface over a grid. That grid should be a recurring visual motif across the whole site, including places that are not literally charts. It is the identity.
- **Avoid the football-analytics clichés.** Player radars are exhausted and mathematically sloppy. Pizza charts likewise. If a radar genuinely is the right tool for one specific comparison, fine, but it should not be a default.
- **Every chart in story mode should be custom.** Off-the-shelf chart library defaults are what separate a template from an award. Bklit is the floor for the tool mode, not the ceiling for the story.

Concepts worth building, in rough priority order:

1. **The xT surface as hero.** An animated value grid over the pitch that builds as the reader scrolls. This is the single most important visual on the site and probably the hero moment.
2. **Possession chains as value paths.** Take one real goal sequence and render each action as a link with a value delta. Scroll through it action by action. This is how you explain "progressive action" without a paragraph of definition.
3. **Expected versus actual as a connected beeswarm or dumbbell.** The whole point of an "over expected" metric is the gap. Show the gap as a physical distance, not a number in a column.
4. **Progression corridors.** Where on the pitch does value actually get created, by channel and third. Sankey or a flow map over the pitch geometry.
5. **Small multiples.** A grid of pitch maps comparing players or teams at a glance. Pudding-style, no chrome.
6. **The anti-leaderboard.** Even in tool mode, the default ranked view should be a visual one (beeswarm, bump chart, or ranked strip) with the plain table available as a toggle rather than the other way round.

Interaction principle: hovering a player anywhere on the site should highlight them everywhere on screen. Cross-chart brushing is what makes a stats site feel alive.

---

## Assets

**Tell me exactly what you need. Do not generate placeholder junk and do not ship with grey boxes.**

My position going in, which you should push back on if you disagree:

- **No player or match photography.** I do not have rights to Getty or club imagery, and licensing it properly is out of scope. Build the visual identity from typography, the pitch geometry, and the data itself. This is a constraint that makes the design better, not worse. FC Porto Memorial gets its weight from archive photos it owns; we get ours from type and data density.
- **Type is the budget item.** If the design needs a licensed display face to land, name it, tell me the cost, and give me one free alternative. Do not default to Inter for headlines.
- **Sound: probably not.** If you have a specific argument for one subtle interaction sound, make it. Ambient audio on a stats site is usually a mistake.
- **Video: only if it earns it.** If you want a background loop, tell me what it is and where I would source it legally.

Deliver an **asset manifest** as a separate file listing: every asset, what it is for, dimensions or duration, and where I should get it. I will handle sourcing.

---

## Build order

1. Codebase discovery and a written plan. Stop here and wait for me.
2. Design tokens, type scale, colour, and the pitch-grid motif. Show me this before building components.
3. One vertical slice: the hero plus the first story section with a real working xT visualization. Stop here and wait for me.
4. Remaining story sections.
5. The transition into tool mode.
6. Tool mode.

Do not build all six in one pass. I want to react at steps 1, 2, and 3.

---

## Working rules

- Surgical changes. Do not rewrite files you were not asked to touch.
- One correct path. No fallbacks, no alternative implementations, no compatibility shims.
- Fail fast on bad preconditions. Throw, do not silently recover.
- Check the actual docs for Bklit, KokonutUI, Motion, and Observable Plot before using their APIs. Do not write from memory.
- Performance is part of the design. A scroll story that stutters is a failed scroll story. Watch bundle size on the chart libraries and code-split tool mode away from story mode.
- Mobile is not an afterthought. Roughly half the traffic to a football analytics site will be phones. If a visualization cannot work on a phone, design the phone version deliberately rather than letting it degrade.
