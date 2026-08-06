/**
 * Browser QA harness for the static export.
 *
 * Every check here exists because the corresponding bug actually shipped on this
 * project at least once and was invisible to `tsc` and `next build`:
 *
 *   console   -- a runtime React error that only fires on hydration
 *   overflow  -- a wide table/SVG pushing the page sideways on phones
 *   spacing   -- Turbopack/SWC dropping a JSX text-node leading space, shipping
 *                "caused bybeing" into static HTML
 *   sticky    -- `overflow-x: hidden` on html/body silently killing every
 *                `position: sticky` descendant, with no error anywhere
 *   motion    -- reveal animations gating content visibility, so a
 *                reduced-motion reader gets a blank section
 *
 * Run:  node scripts/verify.mjs            (builds nothing; expects ./out)
 */

import { createRequire } from 'node:module'
import { createServer } from 'node:http'
import { readFile, stat, readdir } from 'node:fs/promises'
import { join, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { homedir } from 'node:os'

// Playwright is installed globally (@playwright/cli), not as a project dep --
// this repo ships no browser tooling in package.json on purpose.
const require = createRequire(import.meta.url)
let chromium
for (const p of [
  'playwright',
  '/opt/homebrew/lib/node_modules/@playwright/cli/node_modules/playwright',
]) {
  try {
    ;({ chromium } = require(p))
    break
  } catch {}
}
if (!chromium) {
  console.error('playwright not resolvable; install it or run via @playwright/cli')
  process.exit(2)
}

/**
 * The global playwright pins one browser build; the cache holds whichever builds
 * other tools downloaded. When they disagree, launch() dies pointing at a
 * directory that does not exist. Take the newest cached headless shell instead
 * of asking the user to re-download a browser they already have.
 */
async function browserExecutable() {
  const cache = join(homedir(), 'Library/Caches/ms-playwright')
  const dirs = (await readdir(cache).catch(() => []))
    .filter((d) => d.startsWith('chromium_headless_shell-'))
    .sort((a, b) => Number(b.split('-')[1]) - Number(a.split('-')[1]))
  for (const d of dirs) {
    const exe = join(cache, d, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell')
    if (await stat(exe).then(() => true, () => false)) return exe
  }
  return undefined // let playwright use its own default and report its own error
}

// fileURLToPath, NOT `.pathname` -- this repo lives under "Football OE" and
// `.pathname` hands back the percent-encoded "Football%20OE", which silently
// resolves to nothing. Every route then serves 404.html, and every check below
// passes against an error page instead of the site.
const OUT = fileURLToPath(new URL('../out/', import.meta.url))
const WIDTHS = [375, 768, 1024, 1440]
const MIME = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.txt': 'text/plain',
  '.woff2': 'font/woff2', '.ico': 'image/x-icon',
}

// ---------------------------------------------------------------- static server
async function serve() {
  const server = createServer(async (req, res) => {
    let p = decodeURIComponent(req.url.split('?')[0])
    if (p.endsWith('/')) p = p.slice(0, -1)
    for (const cand of [join(OUT, p), join(OUT, p + '.html'), join(OUT, p, 'index.html')]) {
      try {
        if ((await stat(cand)).isFile()) {
          res.writeHead(200, { 'content-type': MIME[extname(cand)] ?? 'application/octet-stream' })
          return res.end(await readFile(cand))
        }
      } catch {}
    }
    res.writeHead(404, { 'content-type': 'text/html' })
    res.end(await readFile(join(OUT, '404.html')).catch(() => 'not found'))
  })
  await new Promise((r) => server.listen(0, '127.0.0.1', r))
  return { server, base: `http://127.0.0.1:${server.address().port}` }
}

// ---------------------------------------------------------------------- checks
const failures = []
const fail = (route, check, detail) => failures.push({ route, check, detail })

/**
 * Missing-space detector.
 *
 * Scans RENDERED output, not source: the bug is introduced by the compiler, so
 * a source grep cannot see it. Flags a boundary between two inline siblings
 * whose text joins with no whitespace -- but only when nothing else supplies
 * the gap. Margin/padding/column-gap are real separation (the rank badges use
 * `mr-2`), so ignoring them is what keeps this check from crying wolf.
 */
const SPACING_PROBE = () => {
  const hits = []
  const inline = (el) => {
    const d = getComputedStyle(el).display
    return d.startsWith('inline') || d === 'contents'
  }
  const gapPx = (el) => {
    const s = getComputedStyle(el)
    return (
      parseFloat(s.marginLeft) + parseFloat(s.marginRight) +
      parseFloat(s.paddingLeft) + parseFloat(s.paddingRight)
    )
  }
  for (const parent of document.querySelectorAll('p, li, h1, h2, h3, h4, span, div, td, th, a')) {
    const kids = [...parent.childNodes].filter(
      (n) =>
        (n.nodeType === 3 && n.textContent.length) ||
        (n.nodeType === 1 && inline(n) && n.textContent.length)
    )
    if (kids.length < 2) continue
    const pGap = parseFloat(getComputedStyle(parent).columnGap) || 0
    for (let i = 0; i < kids.length - 1; i++) {
      const a = kids[i], b = kids[i + 1]
      // A <br> (or any block-level node) between the two is real separation.
      // It carries no text, so it is not in `kids` -- without this the probe
      // fuses the two sides of a deliberate line break and cries wolf.
      let sep = false
      for (let n = a.nextSibling; n && n !== b; n = n.nextSibling) {
        if (n.nodeType !== 1) continue
        if (n.tagName === 'BR' || !inline(n)) { sep = true; break }
      }
      if (sep) continue
      const ta = a.textContent, tb = b.textContent
      if (/\s$/.test(ta) || /^\s/.test(tb)) continue
      // Word-ish characters on both sides of the seam = two words fused.
      if (!/[\w.,%)]$/.test(ta) || !/^[\w(]/.test(tb)) continue
      if (pGap > 0) continue
      if (a.nodeType === 1 && gapPx(a) > 0) continue
      if (b.nodeType === 1 && gapPx(b) > 0) continue
      hits.push((ta.slice(-22) + '|' + tb.slice(0, 22)).replace(/\s+/g, ' '))
    }
  }
  return hits
}

/** Every `position: sticky` element must actually pin while its section scrolls. */
const STICKY_PROBE = () => {
  const out = []
  for (const el of document.querySelectorAll('*')) {
    if (getComputedStyle(el).position !== 'sticky') continue
    const r = el.getBoundingClientRect()
    if (r.height === 0) continue
    out.push({
      tag: el.tagName.toLowerCase() + '.' + (el.className.toString().slice(0, 40) || '?'),
      top: Math.round(r.top),
      h: Math.round(r.height),
    })
  }
  return out
}

async function checkRoute(page, base, route) {
  const errors = []
  // Chromium's console message for a failed subresource omits the URL, which
  // makes the failure unactionable. Name the resource from the response instead.
  page.on('response', (r) => {
    if (r.status() >= 400) errors.push(`${r.status()} ${new URL(r.url()).pathname}`)
  })
  page.on('console', (m) => {
    const t = m.text()
    if (m.type() === 'error' && !/Failed to load resource/.test(t)) errors.push(t)
  })
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message))

  for (const w of WIDTHS) {
    await page.setViewportSize({ width: w, height: 900 })
    await page.goto(base + route, { waitUntil: 'networkidle' })

    // -- horizontal overflow
    //
    // Measured PER ELEMENT, not via documentElement.scrollWidth. html/body carry
    // `overflow-x: clip`, so the document scroll width can never exceed the
    // client width -- a document-level check here is inert by construction
    // (verified: a 2400px div injected into the page did not move it by 1px).
    // Under `clip` the failure mode is also worse than a sideways scrollbar:
    // the content is silently cut off and unreachable.
    const over = await page.evaluate(() => {
      const vw = document.documentElement.clientWidth
      const scrollable = (el) => {
        for (let n = el.parentElement; n && n !== document.body; n = n.parentElement) {
          const ox = getComputedStyle(n).overflowX
          if (ox === 'auto' || ox === 'scroll') return true // deliberate: wide table/SVG
        }
        return false
      }
      return [...document.querySelectorAll('body *')]
        .filter((el) => {
          const r = el.getBoundingClientRect()
          return r.width > 0 && r.height > 0 && r.right > vw + 2 && !scrollable(el)
        })
        .slice(0, 3)
        .map((el) => {
          const r = el.getBoundingClientRect()
          return `${el.tagName.toLowerCase()}.${el.className.toString().slice(0, 44)} right=${Math.round(r.right)} vw=${vw}`
        })
    })
    for (const o of over) fail(route, `overflow@${w}`, o)

    // -- sticky actually pins (only meaningful where there is room to scroll)
    const sticky = await page.evaluate(STICKY_PROBE)
    if (sticky.length) {
      await page.evaluate(() => window.scrollBy(0, 1200))
      await page.waitForTimeout(120)
      const after = await page.evaluate(STICKY_PROBE)
      for (const s of after) {
        // A pinned element never sits fully above the viewport.
        if (s.top + s.h < 0) fail(route, `sticky@${w}`, `${s.tag} scrolled away (top ${s.top})`)
      }
      await page.evaluate(() => window.scrollTo(0, 0))
    }
  }

  // -- dropped spaces (width-independent; run once at desktop)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto(base + route, { waitUntil: 'networkidle' })
  const spaces = await page.evaluate(SPACING_PROBE)
  for (const s of [...new Set(spaces)]) fail(route, 'spacing', s)

  if (errors.length) fail(route, 'console', [...new Set(errors)].slice(0, 3).join(' | '))
  page.removeAllListeners()
}

/** Reduced motion must not leave content invisible. */
async function checkReducedMotion(browser, base, routes) {
  const ctx = await browser.newContext({ reducedMotion: 'reduce', viewport: { width: 1440, height: 900 } })
  const page = await ctx.newPage()
  for (const [route] of routes) {
    await page.goto(base + route, { waitUntil: 'networkidle' })
    const blank = await page.evaluate(() => {
      const bad = []
      for (const el of document.querySelectorAll('section, article, main > div, h1, h2, p')) {
        const r = el.getBoundingClientRect()
        if (r.height === 0 || r.width === 0) continue
        if (!el.textContent.trim()) continue
        const s = getComputedStyle(el)
        if (parseFloat(s.opacity) < 0.05 || s.visibility === 'hidden')
          bad.push(el.tagName.toLowerCase() + '.' + el.className.toString().slice(0, 40))
      }
      return bad.slice(0, 4)
    })
    for (const b of blank) fail(route, 'reduced-motion', `invisible: ${b}`)
  }
  await ctx.close()
}

/**
 * Command palette. Keyboard-only feature with no visible affordance to regress
 * against, so nothing else in the build would notice it breaking. The accent
 * case is the one that matters: typing ASCII must reach the accented name, or
 * Kanté, Özil and Fàbregas become unreachable by search.
 */
async function checkCommandK(browser, base) {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } })
  const page = await ctx.newPage()
  const SEL = 'input[type="search"], input[placeholder*="Search" i], [role="dialog"] input'
  const open = () => page.evaluate((s) => !!document.querySelector(s), SEL)

  await page.goto(base + '/rankings', { waitUntil: 'networkidle' })
  await page.keyboard.press('Meta+k')
  await page.waitForTimeout(300)
  if (!(await open())) fail('/rankings', 'cmdk', 'Meta+K did not open the palette')

  await page.keyboard.type('kante')
  await page.waitForTimeout(400)
  if (!(await page.evaluate(() => document.body.innerText.includes('Kanté'))))
    fail('/rankings', 'cmdk', 'accent-folded search: "kante" did not match Kanté')

  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Enter')
  await page.waitForTimeout(800)
  if (!/\/player\/\d+/.test(page.url()))
    fail('/rankings', 'cmdk', `Enter did not navigate to a player page (at ${page.url()})`)

  await page.goto(base + '/rankings', { waitUntil: 'networkidle' })
  await page.keyboard.press('Control+k') // non-mac binding
  await page.waitForTimeout(250)
  if (!(await open())) fail('/rankings', 'cmdk', 'Ctrl+K did not open the palette')
  await page.keyboard.press('Escape')
  await page.waitForTimeout(250)
  if (await open()) fail('/rankings', 'cmdk', 'Escape did not close the palette')

  await ctx.close()
}

// ------------------------------------------------------------------------ main
const { server, base } = await serve()
const browser = await chromium.launch({ executablePath: await browserExecutable() })
const ctx = await browser.newContext()
const page = await ctx.newPage()

/**
 * Each route carries a string that only its own page renders. Without this the
 * whole harness passes vacuously the moment the server misresolves a path --
 * an error page has no overflow, no fused text and no sticky elements, so every
 * other check reports "ok" while testing nothing.
 *
 * The needle must be VISIBLY rendered at load, not merely present in the HTML:
 * the check reads `innerText`, which excludes `hidden` subtrees. `/` used to be
 * matched on "Progressive Actions", which lived in the last of chapter two's
 * prose beats. When that chapter became reader-stepped, five of six beats moved
 * into `hidden` elements and this check went red -- correctly. It was pointing at
 * text a reader only reaches by stepping. It now points at the chapter heading,
 * which is on screen from the first paint.
 */
const ROUTES = [
  ['/', 'Twelve actions'],
  ['/rankings', 'players'],
  ['/methodology', 'expected'],
  ['/player/5503', 'per 90'],
  ['/design', 'Design system'],
]
for (const [r, needle] of ROUTES) {
  process.stdout.write(`  ${r} ... `)
  const before = failures.length
  await page.goto(base + r, { waitUntil: 'networkidle' })
  const body = await page.evaluate(() => document.body.innerText)
  if (!body.includes(needle)) {
    fail(r, 'render', `page did not render its own content (missing "${needle}") -- other checks on this route are meaningless`)
  } else {
    await checkRoute(page, base, r)
  }
  console.log(failures.length === before ? 'ok' : `${failures.length - before} issue(s)`)
}
process.stdout.write('  reduced-motion ... ')
const beforeRM = failures.length
await checkReducedMotion(browser, base, ROUTES)
console.log(failures.length === beforeRM ? 'ok' : `${failures.length - beforeRM} issue(s)`)

process.stdout.write('  command-k ... ')
const beforeK = failures.length
await checkCommandK(browser, base)
console.log(failures.length === beforeK ? 'ok' : `${failures.length - beforeK} issue(s)`)

await ctx.close()
await browser.close()
server.close()

if (failures.length) {
  console.log(`\nFAIL (${failures.length})`)
  for (const f of failures) console.log(`  [${f.check}] ${f.route}\n      ${f.detail}`)
  process.exit(1)
}
console.log('\nPASS -- render, console, overflow x4 widths, spacing, sticky, reduced-motion, command-k')
