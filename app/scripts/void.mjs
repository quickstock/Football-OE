/** Report elements that occupy layout space but paint nothing. */
import { createRequire } from 'node:module'
import { readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { homedir } from 'node:os'

const require = createRequire(import.meta.url)
let chromium
for (const p of ['playwright', '/opt/homebrew/lib/node_modules/@playwright/cli/node_modules/playwright']) {
  try { ({ chromium } = require(p)); break } catch {}
}
async function exe() {
  const cache = join(homedir(), 'Library/Caches/ms-playwright')
  const dirs = (await readdir(cache).catch(() => [])).filter((d) => d.startsWith('chromium_headless_shell-'))
    .sort((a, b) => Number(b.split('-')[1]) - Number(a.split('-')[1]))
  for (const d of dirs) {
    const e = join(cache, d, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell')
    if (await stat(e).then(() => true, () => false)) return e
  }
}
const browser = await chromium.launch({ executablePath: await exe() })
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 })
const page = await ctx.newPage()
await page.goto(process.argv[2], { waitUntil: 'networkidle' })
await page.waitForTimeout(1200)

if (process.argv[3]) {
  await page.evaluate((y) => window.scrollTo(0, Number(y)), process.argv[3])
  await page.waitForTimeout(900)
  await page.screenshot({ path: process.argv[4] })
  console.log('  shot written')
}

const out = await page.evaluate(() => {
  const res = []
  for (const el of document.querySelectorAll('section, div, svg')) {
    const r = el.getBoundingClientRect()
    if (r.height < 120) continue
    const cs = getComputedStyle(el)
    const txt = (el.innerText || '').trim()
    const svgs = el.querySelectorAll('svg').length
    // Big box, no text, no svg children => a void.
    if (txt.length === 0 && svgs === 0)
      res.push({
        tag: el.tagName,
        cls: (el.className.baseVal ?? el.className ?? '').toString().slice(0, 60),
        top: Math.round(r.top + window.scrollY),
        h: Math.round(r.height),
        opacity: cs.opacity,
        display: cs.display,
        visibility: cs.visibility,
      })
  }
  return res
})
console.log(`  voids (>=120px tall, no text, no svg): ${out.length}`)
for (const v of out.slice(0, 10))
  console.log(`    ${v.tag} h=${v.h} top=${v.top} opacity=${v.opacity} vis=${v.visibility} "${v.cls}"`)

const secs = await page.evaluate(() =>
  [...document.querySelectorAll('h3,h4')].map((h) => {
    const r = h.getBoundingClientRect()
    return `${h.tagName} y=${Math.round(r.top + window.scrollY)} "${h.textContent.trim().slice(0, 34)}"`
  })
)
console.log('  headings by position:')
for (const s of secs) console.log(`    ${s}`)
await browser.close()
