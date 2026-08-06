/** Load an external URL in a real browser and capture structure + screenshots. */
import { createRequire } from 'node:module'
import { readdir, stat, mkdir, writeFile } from 'node:fs/promises'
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

const url = process.argv[2]
const outdir = process.argv[3] ?? '/tmp/ref'
await mkdir(outdir, { recursive: true })

const browser = await chromium.launch({ executablePath: await exe() })
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 })
const page = await ctx.newPage()
await page.goto(url, { waitUntil: 'networkidle', timeout: 60000 })
await page.waitForTimeout(2500)

const info = await page.evaluate(() => ({
  title: document.title,
  height: document.documentElement.scrollHeight,
  headings: [...document.querySelectorAll('h1,h2,h3,h4')].map((h) => `${h.tagName} ${h.textContent.trim()}`),
  buttons: [...document.querySelectorAll('button,[role="tab"],a[href*="lens"],select')]
    .map((b) => b.textContent.trim()).filter(Boolean).slice(0, 40),
  svgCount: document.querySelectorAll('svg').length,
  text: document.body.innerText,
}))
await writeFile(join(outdir, 'structure.json'), JSON.stringify(info, null, 2))
await writeFile(join(outdir, 'text.txt'), info.text)
await page.screenshot({ path: join(outdir, 'top.png') })
await page.screenshot({ path: join(outdir, 'full.png'), fullPage: true })
console.log(`  title: ${info.title}`)
console.log(`  height: ${info.height}px, ${info.svgCount} svg`)
console.log(`  headings: ${info.headings.length}`)
await browser.close()
