/** Ad-hoc diagnostic: scroll to a selector and report computed visibility. */
import { createRequire } from 'node:module'
import { createServer } from 'node:http'
import { readFile, readdir, stat, mkdir } from 'node:fs/promises'
import { join, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { homedir } from 'node:os'

const require = createRequire(import.meta.url)
let chromium
for (const p of ['playwright', '/opt/homebrew/lib/node_modules/@playwright/cli/node_modules/playwright']) {
  try { ({ chromium } = require(p)); break } catch {}
}
const ROOT = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'out')
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.png': 'image/png' }
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0].split('#')[0])
  if (p.endsWith('/')) p += 'index.html'
  if (!extname(p)) p += '.html'
  try {
    const buf = await readFile(join(ROOT, p))
    res.writeHead(200, { 'content-type': TYPES[extname(p)] ?? 'application/octet-stream' }); res.end(buf)
  } catch { res.writeHead(404); res.end('404') }
})
await new Promise((r) => server.listen(0, r))
const base = `http://127.0.0.1:${server.address().port}`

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
const outdir = process.argv[2] ?? '/tmp/probe'
await mkdir(outdir, { recursive: true })

const W = Number(process.argv[3] ?? 1440)
const H = Number(process.argv[4] ?? 900)
const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })
const page = await ctx.newPage()
await page.goto(base + '/', { waitUntil: 'networkidle' })

// Walk down the page in viewport-sized steps, reporting any prose block that is
// on screen but invisible -- the failure mode a full-page screenshot shows as a
// blank band and that no type check or build can see.
const total = await page.evaluate(() => document.documentElement.scrollHeight)
const vh = H
for (let y = 0, i = 0; y < total; y += vh, i++) {
  await page.evaluate((yy) => window.scrollTo(0, yy), y)
  await page.waitForTimeout(450)
  const report = await page.evaluate(() => {
    const out = []
    for (const el of document.querySelectorAll('section p, section h2')) {
      const r = el.getBoundingClientRect()
      if (r.bottom < 0 || r.top > window.innerHeight) continue
      const cs = getComputedStyle(el)
      const op = parseFloat(cs.opacity)
      let p = el.parentElement, eff = op
      while (p && p !== document.body) { eff *= parseFloat(getComputedStyle(p).opacity); p = p.parentElement }
      if (eff < 0.5 && el.textContent.trim().length > 30)
        out.push({ text: el.textContent.trim().slice(0, 58), eff: +eff.toFixed(2) })
    }
    return out
  })
  if (report.length) {
    console.log(`  scrollY=${y}:`)
    for (const r of report) console.log(`     opacity ${r.eff}  "${r.text}..."`)
  }
  await page.screenshot({ path: join(outdir, `y${String(i).padStart(2, '0')}.png`) })
}
await browser.close(); server.close()
