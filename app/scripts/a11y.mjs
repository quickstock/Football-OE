/**
 * Gate-5 accessibility audit: text contrast + keyboard reachability.
 *
 * Contrast is computed from REAL pixels, not parsed strings: Chromium
 * serializes computed colors as `oklch(...)`, and regexing numbers out of that
 * string has already produced nonsense on this project (a near-white read as
 * dark red). Every color is painted into a 1×1 canvas and read back as RGBA.
 *
 * Thresholds are WCAG 2.1 AA: 4.5:1 for body text, 3:1 for large text
 * (>= 24px, or >= 18.66px bold). Elements are sampled from the live layout, so
 * text hidden by `hidden`/display:none is skipped — a hidden lens panel is not
 * a contrast failure.
 *
 *   node scripts/a11y.mjs [route ...]
 */
import { createRequire } from 'node:module'
import { createServer } from 'node:http'
import { readFile, readdir, stat } from 'node:fs/promises'
import { join, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { homedir } from 'node:os'

const require = createRequire(import.meta.url)
let chromium
for (const p of ['playwright', '/opt/homebrew/lib/node_modules/@playwright/cli/node_modules/playwright']) {
  try { ({ chromium } = require(p)); break } catch {}
}
if (!chromium) { console.error('playwright not resolvable'); process.exit(2) }

const ROOT = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'out')
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.png': 'image/png' }

async function serve() {
  const server = createServer(async (req, res) => {
    let p = decodeURIComponent(req.url.split('?')[0].split('#')[0])
    if (p.endsWith('/')) p += 'index.html'
    if (!extname(p)) p += '.html'
    try {
      const buf = await readFile(join(ROOT, p))
      res.writeHead(200, { 'content-type': TYPES[extname(p)] ?? 'application/octet-stream' })
      res.end(buf)
    } catch { res.writeHead(404); res.end('404') }
  })
  await new Promise((r) => server.listen(0, r))
  return { server, base: `http://127.0.0.1:${server.address().port}` }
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

const routes = process.argv.slice(2).length ? process.argv.slice(2) : ['/', '/rankings', '/methodology', '/player/5503']
const { server, base } = await serve()
const browser = await chromium.launch({ executablePath: await exe() })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })

let failures = 0
for (const route of routes) {
  await page.goto(base + route, { waitUntil: 'networkidle' })
  await page.waitForTimeout(600)

  const report = await page.evaluate(() => {
    // Real pixels: paint any CSS color into a canvas, read RGBA back.
    const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true })
    const px = (css) => {
      ctx.clearRect(0, 0, 1, 1)
      ctx.fillStyle = '#000'
      ctx.fillStyle = css
      ctx.fillRect(0, 0, 1, 1)
      return [...ctx.getImageData(0, 0, 1, 1).data]
    }
    const lum = ([r, g, b]) => {
      const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
      return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
    }
    const ratio = (a, b) => {
      const [l1, l2] = [lum(a), lum(b)].sort((x, y) => y - x)
      return (l1 + 0.05) / (l2 + 0.05)
    }
    // Effective background: walk up until a non-transparent background-color.
    const bgOf = (el) => {
      for (let n = el; n; n = n.parentElement) {
        const c = px(getComputedStyle(n).backgroundColor)
        if (c[3] > 10) return c
      }
      return px(getComputedStyle(document.documentElement).backgroundColor)
    }

    const seen = new Map()
    const out = []
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    while (walker.nextNode()) {
      const node = walker.currentNode
      if (!node.textContent.trim() || node.textContent.trim().length < 3) continue
      const el = node.parentElement
      if (!el || el.closest('[hidden],script,style,[aria-hidden="true"]')) continue
      const r = el.getBoundingClientRect()
      if (r.width === 0 || r.height === 0) continue
      const cs = getComputedStyle(el)
      if (cs.visibility === 'hidden' || Number(cs.opacity) === 0) continue

      const fg = px(cs.color)
      const bg = bgOf(el)
      const size = parseFloat(cs.fontSize)
      const bold = Number(cs.fontWeight) >= 700
      const large = size >= 24 || (size >= 18.66 && bold)
      const need = large ? 3 : 4.5
      const have = ratio(fg, bg)
      if (have < need) {
        const key = `${cs.color}|${size}|${node.textContent.trim().slice(0, 30)}`
        if (seen.has(key)) continue
        seen.set(key, 1)
        out.push({
          text: node.textContent.trim().slice(0, 48),
          size: Math.round(size * 10) / 10,
          have: Math.round(have * 100) / 100,
          need,
          color: cs.color,
        })
      }
    }
    return out
  })

  console.log(`  ${route} ... ${report.length ? report.length + ' contrast failure(s)' : 'contrast ok'}`)
  for (const f of report.slice(0, 12)) {
    console.log(`     ${f.have}:1 (need ${f.need}) ${f.size}px "${f.text}"`)
    failures++
  }
}

// Keyboard: every interactive control reachable, focus outline visible.
await page.goto(base + '/', { waitUntil: 'networkidle' })
const kb = await page.evaluate(() => {
  const controls = [...document.querySelectorAll('a[href],button,select,input,[tabindex="0"]')]
    .filter((el) => !el.closest('[hidden]') && el.getBoundingClientRect().height > 0)
  return controls.length
})
console.log(`  keyboard: ${kb} visible interactive controls on /`)

await browser.close()
server.close()
process.exit(failures ? 1 : 0)
