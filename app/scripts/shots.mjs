/**
 * Screenshot + measurement helper for the design-iteration loop.
 *
 * Deliberately separate from verify.mjs: that file is a pass/fail gate and must
 * stay cheap to run, while this one produces artifacts a human (or I) look at.
 *
 *   node scripts/shots.mjs <outdir> [route ...]
 */
import { createRequire } from 'node:module'
import { createServer } from 'node:http'
import { readFile, mkdir, readdir, stat } from 'node:fs/promises'
import { join, extname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { homedir } from 'node:os'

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
  console.error('playwright not resolvable')
  process.exit(2)
}

const ROOT = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'out')
const TYPES = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
}

async function serve() {
  const server = createServer(async (req, res) => {
    // Strip the query/hash by hand: `new URL(...).pathname` percent-encodes the
    // space in this repo's directory name and every route 404s. That defect
    // silently made an entire earlier QA run test the error page.
    let p = decodeURIComponent(req.url.split('?')[0].split('#')[0])
    if (p.endsWith('/')) p += 'index.html'
    if (!extname(p)) p += '.html'
    try {
      const buf = await readFile(join(ROOT, p))
      res.writeHead(200, { 'content-type': TYPES[extname(p)] ?? 'application/octet-stream' })
      res.end(buf)
    } catch {
      res.writeHead(404, { 'content-type': 'text/html' })
      res.end('<h1>404</h1>')
    }
  })
  await new Promise((r) => server.listen(0, r))
  return { server, base: `http://127.0.0.1:${server.address().port}` }
}

const outdir = process.argv[2] ?? '/tmp/shots'
const routes = process.argv.slice(3).length ? process.argv.slice(3) : ['/']
await mkdir(outdir, { recursive: true })

const { server, base } = await serve()
// Same discovery verify.mjs uses: the installed headless shell, newest build.
async function browserExecutable() {
  const cache = join(homedir(), 'Library/Caches/ms-playwright')
  const dirs = (await readdir(cache).catch(() => []))
    .filter((d) => d.startsWith('chromium_headless_shell-'))
    .sort((a, b) => Number(b.split('-')[1]) - Number(a.split('-')[1]))
  for (const d of dirs) {
    const exe = join(cache, d, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell')
    if (await stat(exe).then(() => true, () => false)) return exe
  }
  return undefined
}
const browser = await chromium.launch({ executablePath: await browserExecutable() })

const VIEWPORTS = [
  ['desktop', 1440, 900],
  ['mobile', 390, 844],
]

for (const route of routes) {
  for (const [name, width, height] of VIEWPORTS) {
    const ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 2 })
    const page = await ctx.newPage()
    await page.goto(base + route, { waitUntil: 'networkidle' })
    const slug = route === '/' ? 'home' : route.replace(/\W+/g, '-').replace(/^-|-$/g, '')
    const m = await page.evaluate(() => ({
      pageHeight: document.documentElement.scrollHeight,
      viewport: window.innerHeight,
    }))
    console.log(
      `  ${slug.padEnd(12)} ${name.padEnd(8)} ${m.pageHeight}px / ${m.viewport}px = ` +
        `${(m.pageHeight / m.viewport).toFixed(1)} screens`
    )
    await page.screenshot({ path: join(outdir, `${slug}-${name}-full.png`), fullPage: true })
    await page.screenshot({ path: join(outdir, `${slug}-${name}-top.png`) })
    await ctx.close()
  }
}

await browser.close()
server.close()
