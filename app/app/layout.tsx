import type { Metadata } from 'next'
import { Archivo, Newsreader, JetBrains_Mono } from 'next/font/google'
import { SiteHeader } from '@/components/SiteHeader'
import { AttributionFooter } from '@/components/AttributionFooter'
import { MotionProvider } from '@/components/MotionProvider'
import './globals.css'

/**
 * Half-Spaces' own three families — deliberately none shared with
 * overexpected.com (Bricolage/Source Serif/JetBrains there; JetBrains survives
 * here only because tabular figures are load-bearing and it is the best open
 * one).
 *
 *   Archivo     display — variable width axis; the brand cut is WIDE (wdth 118)
 *   Newsreader  prose — a news serif with optical sizes, set at text size
 *   JetBrains   every figure, tabular
 *
 * All three are SIL OFL. Self-hosted at build time — next/font issues no
 * runtime request, which this static export requires.
 */
const display = Archivo({
  subsets: ['latin'],
  variable: '--font-archivo',
  axes: ['wdth'],
  display: 'swap',
})

const serif = Newsreader({
  subsets: ['latin'],
  variable: '--font-newsreader',
  style: ['normal', 'italic'],
  display: 'swap',
})

const mono = JetBrains_Mono({
  subsets: ['latin'],
  variable: '--font-jetbrains',
  display: 'swap',
})

export const metadata: Metadata = {
  title: 'Half-Spaces — football, measured against expectation',
  description:
    'Progression and defensive work, measured against a role-and-context ' +
    'expectation rather than a league average. Premier League and La Liga ' +
    '2015/16, built on StatsBomb open data.',
  icons: {
    // The mark: five vertical channels, the two half-spaces filled — one per
    // metric. Inline SVG so the static export ships no extra request.
    icon:
      'data:image/svg+xml,' +
      encodeURIComponent(
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">` +
          `<rect width="32" height="32" fill="#f4f1ea"/>` +
          `<rect x="6.4" y="4" width="6.4" height="24" fill="#ca8a04"/>` +
          `<rect x="19.2" y="4" width="6.4" height="24" fill="#4338ca"/>` +
          `</svg>`
      ),
  },
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      data-theme="light"
      className={`${display.variable} ${serif.variable} ${mono.variable}`}
    >
      <body className="flex min-h-screen flex-col">
        <MotionProvider>
          <a
            href="#main"
            className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded focus:bg-ink focus:px-3 focus:py-2 focus:text-paper"
          >
            Skip to content
          </a>
          <SiteHeader />
          <main id="main" className="flex-1">
            {children}
          </main>
          <AttributionFooter />
        </MotionProvider>
      </body>
    </html>
  )
}
