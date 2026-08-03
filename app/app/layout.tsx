import type { Metadata } from 'next'
import { Bricolage_Grotesque, Source_Serif_4, JetBrains_Mono } from 'next/font/google'
import { SiteHeader } from '@/components/SiteHeader'
import { AttributionFooter } from '@/components/AttributionFooter'
import { MotionProvider } from '@/components/MotionProvider'
import { meta } from '@/lib/data'
import './globals.css'

/**
 * The same three families Basket OE uses, so the two properties read as one
 * body of work: Bricolage Grotesque for display, Source Serif 4 for prose,
 * JetBrains Mono for every figure.
 *
 * Self-hosted at build time — next/font issues no runtime request, which this
 * static export requires.
 */
const display = Bricolage_Grotesque({
  subsets: ['latin'],
  variable: '--font-bricolage',
  display: 'swap',
})

const serif = Source_Serif_4({
  subsets: ['latin'],
  variable: '--font-source-serif',
  display: 'swap',
})

const mono = JetBrains_Mono({
  subsets: ['latin'],
  variable: '--font-jetbrains',
  display: 'swap',
})

export const metadata: Metadata = {
  title: 'Football OE — Over Expected',
  description: meta.corpus.description,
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
