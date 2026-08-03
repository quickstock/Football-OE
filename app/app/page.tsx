import { Hero } from '@/components/story/Hero'
import { ChapterSurface } from '@/components/story/ChapterSurface'
import { ChapterChain } from '@/components/story/ChapterChain'
import { ChapterGap } from '@/components/story/ChapterGap'
import { ChapterCorridors } from '@/components/story/ChapterCorridors'
import { ChapterFindings } from '@/components/story/ChapterFindings'
import { Transition } from '@/components/story/Transition'
import { GridRule } from '@/components/PitchGrid'
import { meta } from '@/lib/data'

/**
 * Story mode -- the front door.
 *
 * Five chapters, one argument: (1) price the pitch, (2) price one real goal with
 * it, (3) subtract what was already expected, (4) see where value is created,
 * (5) what the model found -- including the two places it is wrong. Then a
 * deliberate ending that hands off to tool mode at /rankings.
 *
 * Chapters 1 and 2 are scroll-driven (sticky canvas, prose sets the pace);
 * 3-5 are reader-driven (toggles and tabs). That split is intentional: the
 * first two build ONE object each, which scroll does well, while the last
 * three answer questions the reader chooses between, which scroll does badly.
 *
 * Nothing from tool mode is imported here, so its chart code never enters this
 * bundle.
 */
export default function StoryPage() {
  const season = meta.corpus.season.replace(/\/\d{2}(\d{2})$/, '/$1')

  return (
    <>
      <Hero eyebrow={`Premier League + La Liga · ${season} · StatsBomb open data`} />
      <GridRule className="mx-auto max-w-7xl" />
      <ChapterSurface />
      <ChapterChain />
      <ChapterGap />
      <ChapterCorridors />
      <ChapterFindings />
      <Transition />
    </>
  )
}
