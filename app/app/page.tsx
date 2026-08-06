import { Hero } from '@/components/story/Hero'
import { ChapterPrice } from '@/components/story/ChapterPrice'
import { ChapterChain } from '@/components/story/ChapterChain'
import { ChapterGap } from '@/components/story/ChapterGap'
import { ChapterCorridors } from '@/components/story/ChapterCorridors'
import { ChapterFindings } from '@/components/story/ChapterFindings'
import { Transition } from '@/components/story/Transition'

/**
 * Story mode -- the front door.
 *
 * Five chapters, one argument: (1) price the pitch, (2) price one real goal with
 * it, (3) subtract what was already expected, (4) see where value is created,
 * (5) what the model found, including the two places it is wrong, and (6) the
 * regime where the pricing model itself stops working. Then a deliberate ending
 * that hands off to tool mode at /rankings.
 *
 * ONE section is scroll-driven: chapter 1, the xT surface, where a single object
 * builds and there is nothing to choose between. Everything else is reader-driven
 * -- step controls, toggles and tabs. That is a deliberate reversal: the page
 * previously spent 764vh, nearly eight screens, on two scroll-driven chapters
 * before a reader could touch anything. It now spends 180vh, and the chapter that
 * lost its scroll gained resolution rather than losing content -- twelve actions
 * stepped individually where scroll could only afford five grouped beats.
 *
 * Nothing from tool mode is imported here, so its chart code never enters this
 * bundle.
 */
export default function StoryPage() {
  return (
    <>
      <Hero />
      <ChapterPrice />
      <ChapterChain />
      <ChapterGap />
      <ChapterCorridors />
      <ChapterFindings />
      <Transition />
    </>
  )
}
