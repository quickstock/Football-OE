import type { Metadata } from 'next'
import { RankingsBoard } from '@/components/tool/RankingsBoard'
import { rankings } from '@/lib/data'

export const metadata: Metadata = {
  title: 'Rankings — Football OE',
  description:
    'Every qualified Premier League and La Liga player, 2015/16, on progression and defensive volume over expected, with 90% intervals.',
}

/**
 * Tool mode. The board owns its own controls and chrome, after Basket OE's
 * leaderboard, so this route is just the mount point.
 */
export default function RankingsPage() {
  return <RankingsBoard rows={rankings} />
}
