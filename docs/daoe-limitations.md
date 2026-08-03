# What DAOE Cannot See

> **Numbers in this document were re-verified on 2026-08-03 against the expanded
> men's corpus.** The authority is [`docs/claims-ledger.md`](claims-ledger.md),
> generated from committed artifacts by `models/build_claims_ledger.py`; quote from
> there, not from prose here.
>
> Corpus now: **1,946 StatsBomb + 1,938 Wyscout games, 6,342,340 SPADL actions**.
> The backbone is **fitted on 1,517 Big-5 2015/16 matches** and scores the rest
> without having seen it. Published cohort **679**
> (Premier League 336,
> La Liga 343).
>
> Reliability is now measured at the **season grain and scoped to the published
> cohort**. It was previously measured per player over the whole corpus, which
> interleaved a player's Big-5 2015/16 matches with World Cup 2018-2024 and Indian
> Super League 2021/22 matches in the same odd/even halves.


Written during Phase 4. This document exists because the honest limitation of event-based
defensive metrics is large enough that burying it in a footnote would be misleading.

## The blind spot, stated plainly

**Event data records defensive *actions*, not defensive *positioning*.**

A centre-back who reads a through-ball and stands in the passing lane so the pass is never
attempted generates **no event**. He earns no pressure, no interception, no tackle — and therefore
no DAOE credit. A less positionally sound defender who lets the pass happen and then makes a
recovery *does* generate an event, and is rewarded for it.

DAOE, like every public event-based defensive metric, systematically favours the second player.

This is not a defect we introduced and it is not one we can fix with this data. It is a property
of the entire class of metric, shared by tackles-and-interceptions counts, by PPDA, and by every
"defensive actions" leaderboard published anywhere.

## Why this matters more for DAOE than for PAOE

PAOE measures progression, and progression is intrinsically an action: the ball moves or it does
not. The event record is close to complete for the thing being measured.

Defending is different. A large share of good defending is **the absence of an event** — the pass
not played, the run not made, the shot not taken. DAOE measures the visible residue of defensive
work and calls it defensive work.

Concretely, three things DAOE will get wrong:

1. **Positionally excellent, low-volume defenders are underrated.** A deep-lying centre-back on a
   dominant team who is rarely required to act will rank low, and that low rank carries no
   information about their quality.
2. **High-volume defenders on bad teams are flattered**, even after conditioning on team style.
   The expectation model absorbs some of this — that is what the PPDA, block-height and
   possession-share features are for — but it cannot absorb what it cannot observe.
3. **Defensive *errors* are invisible.** Being dribbled past is recorded (`Dribbled Past`, 32,712
   events), but being out of position so that no duel occurs is not.

## The mini-study we planned, and why it is not here

`project.md` §6 proposed a timeboxed study using **SkillCorner's open broadcast tracking data**
(MIT-licensed) to estimate what share of defensive influence occurs with no nearby event — turning
the disclaimer into a measurement.

**That study has not been done, and this document says so rather than implying otherwise.**

The reason is scope, not difficulty. The available SkillCorner open dataset ships **10 matches of
2024/25 Australian A-League** — a different competition, a different era and a different tactical
context from the Big-5 2015/16 corpus DAOE is built on. A number derived from it would quantify
*something*, but not the blind spot in *this* metric, and presenting it as though it did would be
worse than presenting nothing.

**What would actually answer the question**, for whoever picks this up:

1. Take a tracking dataset with synchronised event data for the same matches.
2. For each defensive-team player, sample their positions at fixed intervals during opponent
   possession.
3. Classify each sample by whether an event credited to that player occurs within a short window
   and a small radius.
4. Report the share of time a defender is in a position plausibly influencing play — say, within
   5 m of the ball carrier's passing options — while generating **no** event.

That share is the fraction of defensive work DAOE is structurally blind to. A rough figure is
worth far more than a precise one on the wrong competition.

## How to read DAOE given all this

- **DAOE measures defensive *volume* over expectation, conditioned on role, league and team style.**
  It does not measure defensive *quality*, and the two are not the same.
- A high DAOE is strong evidence a player does a lot of visible defensive work relative to
  comparable players in comparable situations. **A low DAOE is weak evidence of anything.**
- The metric is most trustworthy for comparing players in **similar roles at similar teams**, and
  least trustworthy across very different tactical contexts.
- It should never be presented as an overall defensive rating, and the app's methodology page must
  carry this limitation prominently rather than in a footnote.

## What DAOE does do well

The validation battery is in `tests/test_daoe.py` and the numbers are in
`docs/methodology-daoe.md`. In short: it is **more repeatable than PAOE** (split-half r = 0.813
against 0.698), it puts **Kanté 4th of 85** Premier League central midfielders in the season he is
most famous for exactly this, it puts every curated pressing forward in the top quartile, and its
per-league residual bias is 0.10 standard deviations after the league correction.

Those are real properties. They are properties of a **volume** metric, honestly conditioned.
