# Findings exploration — what the published rankings actually say

**Task:** exploratory analysis for the metrics-paper reframe. Read-only. The paper,
the pipeline and every artifact are untouched.

**Source and method.** Everything below is computed from `app/data/rankings.json`
as committed (679 player-seasons, PL + La Liga 2015/16, ≥900 minutes) at the
player-season grain, over exactly those 679 rows unless a narrower scope is
stated. Raw rates are `actual / minutes × 90` from the exported season totals —
the same linear transform the pipeline uses. Where a number already exists in
`docs/claims-ledger.md` I cite the claim ID; every other number is **computed for
this exploration** and marked ⊕. Correlations are Pearson unless noted; Spearman
was computed alongside and never disagrees in sign or rough size.

**Constraint discipline.** PAOE is compared only within position group (the
winger under-prediction is a documented defect — ledger X2/X4 territory); DAOE
only within competition. "High/low" claims are only made where the 90% interval
excludes zero, and that status is printed next to every named player.

Cross-checks against the ledger before anything else: intervals containing zero
= 679 − 342 ⊕ = **337** (matches P7 exactly); Kanté reproduces at **4th of 85**
PL central midfielders, +10.58 [+8.36, +12.92] (matches T5/T6/T7).

---

## 0. First, a defect, not a finding: two leaked team labels

`team_name` leaks across competitions for players who appear elsewhere in the
corpus. Two of 679 published rows are visibly wrong ⊕:

| Player | Published row | Shown team | Actual 2015/16 club |
|---|---|---|---|
| Mateo Kovačić | La Liga, 1,101 min, 25 matches | **Croatia** (team_id 785) | Real Madrid |
| Hernán Santana | La Liga, 973 min, 18 matches | **NorthEast United** (his 2021/22 ISL club) | Las Palmas |

The minutes, matches and competition on both rows are correct La Liga figures;
only the label is wrong. The mechanism is almost certainly dominant-team-by-
minutes computed over the player's whole corpus footprint rather than within the
row's own competition-season — the same shape as the Zárate season-attribution
defect, surviving in the team field. A same-league mislabel (mid-season transfer
within PL/LL) would be invisible to this scan; the two visible cases are the
only ones whose team never plays in the published leagues.

**No ledger-cited value involves `team_name`, so the paper is unaffected.** This
should be fixed in the exporter after the paper decision is made, not during a
read-only task. Flagged here so it doesn't ship in any figure built from team
labels.

---

## 1. Progression and defensive volume are independent skills — and the two-way player is exactly as rare as multiplication says

**Claim.** Within every outfield position group, a player's progression over
expected tells you almost nothing about their defensive volume over expected.
The two metrics are not two views of "good"; they are orthogonal axes, and the
celebrated two-way player is rare for purely arithmetic reasons.

**Numbers ⊕** (within-group correlation, PAOE/90 × DAOE/90):

| Group | n | Pearson | Spearman |
|---|---|---|---|
| CM | 165 | −0.09 | −0.09 |
| W | 132 | −0.17 | −0.16 |
| CF | 82 | −0.05 | −0.08 |
| FB | 126 | +0.07 | +0.04 |
| CB | 124 | **+0.27** | +0.25 |
| GK | 50 | +0.58 | +0.61 |

The joint tail is the cleanest statement. If the two were independent, the
chance of clearing the 90th percentile on both (PAOE within group, DAOE within
league) would be 1%, i.e. ~6.8 of 679 players. **Observed: 7.** At the 80th:
expected 27.2, observed 31. At the 75th: expected 42.4, observed 44. The joint
distribution *is* the product of the marginals, to within noise.

The seven who clear both bars, every one CI-clean on both metrics ⊕:

| Player | Team | Pos | PAOE/90 | DAOE/90 |
|---|---|---|---|---|
| Aaron Ramsey | Arsenal | CM | +0.074 (p94) | +8.56 (p98) |
| Cesc Fàbregas | Chelsea | CM | +0.208 (p100) | +4.41 (p92) |
| Dani Alves | Barcelona | FB | +0.066 (p95) | +7.12 (p94) |
| Filipe Luís | Atlético | FB | +0.062 (p97) | +4.32 (p90) |
| Dani Parejo | Valencia | CM | +0.053 (p91) | +5.43 (p94) |
| Dani Ceballos | Real Betis | CM | +0.067 (p90) | +6.05 (p92) |
| Daley Blind | Man United | CB | +0.048 (p99) | +6.63 (p96) |

And the mirror image — the specialists, where **both** sides of the split clear
their intervals ⊕: Messi (PAOE +0.336 [+0.251,+0.423], p100 of wingers; DAOE
−10.87 [−12.41,−9.32], p1 of La Liga), Özil (+0.105 / −5.98), Hazard (+0.149 /
−8.21), Agüero (+0.113 / −6.74), Modrić (+0.098 / −5.09), Barkley (+0.102 /
−6.01); and in the other direction Saúl (PAOE −0.058 CI<0, DAOE +9.19 p99),
Raúl García (−0.083 / +8.37), Azpilicueta (−0.025 / +5.18).

**Confidence: high.** Every named figure is CI-clean on both sides. The
correlations barely move under minutes cutoffs (CM: −0.09 at ≥900, −0.14 at
≥1350, −0.10 at ≥1800, −0.18 at ≥2250 ⊕). The independence arithmetic is not
driven by any handful of players — it holds at three different thresholds. The
two real deviations from zero are themselves interpretable: centre-backs
correlate mildly (+0.27 — the ball-playing defender and the busy defender
overlap), and goalkeepers strongly (+0.58 — the sweeper-keeper does more of
both), though the GK group is where both metrics discriminate worst (§4).

**Football interest: genuine.** "Press-and-progress in one player is a 1%
commodity, here are the seven from 2015/16, and here is Messi priced as the
purest specialist in either league" is a football sentence, not a methods
sentence. It also has a market implication a reader can use: two-way ability
should be priced as the product of two scarce skills, because that is what it is.

---

## 2. The 2015/16 DAOE list reads like a prospective scouting list for the pressing era

**Claim.** Ranked by defensive volume over expected, the 2015/16 season
surfaces — at the time, mostly unheralded — the players the pressing era was
about to make expensive. Reputation is Kevin's judgment to apply; the numbers
are below.

**Premier League DAOE/90 top 5 ⊕** (within-league, all CIs exclude zero):

| # | Player | Team | DAOE/90 [90% CI] |
|---|---|---|---|
| 1 | Roberto Firmino | Liverpool | +14.04 [+10.49, +17.91] |
| 2 | Jordan Ayew | Aston Villa | +12.90 [+10.01, +16.14] |
| 3 | Idrissa Gana Gueye | Aston Villa | +12.59 [+10.01, +15.45] |
| 4 | Joshua King | Bournemouth | +11.83 [+8.39, +15.31] |
| 5 | Valon Behrami | Watford | +11.30 [+8.01, +15.05] |

Among PL central midfielders specifically: Firmino, Gueye, Behrami, **Kanté**
(4th, +10.58 [+8.36, +12.92] — ledger T5/T6), Lucas Leiva, Dele Alli.

La Liga's top five ⊕: Carmona (Sporting Gijón, +13.81), Cartabia (Deportivo,
+11.62), Cristóforo (Sevilla, +11.20), Correa (Atlético, +10.71), **Casemiro**
(Real Madrid, +10.28 [+7.93, +12.92]) — Casemiro's first full Madrid season,
the year before he was undroppable.

What makes this more than a leaderboard: the context of who these players were
in May 2016. Firmino was six months into Klopp and not yet anyone's idea of the
best presser in football. Gueye was at relegated Aston Villa — Everton bought
him that summer, and the metric has him 2nd in the league while playing for its
worst team. Kanté is the season everyone already concedes. The candidate
headline: **the metric, computed only from 2015/16 events, ranks highly the
players the market subsequently repriced for exactly this skill — several of
them at relegated or bottom-half clubs where raw reputation machinery wasn't
looking.**

**Confidence: high on the numbers, medium on the story.** All CIs comfortably
exclude zero and the intervals of the top group overlap each other (so "1st vs
3rd" is not defensible, "top-of-league" is). The *story* requires the
reputation/what-happened-next framing, which is checkable football history but
is editorial judgment, not artifact. Also mandatory framing: DAOE is defensive
**volume** over expected, not defensive quality — the paper's own limitation.
That caveat is actually friendly to this finding: volume-above-context is
precisely what pressing systems buy.

**Football interest: the highest in this report,** if Kevin confirms the
before/after reputations read as told.

---

## 3. The adjustment splits Barcelona rather than deflating it

**Claim.** The expectation strips the shirt, not the team's style points. The
biggest negative rank-movers in the cohort are possession-giant regulars —
while their own teammates hold or gain — and Barcelona still posts the highest
minutes-weighted team PAOE in either league. The metric discriminates *within*
the same jersey.

**Numbers ⊕.** Biggest raw→adjusted rank falls, PAOE within group:

| Player | Group | Raw rank → PAOE rank | PAOE/90 [90% CI] |
|---|---|---|---|
| Sergio Busquets | CM | #39 → #154 of 165 | −0.063 [−0.091, −0.035] CI<0 |
| Ivan Rakitić | CM | #18 → #118 | −0.029 [−0.076, +0.019] spans 0 |
| Sergi Roberto | CM | #48 → #142 | −0.050 [−0.083, −0.017] CI<0 |
| Jérémy Mathieu | CB | #27 → #122 of 124 | −0.061 [−0.076, −0.046] CI<0 |
| Raphaël Varane | CB | #51 → #117 | −0.042 [−0.059, −0.026] CI<0 |
| Cristiano Ronaldo | W | #62 → #131 of 132 | −0.086 [−0.125, −0.047] CI<0 |

Meanwhile the same shirts, same season: Messi +0.336 (p100), Neymar +0.160,
Mascherano +0.051 CI>0 (raw #1 CB *and* adjusted #1), Alves both-metrics elite;
Madrid's Marcelo +0.146 (top FB in the cohort), Kroos-adjacent CMs unlisted but
James Rodríguez +0.140. Team-level, minutes-weighted mean PAOE ⊕: **Barcelona
+0.048 (highest of all 40 clubs), Real Madrid +0.027, Liverpool +0.024** — and
at the other end Manchester United **−0.020** (7 of 17 qualified players CI<0,
the most deflated big club in the cohort; van Gaal's possession-without-
progression season, priced).

The rank-gainers are the mirror: M'Vila and Fletcher (Sunderland, West Brom)
into the top-30 CMs with CIs clear of zero, three Sunderland wingers, West
Brom's centre-backs — players producing ordinary raw counts in teams that gave
them nothing.

**Confidence: high for the named CI-clean cases; medium as a general pattern**
(the mover lists concentrate in a few clubs by construction — extreme contexts
produce extreme adjustments). The Busquets and Ronaldo rows specifically need
the honest frame: PAOE measures possession-value added by moving the ball >5m
toward goal, above role-and-context expectation. "Busquets progressed less than
a Barcelona midfielder was expected to" is what the number says; whether that
indicts him or describes his job is exactly the conversation the paper should
have in the open. Manchester United reading −0.020 as a team is the same
number's aggregate form and matches how that season was watched.

**Football interest: genuine,** and it doubles as the validation exhibit — it
answers "doesn't this just reward playing for Barcelona?" with "no: half of
Barcelona is below its own bar, CI-clean."

---

## 4. Where the metrics discriminate — and where they say nothing

**Claim.** DAOE separates attackers and midfielders far better than defenders,
and neither metric can tell goalkeepers apart.

**Numbers ⊕** (share of 90% CIs excluding zero, by group):

| Group | n | PAOE CI≠0 | DAOE CI≠0 |
|---|---|---|---|
| CM | 165 | 57% | 69% |
| CF | 82 | 48% | 68% |
| W | 132 | 49% | 66% |
| CB | 124 | 52% | 56% |
| FB | 126 | 49% | 53% |
| GK | 50 | 36% | 36% |

Cohort-wide: 342/679 PAOE intervals exclude zero (the ledger's 337-contain-zero,
P7, from the other side) and 411/679 for DAOE ⊕. The goalkeeper row also
explains a spectacular mover pattern: keepers occupy the bottom of both leagues'
*raw* defensive tables (#310–#324 of ~340) and jump ~200 rank places once the
expectation knows their role — Ruddy, Butland, and three La Liga keepers land
mid-table with CI>0 ⊕. Correct behaviour, but the honest conclusion is that a
50-keeper cohort mostly sits inside its own noise, on both metrics.

**Confidence: high (it's a census, not an estimate). Football interest: modest**
— this is mostly "what the tool can and cannot do," i.e. methods material worth
one table in a metrics paper, plus one honest sentence: full-backs and keepers
are where these metrics are least informative.

---

## 5. The two leagues are statistically indistinguishable — a null worth printing

**Claim.** PL and La Liga 2015/16 differ in nothing this pipeline measures at
the player level: not raw progression (mean 0.155 per 90 in both ⊕), not raw
defensive volume (28.5 vs 29.1 ⊕), not the adjusted spreads (PAOE sd 0.046 vs
0.047; DAOE sd 4.69 vs 4.40 ⊕), not the tails (p10/p90 within a hair). The
within-group PAOE means differ by ≤0.016 everywhere, with the winger offset
(+0.018) identical in both leagues — the documented defect, not a league
effect.

**Confidence: high. Football interest: mild but real** — "the leagues play
differently" is folk wisdom this data declines to support at the
player-distribution level, and a metrics paper benefits from one clean null.
(DAOE's league-mean equality is partly by construction — the model conditions
on competition — but the raw rates and PAOE are not, and they match anyway.)

---

## 6. Smaller things, noted honestly

- **GK PAOE×DAOE r = +0.58 ⊕** — the sweeper-keeper bundle: keepers who do more
  outside the box do more of both. Footnote material; the group barely
  discriminates (§4).
- **CI-clean positive players are spread across clubs** ⊕ (Everton 8, Real
  Madrid 8, Liverpool 6, then a long tail) — no single team drives the
  significant tail, useful against a "team-effect artifact" review objection.
- **Every one of the top-5-by-group PAOE players holds a CI clear of zero** with
  raw-rank context that mostly agrees (raw #1–#15) ⊕ — the adjustment reorders
  the middle of distributions far more than the top, which is what a sane
  adjustment does (the Overexpected paper's Figure 4 point, reproduced in
  football).

---

## Assessment: what could carry the paper

**Findings 1 and 2 together can carry it; either alone is thinner.**

**Finding 1 (independence + the seven + the specialists)** is the structural
headline: it's CI-disciplined, robust to thresholds, arithmetic a reviewer can
verify from the published table, and it says something about football (two-way
ability is a product of two scarce skills, price it accordingly) rather than
about the model. Its weakness alone: "two skills are uncorrelated" can read as
a null dressed up.

**Finding 2 (the pressing-era scouting list)** is the narrative headline: named,
dated, checkable against what the market did next — Firmino, Gueye-at-relegated-
Villa, Kanté, Casemiro in one season's top ranks. Its weakness alone: the
"before the market moved" claim is editorial history, not artifact, and needs
Kevin's sign-off name by name.

The natural paper shape this suggests: *introduce PAOE and DAOE → validate
(reliability, Kanté, calibration — the current methods material demoted to
supporting role) → Finding 1 as the structural result → Finding 2 as the
demonstration that the numbers meant something the market later paid for →
Finding 3 (the Barcelona split, with Busquets and Man United −0.020 stated
plainly) as the discussion's centrepiece exhibit against the obvious objection.*

If only one can lead, lead with **2** and support with 1 — it is the one a
football reader repeats to someone else. And if Kevin's judgment is that the
2015/16 reputations don't read as cleanly as the numbers suggest, the honest
fallback is that **1 + 3 are solid but modest**, and the methods framing was
carrying more of the paper than it seemed — which would itself be a useful
thing to have learned before rewriting it.

**Before any rewrite regardless of direction: fix the team-label leak (§0).**
Two rows, display-only, ledger unaffected — but it is exactly the kind of thing
a referee finds.
