# IJPAS abstract — trimmed draft, FOR REVIEW

**Not wired into the submission bundle.** `build_submission.py` still emits the
paragraph-collapsed 264-word version. This replaces it on your approval.

Target 150–200 words, secondary-sourced, treated as directive. IMRaD order,
single paragraph, matching observed IJPAS practice (no subheadings).

Revision 2: both cuts you flagged are restored, and both were paid for by
tightening elsewhere rather than by dropping anything else of substance.

---

## Draft (190 words, measured)

Player metrics of the form *actual minus expected* must choose what the
expectation conditions on, and that choice is normally made on model fit. We
build two such metrics from 1,946 matches of public StatsBomb event data and
6,342,340 valued on-ball actions: Progressive Actions Over Expected and
Defensive Actions Over Expected, neither conditioning on player identity.
Conditioning the progression expectation on touch volume and pitch-zone
occupancy raises out-of-fold R² from 0.3963 to 0.5405 while lowering split-half
reliability from 0.6956 to 0.4905; because both are partly caused by being a
good progressor, they subtract a player's own quality from their own baseline, so
we publish the worse-fitting model. Fitting the possession-value backbone on one
competition rather than seven is indistinguishable in aggregate on 303 held-out
matches, but calibration within regime is not: both arms price a lower-standard
league at 0.8157 and 0.8259 of observed scoring and 0.6664 and 0.6921 of observed
conceding, so pooling that league into training does not repair it. An aggregate
score was insensitive to a one-third conceding error under either choice. Half
the published cohort, 337 of 679 players, is not measurably different from its
own baseline.

---

## What changed from revision 1

**Cut #1 restored in full.** "Half the published cohort, 337 of 679 players, is
not measurably different from its own baseline." The sentence standing between
this abstract and a reader over-trusting a ranked table.

**Cut #2 reversed, not compressed.** Conceding is back with both arms' figures
(0.6664 and 0.6921) alongside scoring. Your reasoning is the correct one and I
had it backwards: reporting only 0.8157 would move a reader from "this
generalises badly, worst on conceding" to "this generalises somewhat
imperfectly." That is not a safe trim, it is understating a result, and it mutes
the exact divergence the held-out design exists to expose. The closing sentence
now names the severity explicitly — "a one-third conceding error" — because
0.6664 is 33% short of calibration and a reader should not have to compute that.

**Paid for by tightening, not by further cuts.** 14 words reclaimed:

| Before | After | Saved |
|---|---|---|
| "neither of which conditions on player identity" | "neither conditioning on player identity" | 3 |
| "because touch volume and zone occupancy are partly caused by" | "because both are partly caused by" | 4 |
| "conditioning on them subtracts … and we therefore publish" | "they subtract … so we publish" | 4 |
| "Separately, fitting … rather than pooling seven" | "Fitting … rather than seven" | 3 |

Net effect: 176 → 190 words, both restorations included, nothing else lost.

## Still protected

All six load-bearing items from revision 1 survive: both directions of the
bad-control trade with all four numbers, the causal mechanism, the decision to
publish the worse-fitting model, "indistinguishable in aggregate", "pooling does
not repair it", and both arms' calibration figures — now on both targets.

## Still cut, and I am content with these

| Cut | Why it is safe |
|---|---|
| DAOE split-half 0.8201 and its raw-rate ceiling | Reported in Validation. Does not change how any finding reads. |
| AUC deltas (+0.00127, −0.00029) | "Indistinguishable in aggregate" is the claim; the numbers are in the Generalisation section. |
| "We report a season-attribution defect and a process failure of our own" | Both are reported in full in Limitations. Losing the signpost does not soften either disclosure. |

## Verification

190 words, measured on the draft text rather than estimated. Ten words of
headroom remain against the 200 ceiling. Every decimal — 0.3963, 0.4905, 0.5405,
0.6956, 0.8157, 0.8259, 0.6664, 0.6921 — traces to `docs/claims-ledger.md` and is
unchanged from the canonical manuscript. On approval this goes into the IJPAS
build and the drift checker runs over the compiled PDF like the other four
documents.
