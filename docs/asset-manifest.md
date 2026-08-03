# Asset manifest

> Required by `claude-code-redesign-prompt.md` §Assets. Everything the site needs
> from outside the repo, what it is for, and where to get it. Kevin sources; I integrate.

## Short version

**Nothing needs buying, and nothing needs sourcing.** The one line item that would
have cost money (a licensed display face) is solved with a free variable font. The
manifest below is therefore mostly a record of what was *considered and rejected*,
so the decisions are not silently revisited later.

## 1. Typefaces — all free, all already installed

| Face | Role | Licence | Cost | Source |
|---|---|---|---|---|
| **Archivo** (variable, `wdth` 62–125 · `wght` 100–900) | Display / headlines | SIL Open Font License 1.1 | Free | Google Fonts, via `next/font/google`. Already wired. |
| **Inter** (variable) | Body prose | SIL OFL 1.1 | Free | Same. |
| **JetBrains Mono** (variable) | All figures, labels, axes | SIL OFL 1.1 | Free | Same. |

**Why Archivo and not a purchase.** The brief asked me to name a licensed face, its
cost, and one free alternative. The paid recommendation would have been **Druk**
(Commercial Type, ~$500–600 for the two web styles this design needs). Kevin ruled
out paid, and Archivo covers the requirement honestly rather than as a downgrade:
its variable width axis narrows to `wdth 78` for the condensed poster headlines that
carry the sports-editorial weight, and opens back out for text, from one file. That
width axis is the specific thing you normally pay for. **No purchase is outstanding.**

Note for anyone touching `layout.tsx`: `axes: ['wdth']` is required on the Archivo
import. Without it `next/font` subsets to the weight axis only, every
`font-variation-settings: 'wdth'` in the CSS silently stops doing anything, and the
display type quietly reverts to normal width.

## 2. Imagery — none, deliberately

No player photography, no match photography, no club badges, no stock. Agreed with
the brief's position and worth restating as a design decision rather than a
limitation: the identity is built from typography, the pitch geometry, and the data.

The FC Porto Memorial reference earns its weight from archive photography it owns.
This site's equivalent weight comes from the vanilla ground, condensed display type
at scale, and the xT surface itself, which is a genuinely striking object and is
already the hero. Adding stock imagery would make it look *more* generic, not less.

**Consequence:** no `og:image` from photography either. The social card should be
generated from the pitch surface + wordmark at build time. Not yet built; flagged for
the hardening pass.

## 3. Logos — one, already in the repo

| Asset | Purpose | Status |
|---|---|---|
| StatsBomb wordmark (`app/public/statsbomb-logo.png`, 5885×943 PNG) | Licence obligation: their terms require crediting the brand and using their logo on published analysis | **Already committed**, rendered in the footer on every page |

Sourced from `hudl/open-data`'s own `img/` directory, which is the asset StatsBomb
publishes for this purpose. Not hotlinked; the site makes no external requests.

## 4. Sound — none

Considered and rejected. The brief invited a specific argument for one subtle
interaction sound; I do not have one worth the cost. The only candidate moment was
the xT surface completing its build, and a sound there would fire on scroll, which
is exactly the case where audio annoys rather than rewards. Ambient audio on a stats
site is a mistake and I am not going to argue otherwise.

## 5. Video — none

No background loop. The one place a loop was tempting is the hero, and the ghost
pitch grid already does that job without a download, without a licence question, and
without a decode cost on a phone.

## 6. Favicon and app icons — outstanding, generated not sourced

| Asset | Spec | Plan |
|---|---|---|
| Favicon | 32×32 and 180×180 | Generate from the pitch-grid motif: a 4-cell corner of the value surface, inked in PAOE blue on vanilla. No external source needed. |
| `og:image` | 1200×630 | Generate at build time from the surface + wordmark. |

Both are code, not purchases. Scheduled for the hardening pass rather than the design
steps, so they are recorded here as open rather than done.

## Anything Kevin needs to do

Nothing. This manifest exists to confirm that, and to record the Druk decision so it
does not get re-litigated.
