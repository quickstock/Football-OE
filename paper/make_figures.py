"""Generate the manuscript's figures from committed artifacts.

Nothing here is hand-plotted. Every coordinate is read out of an artifact under
models/artifacts/ and then asserted against the value the claims ledger publishes
for it, so an artifact that changes underneath the paper fails this script instead
of silently redrawing a figure that no longer matches the prose.

The ledger's own citations decide the sources:
  Figure 1  paoe_metrics.json + daoe_metrics.json  (out-of-fold R^2)
            validation_metrics.json                (split-half reliability)
  Figure 2  backbone_compare.json                  (calibration_by_regime_by_arm)

Two variants that appear in docs/methodology-paoe.md's four-variant table are NOT
plotted. Variants A, B and D were prototyped once on the pre-expansion 1,551-match
corpus and exist only in that document's prose: they are absent from
paoe_metrics.json, and train_paoe.py's FEATURE_SETS no longer holds their feature
lists, so they cannot be regenerated without inventing one. Plotting them would
put a number on an axis that no committed file can defend, and would also mix two
corpora inside one panel. DAOE supplies a third point that is fully sourced and
carries more of the argument -- it has the highest fit AND the highest reliability
in the set, which is what rules out reading the panel as a fit/reliability law.

    .venv/bin/python paper/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import config  # noqa: E402

HERE = Path(__file__).parent
FIGDIR = HERE / "figures"

# The two series hues carry metric identity across every figure, exactly as they do
# in the web app: PAOE is always the blue, DAOE always the orange. Validated 5/5 by
# the palette checker against a white figure surface -- protan dE 26.6, tritan 32.7,
# normal-vision 35.1. Never nudge either hue without re-running that check.
PAOE = "#005fc6"
DAOE = "#d0440b"
INK = "#141414"
MUTED = "#6b6b6b"
RULE = "#c9c9c9"


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def _bare(ax) -> None:
    """Recessive chrome: the marks carry the figure, the box does not."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _check(label: str, got: float, expected: float, tol: float = 5e-5) -> float:
    """Assert an artifact value against what the ledger publishes for it."""
    if abs(got - expected) > tol:
        raise SystemExit(
            f"STOP: {label} reads {got:.6f} in its artifact but the manuscript and "
            f"docs/claims-ledger.md publish {expected:.6f}. The figure was not "
            f"written. Re-verify the ledger before regenerating."
        )
    return got


def figure1() -> Path:
    """Out-of-fold fit against split-half reliability, one point per feature set.

    The bad-control finding. Reading left to right along the PAOE arrow is the
    whole argument: the better-fitting specification is the less reliable metric.
    DAOE is on the panel because it sits top-right -- best fit and best
    reliability -- which is what stops a reader concluding that fit always costs
    reliability. It does not. Conditioning on quantities the measured skill causes
    is what costs reliability.
    """
    paoe = json.loads(config.PAOE_METRICS_JSON.read_text())
    daoe = json.loads((config.ARTIFACTS_DIR / "daoe_metrics.json").read_text())
    val = json.loads(config.VALIDATION_METRICS_JSON.read_text())
    rel = val["reliability"]["published_cohort"]

    r2_pub = _check("paoe primary R2", paoe["primary"]["out_of_fold"]["r2"], 0.3963, 5e-5)
    r2_opp = _check("paoe opportunity R2", paoe["opportunity"]["out_of_fold"]["r2"], 0.5405, 5e-5)
    r2_dao = _check("daoe primary R2", daoe["primary"]["out_of_fold"]["r2"], 0.6869, 5e-5)
    r_pub = _check("paoe primary split-half", rel["paoe_primary"]["pearson"], 0.6956)
    r_opp = _check("paoe opportunity split-half", rel["paoe_opportunity"]["pearson"], 0.4905)
    r_dao = _check("daoe primary split-half", rel["daoe_primary"]["pearson"], 0.8201)
    ceil_p = _check("paoe raw ceiling", rel["paoe_raw_ceiling"]["pearson"], 0.8652)
    ceil_d = _check("daoe raw ceiling", rel["daoe_raw_ceiling"]["pearson"], 0.9392)
    n_pub = paoe["primary"]["n_features"]
    n_opp = paoe["opportunity"]["n_features"]
    n_dao = daoe["primary"]["n_features"]

    _style()
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    _bare(ax)

    # Ceilings first, so the marks sit over them. A raw rate has no fitted
    # expectation and therefore no R^2, so each is a line across the panel rather
    # than a point on it -- drawing it as a point would invent an x co-ordinate.
    for y, colour, name in ((ceil_p, PAOE, "PAOE"), (ceil_d, DAOE, "DAOE")):
        ax.axhline(y, color=colour, lw=0.7, ls=(0, (4, 3)), alpha=0.55, zorder=1)
        ax.text(0.737, y + 0.012, f"{name} raw-rate ceiling {y:.4f}", va="bottom",
                ha="right", fontsize=7, color=colour)

    # The trade, drawn as the move between the two specifications.
    ax.annotate("", xy=(r2_opp, r_opp), xytext=(r2_pub, r_pub),
                arrowprops=dict(arrowstyle="-|>", color=PAOE, lw=1.1,
                                shrinkA=7, shrinkB=7,
                                connectionstyle="arc3,rad=-0.16"), zorder=2)
    ax.text(0.497, 0.646, "$+0.144$ fit\n$-0.205$ reliability", fontsize=7.5,
            color=PAOE, ha="left", va="center", linespacing=1.35)

    ax.plot([r2_pub], [r_pub], "o", ms=8, color=PAOE, mec="white", mew=1.4, zorder=4)
    ax.plot([r2_opp], [r_opp], "o", ms=8, color="white", mec=PAOE, mew=1.6, zorder=4)
    ax.plot([r2_dao], [r_dao], "s", ms=7.5, color=DAOE, mec="white", mew=1.4, zorder=4)

    ax.annotate(f"PAOE published\n{n_pub} features", (r2_pub, r_pub),
                textcoords="offset points", xytext=(0, 13), ha="center",
                fontsize=7.8, color=INK, linespacing=1.3)
    ax.annotate(f"PAOE opportunity\n{n_opp} features, +touches +zones",
                (r2_opp, r_opp), textcoords="offset points", xytext=(12, 4),
                ha="left", va="center", fontsize=7.8, color=INK, linespacing=1.3)
    ax.annotate(f"DAOE published\n{n_dao} features", (r2_dao, r_dao),
                textcoords="offset points", xytext=(0, -25), ha="center",
                fontsize=7.8, color=INK, linespacing=1.3)

    ax.set_xlabel("Out-of-fold $R^2$ of the expectation model")
    ax.set_ylabel("Split-half reliability of the metric ($r$)")
    ax.set_xlim(0.34, 0.74)
    ax.set_ylim(0.44, 0.99)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.grid(axis="y", color=RULE, lw=0.4, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=6, color=PAOE, mec="white",
               label="published specification"),
        Line2D([], [], marker="o", ls="", ms=6, color="white", mec=PAOE, mew=1.4,
               label="rejected specification"),
        Line2D([], [], ls=(0, (4, 3)), lw=0.7, color=MUTED,
               label="raw-rate reliability ceiling"),
    ], loc="lower left", frameon=False, fontsize=7.2, handletextpad=0.6,
        borderaxespad=0.1, labelspacing=0.45)

    scored = sum(t.expected_matches for t in config.STATSBOMB_TARGETS)
    ax.text(0.0, -0.215, "Every point and both ceilings measured on the "
            f"{scored:,}-match corpus. Blue: progression. Orange: defence.",
            transform=ax.transAxes, fontsize=6.8, color=MUTED)

    FIGDIR.mkdir(exist_ok=True)
    out = FIGDIR / "fig1_badcontrol.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=350)
    plt.close(fig)
    print(f"  fig1_badcontrol      PAOE {r2_pub:.4f}/{r_pub:.4f} -> "
          f"{r2_opp:.4f}/{r_opp:.4f}, DAOE {r2_dao:.4f}/{r_dao:.4f}")
    return out


# The regimes, in the order the manuscript's table lists them, with the label each
# carries in the paper. The lower-standard league is the finding, so it is the only
# one that gets an accent; the other two are ink. Deliberately NOT the two series
# hues -- those encode progression/defence identity everywhere else in this
# project and on this figure the categories are regimes, not metrics.
# The two calibrated regimes get separate greys because on panel (a) they land
# almost on top of each other -- observed scoring 0.010215 against 0.010202 -- and
# one ink for both would read as a single point rather than two agreeing ones.
REGIMES = (
    ("fitted_big5_club", "Big-5 club", INK, False),
    ("heldout_tournament", "Internationals", "#5a5a5a", False),
    ("heldout_isl", "Lower standard", "#a11d33", True),
)
# Circle for the scoring model, triangle for the conceding model.
TARGETS = (("scores", "scoring", "o"), ("concedes", "conceding", "^"))


def figure2() -> Path:
    """Calibration by regime, in reliability-diagram grammar.

    Panel (a) is predicted against observed with the perfect-calibration diagonal.
    Panel (b) exists because panel (a) cannot carry the severity on its own: the
    conceding rates live near 0.002 and the scoring rates near 0.011, so a gap
    that is a third of the conceding rate is a geometrically small gap. Dividing
    through by observed puts both targets on one interpretable scale against a
    reference line at 1.0, which is what lets a reader see "a third short" without
    doing arithmetic on six decimals.

    Both arms are plotted throughout. Where the hollow ring sits on the filled
    mark, the two arms agree -- and they agree everywhere, including on the regime
    the pooled arm trains on. That overlap is the second finding.
    """
    cmp_ = json.loads((config.ARTIFACTS_DIR / "backbone_compare.json").read_text())
    cal = cmp_["calibration_by_regime_by_arm"]

    published = {  # what the manuscript's Table 4 and the ledger print
        ("fitted_big5_club", "scores"): (1.0544, 1.0600),
        ("fitted_big5_club", "concedes"): (1.1646, 1.1918),
        ("heldout_tournament", "scores"): (1.0396, 1.0317),
        ("heldout_tournament", "concedes"): (1.0766, 1.0945),
        ("heldout_isl", "scores"): (0.8157, 0.8259),
        ("heldout_isl", "concedes"): (0.6664, 0.6921),
    }
    rows = []
    for key, label, colour, accent in REGIMES:
        for target, tname, marker in TARGETS:
            entry = cal[key][target]
            obs = entry["observed"]
            fit_p, all_p = entry["fitted"]["predicted"], entry["all"]["predicted"]
            exp_fit, exp_all = published[(key, target)]
            _check(f"{key}/{target} fitted ratio",
                   entry["fitted"]["ratio_predicted_over_observed"], exp_fit)
            _check(f"{key}/{target} pooled ratio",
                   entry["all"]["ratio_predicted_over_observed"], exp_all)
            rows.append(dict(regime=label, target=tname, marker=marker,
                             colour=colour, accent=accent, obs=obs,
                             fit=fit_p, pooled=all_p,
                             r_fit=exp_fit, r_pooled=exp_all))

    _style()
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(6.5, 3.5), gridspec_kw=dict(width_ratios=[1.0, 1.12],
                                                   wspace=0.16))

    # --- (a) reliability diagram -------------------------------------------
    _bare(axa)
    lim = (0.0012, 0.0148)
    axa.set_aspect("equal", adjustable="box")  # so the diagonal is a true 45 degrees
    axa.set_anchor("N")  # equal aspect shrinks the box; pin it so both titles align
    axa.plot(lim, lim, ls=(0, (4, 3)), lw=0.8, color=MUTED, zorder=1)
    axa.text(0.0059, 0.0064, "perfect calibration", fontsize=6.8, color=MUTED,
             ha="left", va="bottom", rotation=45, rotation_mode="anchor")
    for r in rows:
        # Drop line to the diagonal: its length IS the miscalibration.
        axa.plot([r["obs"], r["obs"]], [r["fit"], r["obs"]], lw=0.7,
                 color=r["colour"], alpha=0.45, zorder=2)
        axa.plot([r["obs"]], [r["pooled"]], marker=r["marker"], ms=9.5,
                 color="white", mec=r["colour"], mew=1.0, zorder=3)
        axa.plot([r["obs"]], [r["fit"]], marker=r["marker"], ms=5.0,
                 color=r["colour"], mec="none", zorder=4)
    axa.text(0.0146, 0.0016, "below the diagonal =\nthe model under-prices",
             fontsize=6.8, color=INK, ha="right", va="bottom", linespacing=1.3)
    axa.set_xlim(lim)
    axa.set_ylim(lim)
    axa.set_xlabel("Observed rate per action")
    axa.set_ylabel("Predicted rate per action")
    axa.set_xticks([0.004, 0.008, 0.012])
    axa.set_yticks([0.004, 0.008, 0.012])
    axa.set_title("(a) predicted against observed", fontsize=8, color=INK,
                  loc="left", pad=6)

    # --- (b) ratio against 1.0 --------------------------------------------
    _bare(axb)
    axb.axvline(1.0, lw=0.8, color=MUTED, ls=(0, (4, 3)), zorder=1)
    ypos = list(range(len(rows)))[::-1]
    for y, r in zip(ypos, rows):
        axb.plot([r["r_fit"], r["r_pooled"]], [y, y], lw=0.8,
                 color=r["colour"], alpha=0.45, zorder=2)
        axb.plot([r["r_pooled"]], [y], marker=r["marker"], ms=9.5, color="white",
                 mec=r["colour"], mew=1.0, zorder=3)
        axb.plot([r["r_fit"]], [y], marker=r["marker"], ms=5.0, color=r["colour"],
                 mec="none", zorder=4)
    # Labels on the right: these strings are long enough that left-hand ticks
    # render over panel (a).
    axb.yaxis.tick_right()
    axb.set_yticks(ypos)
    axb.set_yticklabels([f"{r['regime']}, {r['target']}" for r in rows],
                        fontsize=7.4)
    axb.tick_params(axis="y", length=0, pad=4)
    for tick, r in zip(axb.get_yticklabels(), rows):
        tick.set_color(r["colour"])
    axb.set_ylim(-0.7, len(rows) - 0.3)
    axb.set_xlim(0.60, 1.29)
    axb.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    axb.set_xlabel("Predicted / observed")
    axb.set_title("(b) how far off, on one scale", fontsize=8, color=INK,
                  loc="left", pad=6)
    axb.grid(axis="x", color=RULE, lw=0.4, alpha=0.45, zorder=0)
    axb.set_axisbelow(True)
    axb.annotate("a third short of calibrated", (0.6921, 0),
                 textcoords="offset points", xytext=(11, 0), ha="left",
                 va="center", fontsize=7.2, color="#a11d33")

    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4.6, color=INK, label="scoring model"),
        Line2D([], [], marker="^", ls="", ms=4.6, color=INK, label="conceding model"),
        Line2D([], [], marker="o", ls="", ms=5.2, color=INK, mec="none",
               label="fitted on one competition"),
        Line2D([], [], marker="o", ls="", ms=8.4, color="white", mec=INK, mew=1.0,
               label="pooled over seven"),
    ], loc="lower center", ncol=4, frameon=False, fontsize=7.2,
        handletextpad=0.5, columnspacing=1.6, bbox_to_anchor=(0.5, -0.10))

    FIGDIR.mkdir(exist_ok=True)
    out = FIGDIR / "fig2_calibration.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=350)
    plt.close(fig)
    worst = min(rows, key=lambda r: r["r_fit"])
    print(f"  fig2_calibration     {len(rows)} regime x target points, both arms; "
          f"worst {worst['regime'].replace(chr(10),' ')}/{worst['target']} "
          f"{worst['r_fit']:.4f} fitted, {worst['r_pooled']:.4f} pooled")
    return out


def figure3() -> Path:
    """The headline: within-group correlation between progression and defensive
    volume, raw against adjusted. One dumbbell per position group — the raw
    correlation (hollow) collapses toward zero once role and context are priced
    (filled). Midfielders and wingers carry the story: a real negative tradeoff
    in the raw rates that the expectation reveals to be role, not player.
    """
    ind = json.loads((config.ARTIFACTS_DIR / "independence_metrics.json").read_text())
    cors = ind["within_group_correlations"]

    published = {  # what the ledger prints (I2..I13)
        "CM": (-0.29, -0.09), "W": (-0.30, -0.17), "CF": (-0.13, -0.05),
        "FB": (+0.01, +0.07), "CB": (+0.18, +0.27), "GK": (+0.60, +0.58),
    }
    order = ["CM", "W", "CF", "FB", "CB", "GK"]
    LABEL = {"CM": "central midfielders", "W": "wingers", "CF": "centre-forwards",
             "FB": "full-backs", "CB": "centre-backs", "GK": "goalkeepers"}
    for g in order:
        _check(f"{g} raw r", cors[g]["raw"]["pearson"], published[g][0], 5e-3)
        _check(f"{g} adjusted r", cors[g]["adjusted"]["pearson"], published[g][1], 5e-3)

    _style()
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    _bare(ax)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.grid(axis="x", color=RULE, lw=0.4, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    ys = list(range(len(order)))[::-1]
    for y, g in zip(ys, order):
        raw = cors[g]["raw"]["pearson"]
        adj = cors[g]["adjusted"]["pearson"]
        ax.annotate("", xy=(adj, y), xytext=(raw, y),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0,
                                    shrinkA=5, shrinkB=5), zorder=2)
        ax.plot([raw], [y], "o", ms=7.5, color="white", mec=INK, mew=1.3, zorder=3)
        ax.plot([adj], [y], "o", ms=7.5, color=INK, mec="white", mew=1.2, zorder=4)
        ax.annotate(f"{LABEL[g]}  (n={cors[g]['n']})", (min(raw, adj), y),
                    textcoords="offset points", xytext=(-10, 0), ha="right",
                    va="center", fontsize=7.8, color=INK)

    ax.set_yticks([])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(-0.42, 0.72)
    ax.set_xlabel("Pearson correlation, progression $\\times$ defensive volume (within group)")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=6, color="white", mec=INK, mew=1.2,
               label="raw per-90 rates"),
        Line2D([], [], marker="o", ls="", ms=6, color=INK,
               label="over expected (PAOE $\\times$ DAOE)"),
    ], loc="upper right", frameon=False, fontsize=7.2, handletextpad=0.6)

    FIGDIR.mkdir(exist_ok=True)
    out = FIGDIR / "fig3_independence.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=350)
    plt.close(fig)
    print(f"  fig3_independence    6 groups, raw -> adjusted")
    return out


def main() -> int:
    print("generating manuscript figures from committed artifacts")
    figure1()
    figure2()
    figure3()
    print(f"\nwrote {FIGDIR.relative_to(HERE.parent)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
