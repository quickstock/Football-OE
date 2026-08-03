"""Cross-check every number in the compiled paper against the claims ledger.

Runs on the RENDERED PDF, not the .tex: the point is what a reader sees.

Two normalisations are needed and both are real, not conveniences:
  * siunitx groups 4-digit numbers with a thin space, so 1214 renders "1 214"
  * the extractor wraps math-mode digits in emphasis, so "$r = 0.5446$" surfaces
    as "0*.*5446"
Without them this reports false misses on numbers that are correct in the PDF.

    ~/.cargo/bin/pdf2md paper/footballoe.pdf --raw --compact > /tmp/paper.md
    .venv/bin/python paper/verify_numbers.py /tmp/paper.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import config  # noqa: E402


def normalise(text: str) -> str:
    text = text.replace("*", "").replace("_", "")
    text = re.sub(r"\s+", " ", text)
    # Collapse thin/space-grouped digits: "1 214" -> "1214", "6 342 340" -> "6342340".
    for _ in range(3):
        text = re.sub(r"(?<=\d)[   ](?=\d\d\d\b)", "", text)
    return text


def expected() -> list[tuple[str, str]]:
    val = json.loads(config.VALIDATION_METRICS_JSON.read_text())
    comp = json.loads((config.ARTIFACTS_DIR / "backbone_compare.json").read_text())
    pm = json.loads(config.PAOE_METRICS_JSON.read_text())
    va = json.loads(config.VAEP_METRICS_JSON.read_text())
    xt = json.loads(config.XT_METRICS_JSON.read_text())
    meta = json.loads(config.APP_META_JSON.read_text())
    pub = val["reliability"]["published_cohort"]
    cal = val["calibration_by_regime"]["by_regime"]
    ce, k = val["cross_era"], val["kante_ground_truth"]
    out = [
        ("PAOE R2 primary", f"{pm['primary']['out_of_fold']['r2']:.4f}"),
        ("PAOE R2 opportunity", f"{pm['opportunity']['out_of_fold']['r2']:.4f}"),
        ("PAOE split-half", f"{pub['paoe_primary']['pearson']:.4f}"),
        ("PAOE opportunity split-half", f"{pub['paoe_opportunity']['pearson']:.4f}"),
        ("PAOE raw ceiling", f"{pub['paoe_raw_ceiling']['pearson']:.4f}"),
        ("DAOE split-half", f"{pub['daoe_primary']['pearson']:.4f}"),
        ("DAOE raw ceiling", f"{pub['daoe_raw_ceiling']['pearson']:.4f}"),
        ("cross-era r", f"{ce['pearson']:.4f}"),
        ("cross-era n", str(ce["n_matched"])),
        ("cross-era excluding wingers", f"{ce['excluding_wingers']['pearson']:.4f}"),
        ("holdout games", str(comp["n_holdout_games"])),
        ("fitted arm games", str(comp["n_fit_games"]["fitted"])),
        ("pooled arm games", str(comp["n_fit_games"]["all"])),
        ("xT vs Karun", f"{xt['karun_reference']['pearson']:.4f}"),
        ("Kante cohort", str(k["cohort_size"])),
        ("published cohort", str(meta["counts"]["rankings_players"])),
    ]
    for target in ("scores", "concedes"):
        for arm in ("fitted", "all"):
            m = comp["arms"][arm][target]
            out.append((f"{target} {arm} AUC", f"{m['auc']:.5f}"))
            out.append((f"{target} {arm} log-loss", f"{m['log_loss']:.6f}"))
        o = va[target]["out_of_fold"]
        out.append((f"VAEP {target} AUC", f"{o['roc_auc']:.4f}"))
    for regime in ("fitted_big5_club", "heldout_tournament", "heldout_isl"):
        for target in ("scores", "concedes"):
            r = cal[regime][target]["ratio_predicted_over_observed"]
            out.append((f"calibration {regime} {target}", f"{r:.4f}"))
    for competition, count in meta["counts"]["rankings_by_competition"].items():
        out.append((f"published {competition}", str(count)))
    return out


def main() -> int:
    body = normalise(Path(sys.argv[1]).read_text())
    checks = expected()
    missing = [(n, v) for n, v in checks if v not in body]
    print(f"{len(checks) - len(missing)}/{len(checks)} ledger values present in the rendered PDF")
    for name, value in missing:
        print(f"  MISSING  {name}: {value}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
