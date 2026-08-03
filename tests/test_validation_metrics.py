"""The validation artifact must exist, be current, and be reproducible.

Every number the papers quote maps to a committed file. These figures used to
live only in test stdout, which is how PAOE's bad-control R2 came to be quoted
as 0.538/0.396 against an artifact that read 0.539/0.397: a number nobody could
diff drifts.
"""
import json

import pytest

from data import config
from models import validation_metrics as vm

requires_artifact = pytest.mark.skipif(
    not config.VALIDATION_METRICS_JSON.exists(),
    reason="needs models/artifacts/validation_metrics.json (run `make validation`)",
)
requires_inputs = pytest.mark.skipif(
    not (
        config.PROGRESSION_PARQUET.exists()
        and config.DEFENSIVE_PARQUET.exists()
        and config.DAOE_SEASON_PARQUET.exists()
        and config.PAOE_MODEL_PRIMARY.exists()
        and config.DAOE_MODEL.exists()
    ),
    reason="needs the processed parquets and trained boosters",
)


@pytest.fixture(scope="module")
def artifact():
    return json.loads(config.VALIDATION_METRICS_JSON.read_text())


@requires_artifact
def test_grain_is_the_season_key_not_the_player(artifact):
    """The grain is the whole point.

    Measured per player over the whole corpus, a player appearing in more than
    one competition has their odd/even halves interleaved across regimes and
    eras -- Big-5 2015/16 with World Cups 2018-2024 and the ISL 2021/22. The
    published metric is a 2015/16 PL and La Liga figure.
    """
    assert artifact["grain"] == ["player_id", "competition_name", "season_name"]
    assert artifact["published_cohort"] == ["La Liga 2015/2016", "Premier League 2015/2016"]


@requires_artifact
def test_reliability_clears_the_hard_floor(artifact):
    """0.2 is the project's documented hard-fail for a metric to be usable."""
    published = artifact["reliability"]["published_cohort"]
    for key in ("paoe_primary", "daoe_primary"):
        assert published[key]["pearson"] > 0.2, f"{key} below the 0.2 floor"


@requires_artifact
def test_the_bad_control_variant_is_less_repeatable_than_the_published_one(artifact):
    """The Phase 3 finding, asserted rather than remembered.

    The opportunity variant fits better (higher R2) and is WORSE as a metric.
    If this ever flips, the published choice needs revisiting, loudly.
    """
    published = artifact["reliability"]["published_cohort"]
    assert published["paoe_opportunity"]["pearson"] < published["paoe_primary"]["pearson"]


@requires_artifact
def test_over_expected_cannot_beat_its_own_raw_ceiling(artifact):
    """Subtracting a prediction can only remove variance, never add signal.

    A metric that out-stabilised its own raw rate would mean the expectation
    model was injecting structure rather than removing it.
    """
    published = artifact["reliability"]["published_cohort"]
    assert published["paoe_primary"]["pearson"] < published["paoe_raw_ceiling"]["pearson"]
    assert published["daoe_primary"]["pearson"] < published["daoe_raw_ceiling"]["pearson"]


@requires_artifact
def test_calibration_is_reported_for_every_regime_including_the_held_out_ones(artifact):
    """The paper's transferable result needs all three regimes present.

    Its whole point is that an aggregate score hides a subgroup, so an artifact
    missing a regime would silently remove the finding.
    """
    regimes = artifact["calibration_by_regime"]["by_regime"]
    assert set(regimes) == {"fitted_big5_club", "heldout_isl", "heldout_tournament"}
    fitted = regimes["fitted_big5_club"]
    for target in ("scores", "concedes"):
        ratio = fitted[target]["ratio_predicted_over_observed"]
        assert 0.97 < ratio < 1.03, (
            f"the FITTED regime should be near-calibrated; {target} ratio {ratio:.4f}"
        )


@requires_artifact
def test_the_isl_miscalibration_is_still_present_and_still_the_worst(artifact):
    """The concrete demonstration behind the paper's methodological claim.

    Not asserted as a target to hit -- asserted so that if it ever disappears,
    the claim built on it gets revisited instead of being quoted from memory.
    """
    regimes = artifact["calibration_by_regime"]["by_regime"]
    isl = regimes["heldout_isl"]["scores"]["ratio_predicted_over_observed"]
    fitted = regimes["fitted_big5_club"]["scores"]["ratio_predicted_over_observed"]
    tournament = regimes["heldout_tournament"]["scores"]["ratio_predicted_over_observed"]
    assert abs(isl - 1) > abs(fitted - 1), "ISL should be worse calibrated than the fitted regime"
    assert abs(isl - 1) > abs(tournament - 1), "ISL should be the worst-calibrated regime"


@requires_artifact
def test_kante_ground_truth_matches_what_the_site_publishes(artifact):
    """The site's prose reads these ranks out of meta.json.

    It hard-coded "1st of 86 ... 4th on pressures" and shipped that after the
    cohort became 85. The prose is now generated; this checks the two agree.
    """
    if not config.APP_META_JSON.exists():
        pytest.skip("needs app/data/meta.json (run `make export`)")
    site = json.loads(config.APP_META_JSON.read_text())["ground_truth"]["kante"]
    k = artifact["kante_ground_truth"]
    assert site["cohort_size"] == k["cohort_size"]
    assert site["rank_all_eight"] == k["raw_all_eight_per90"]["rank"]
    assert site["rank_pressures_only"] == k["raw_pressures_per90"]["rank"]
    assert site["rank_daoe"] == k["daoe_per90"]["rank"]


@requires_artifact
def test_the_all_eight_target_choice_is_what_the_ground_truth_supports(artifact):
    """DAOE uses all eight event types rather than pressures alone.

    That decision rests on Kante ranking better on the full set than on
    pressures alone. If the ordering ever reverses, the target choice is no
    longer supported by its own evidence.
    """
    k = artifact["kante_ground_truth"]
    assert k["raw_all_eight_per90"]["rank"] < k["raw_pressures_per90"]["rank"]


@requires_artifact
@requires_inputs
def test_artifact_is_reproducible_not_stale(artifact):
    """Recompute the cheap parts and confirm the committed file still matches.

    Catches an artifact left behind by an earlier corpus -- the exact failure
    this file exists to prevent.
    """
    fresh_kante = vm.kante_ground_truth()
    assert fresh_kante == artifact["kante_ground_truth"], (
        "committed validation_metrics.json disagrees with a fresh computation; "
        "run `make validation`"
    )
