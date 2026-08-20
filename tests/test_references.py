"""Tests for the reference models and the conditional z-score."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from growthref import references, who_lms


# ---------------------------------------------------------------------------
# rearrangement
# ---------------------------------------------------------------------------
def test_rearrangement_makes_quantiles_monotone():
    crossed = np.array([[90.0, 85.0, 95.0], [70.0, 71.0, 72.0]])
    got = references.rearrange(crossed)
    assert (np.diff(got, axis=1) >= 0).all()
    assert sorted(got[0]) == sorted(crossed[0]), "rearrangement permutes, it does not invent"


def test_tau_grid_is_sorted_strictly_inside_the_unit_interval():
    grid = references.TAU_GRID
    assert (np.diff(grid) > 0).all()
    assert grid[0] > 0 and grid[-1] < 1


def test_tau_grid_resolves_the_reclassification_cutpoint():
    """-2 z is the 2.28th centile; the grid must bracket it closely."""
    target = norm.cdf(-2.0)
    below = references.TAU_GRID[references.TAU_GRID <= target].max()
    above = references.TAU_GRID[references.TAU_GRID >= target].min()
    assert below >= 0.01 and above <= 0.03


# ---------------------------------------------------------------------------
# chaz
# ---------------------------------------------------------------------------
def _gaussian_quantiles(mu: float, sigma: float, taus: np.ndarray, n: int = 1) -> np.ndarray:
    return np.tile(mu + sigma * norm.ppf(taus), (n, 1))


def test_chaz_recovers_the_true_z_for_a_gaussian_distribution():
    """The z-space interpolation is exact when the conditional distribution is Gaussian."""
    taus = references.TAU_GRID
    q = _gaussian_quantiles(90.0, 4.0, taus, n=5)
    observed = np.array([90.0, 94.0, 86.0, 98.0, 82.0])
    got = references.chaz(observed, q, taus)
    expected = (observed - 90.0) / 4.0
    assert np.allclose(got, expected, atol=1e-9)


def test_chaz_is_monotone_increasing_in_height():
    taus = references.TAU_GRID
    heights = np.linspace(70, 110, 60)
    q = _gaussian_quantiles(90.0, 4.0, taus, n=len(heights))
    got = references.chaz(heights, q, taus)
    assert (np.diff(got) > 0).all()


def test_chaz_extrapolates_linearly_in_z_beyond_the_grid():
    """Below the lowest knot the tail continues with the local scale — no clipping."""
    taus = references.TAU_GRID
    q = _gaussian_quantiles(90.0, 4.0, taus, n=2)
    far_below = np.array([90.0 - 6 * 4.0, 90.0 + 6 * 4.0])
    got = references.chaz(far_below, q, taus)
    assert got[0] == pytest.approx(-6.0, abs=1e-6)
    assert got[1] == pytest.approx(6.0, abs=1e-6)
    assert np.isfinite(got).all()


def test_chaz_floors_segment_width_at_the_measurement_resolution():
    """A near-degenerate interior segment must not manufacture an enormous z-score.

    Two predicted quantiles 1e-6 cm apart are indistinguishable at the 0.1 cm recording
    precision. Before the floor, a child inside such a segment scored cHAZ in the thousands
    (observed max +2368 on the real training data).
    """
    taus = references.TAU_GRID
    q = _gaussian_quantiles(90.0, 4.0, taus, n=1)
    k = len(taus) // 2
    q[0, k] = q[0, k - 1] + 1e-6
    got = float(references.chaz(np.array([q[0, k - 1] + 5e-7]), q, taus)[0])
    # The child sits essentially at the lower knot, so it must score essentially that knot's z.
    z_lower_knot = float(norm.ppf(taus[k - 1]))
    assert got == pytest.approx(z_lower_knot, abs=1e-4)
    assert abs(got) < 3.0, "must stay on the z-scale, not explode"


def test_chaz_gaussian_recovery_survives_the_resolution_floor():
    """The floor must not perturb ordinary, well-separated quantiles."""
    taus = references.TAU_GRID
    q = _gaussian_quantiles(90.0, 4.0, taus, n=5)
    observed = np.array([90.0, 94.0, 86.0, 98.0, 82.0])
    assert np.allclose(references.chaz(observed, q, taus), (observed - 90.0) / 4.0, atol=1e-9)


def test_chaz_handles_a_degenerate_segment_without_dividing_by_zero():
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[90.0, 90.0, 95.0]])
    got = references.chaz(np.array([90.0]), q, taus)
    assert np.isfinite(got).all()


def test_chaz_returns_nan_when_inputs_are_missing():
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[85.0, 90.0, 95.0], [np.nan, np.nan, np.nan]])
    got = references.chaz(np.array([np.nan, 90.0]), q, taus)
    assert np.isnan(got).all()


# ---------------------------------------------------------------------------
# WHO reference
# ---------------------------------------------------------------------------
def test_who_quantiles_invert_the_who_zscore_exactly():
    """The strongest available check: WHO quantiles -> cHAZ must reproduce WHO HAZ."""
    df = pd.DataFrame({
        "child_sex": [1, 2, 1, 2],
        "child_age_days": [200.0, 200.0, 1000.0, 1500.0],
        "child_age_months": [6.6, 6.6, 32.9, 49.3],
        "child_height_cm": [66.0, 62.0, 84.0, 100.0],
        "child_weight_kg": [7.5, 6.5, 12.0, 15.0],
        "measured_lying": [True, True, False, False],
    })
    q = references.WHOReference().predict_quantiles(df)
    got = references.chaz(df["child_height_cm"].to_numpy(), q, references.TAU_GRID)
    expected = who_lms.zscores(
        sex=df["child_sex"], age_days=df["child_age_days"], age_months=df["child_age_months"],
        height_cm=df["child_height_cm"], weight_kg=df["child_weight_kg"],
        measured_lying=df["measured_lying"],
    )["zlen"].to_numpy()
    # who_lms rounds to 2 dp; the reference route does not, so compare at that resolution.
    assert np.allclose(got, expected, atol=0.01)


def test_who_median_quantile_equals_the_lms_median():
    df = pd.DataFrame({"child_sex": [1], "child_age_days": [730.0]})
    q = references.WHOReference().predict_quantiles(df, taus=np.array([0.5]))
    table = who_lms._read_table("lenanthro")
    median = table[(table["sex"] == 1) & (table["age"] == 730)]["m"].iloc[0]
    assert q[0, 0] == pytest.approx(median, abs=1e-9)


def test_who_reference_returns_nan_outside_the_table():
    df = pd.DataFrame({"child_sex": [1], "child_age_days": [5000.0]})
    q = references.WHOReference().predict_quantiles(df, taus=np.array([0.5]))
    assert np.isnan(q).all()


# ---------------------------------------------------------------------------
# QuantileGBM
# ---------------------------------------------------------------------------
def _toy(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(0, 59, n)
    sex = rng.integers(1, 3, n)
    height = 50 + 0.8 * age + 2.0 * (sex == 1) + rng.normal(0, 3, n)
    return pd.DataFrame({"child_age_months": age, "child_sex": sex, "child_height_cm": height})


def test_gbm_quantiles_are_monotone_in_tau_for_every_row():
    model = references.QuantileGBM(["child_age_months", "child_sex"], seed=1, n_estimators=40)
    df = _toy()
    model.fit(df)
    q = model.predict_quantiles(df.head(300))
    assert (np.diff(q, axis=1) >= -1e-9).all()


def test_gbm_median_tracks_the_true_conditional_median():
    model = references.QuantileGBM(["child_age_months", "child_sex"], seed=1, n_estimators=120)
    df = _toy()
    model.fit(df)
    q = model.predict_quantiles(df, taus=np.array([0.5]))
    truth = 50 + 0.8 * df["child_age_months"] + 2.0 * (df["child_sex"] == 1)
    assert np.corrcoef(q[:, 0], truth)[0, 1] > 0.99


def test_gbm_chaz_is_approximately_standard_normal_on_its_own_training_data():
    """A correctly calibrated distributional reference must return a standard-normal score."""
    # Explicit hyperparameters: the production defaults are smoothed for 400k rows and would
    # underfit a 20k toy set. This test is about the mechanism, not the defaults.
    model = references.QuantileGBM(["child_age_months", "child_sex"], seed=1, n_estimators=300,
                                   num_leaves=31, learning_rate=0.1, min_child_samples=50)
    df = _toy(n=20000)
    model.fit(df)
    q = model.predict_quantiles(df)
    z = references.chaz(df["child_height_cm"].to_numpy(), q, references.TAU_GRID)
    assert abs(np.nanmean(z)) < 0.05
    assert abs(np.nanstd(z) - 1.0) < 0.08


def test_unseen_category_becomes_its_own_code_not_a_seen_one():
    train = _toy()
    train["country_iso3"] = "AAA"
    model = references.QuantileGBM(["child_age_months", "child_sex", "country_iso3"], seed=1,
                                   n_estimators=30)
    model.fit(train)
    test = train.head(10).copy()
    test["country_iso3"] = "ZZZ"
    design = model._design(test, fitting=False)
    assert (design["country_iso3"] == -1).all()


def test_age_monotonicity_is_measured_not_assumed():
    """LightGBM cannot constrain monotonicity under the quantile objective, so it is checked.

    On data generated to be strictly increasing in age, the fitted reference must come out
    essentially monotone; the check reports the violation rate rather than asserting it.
    """
    # Checked on the CENTRAL quantiles. Extreme-tail quantiles wiggle by construction when the
    # tail is sparse, which is the whole finding of DEVIATIONS D18; asserting on them would be
    # asserting that a known, reported limitation does not exist.
    model = references.QuantileGBM(["child_age_months", "child_sex"], seed=1, n_estimators=300,
                                   num_leaves=31, learning_rate=0.1, min_child_samples=50,
                                   taus=np.array([0.1, 0.5, 0.9]))
    df = _toy(n=20000)
    model.fit(df)
    report = model.age_monotonicity(df, n_profiles=50)
    assert report["checked"] > 0
    # Bound stated relative to the 3 cm residual SD the toy data is generated with, so the test
    # documents its own scale instead of hard-coding a number tuned to pass.
    assert report["max_drop_cm"] < 3.0, "central quantiles must rise with age"
    assert report["violation_rate"] < 0.25


def test_age_monotonicity_reports_nan_when_age_is_not_a_covariate():
    model = references.QuantileGBM(["child_sex"], seed=1, n_estimators=20)
    df = _toy()
    model.fit(df)
    assert np.isnan(model.age_monotonicity(df)["violation_rate"])


def test_who_offset_is_off_by_default_and_available_as_an_option():
    """The WHO-median offset was tested and rejected; it must not switch itself back on."""
    model = references.QuantileGBM(["child_age_months", "child_sex"], seed=1)
    assert model.who_offset is False


def test_production_defaults_are_the_smoothed_configuration():
    """Pins the hyperparameters chosen on training data, so a later edit is a visible change."""
    model = references.QuantileGBM(["child_age_months"], seed=1)
    assert (model.n_estimators, model.num_leaves, model.min_child_samples) == (300, 31, 500)
    assert model.learning_rate == 0.05


def test_tau_grid_excludes_the_noisiest_extreme_knots():
    """0.005/0.995 were dropped: they carried the worst age-monotonicity violations."""
    assert references.TAU_GRID.min() == 0.01
    assert references.TAU_GRID.max() == 0.99
