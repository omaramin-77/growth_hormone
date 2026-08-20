"""Tests for the distributional metrics and survey-design-aware estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from growthref import evaluate, references


def _gaussian_q(mu, sigma, taus, n):
    return np.tile(mu + sigma * norm.ppf(taus), (n, 1))


# ---------------------------------------------------------------------------
# CRPS / pinball
# ---------------------------------------------------------------------------
def test_crps_is_lower_for_the_better_calibrated_forecast():
    rng = np.random.default_rng(0)
    taus = references.TAU_GRID
    y = rng.normal(90, 4, 4000)
    good = _gaussian_q(90, 4, taus, len(y))
    biased = _gaussian_q(95, 4, taus, len(y))
    overdispersed = _gaussian_q(90, 12, taus, len(y))
    assert evaluate.crps(y, good, taus) < evaluate.crps(y, biased, taus)
    assert evaluate.crps(y, good, taus) < evaluate.crps(y, overdispersed, taus)


def test_crps_matches_the_closed_form_for_a_gaussian():
    """CRPS of N(mu, sigma) at its own mean is sigma * (2/sqrt(pi) - 1) * ... check scale."""
    taus = np.linspace(0.001, 0.999, 999)
    y = np.array([90.0])
    q = _gaussian_q(90.0, 4.0, taus, 1)
    # Closed form: CRPS(N(0,s), 0) = s * (2*phi(0) - 1/sqrt(pi)) = s * (0.7979 - 0.5642)
    expected = 4.0 * (2 * norm.pdf(0) - 1 / np.sqrt(np.pi))
    assert evaluate.crps(y, q, taus) == pytest.approx(expected, rel=0.02)


def test_pinball_is_minimised_by_the_true_quantiles():
    rng = np.random.default_rng(1)
    taus = references.TAU_GRID
    y = rng.normal(90, 4, 5000)
    truth = _gaussian_q(90, 4, taus, len(y))
    shifted = _gaussian_q(92, 4, taus, len(y))
    assert evaluate.pinball(y, truth, taus) < evaluate.pinball(y, shifted, taus)


# ---------------------------------------------------------------------------
# coverage and calibration
# ---------------------------------------------------------------------------
def test_coverage_recovers_the_nominal_levels_when_calibrated():
    rng = np.random.default_rng(2)
    taus = references.TAU_GRID
    y = rng.normal(90, 4, 200_000)
    q = _gaussian_q(90, 4, taus, len(y))
    got = evaluate.coverage(y, q, taus)
    for level in evaluate.NOMINAL_CENTILES:
        assert got[f"coverage_{level:g}"] == pytest.approx(level, abs=0.01)


def test_calibration_error_is_near_zero_for_a_standard_normal_score():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1, 200_000)
    got = evaluate.calibration_error(z)
    assert got["mean_calibration_error"] < 0.002
    assert got["max_calibration_error"] < 0.005


def test_calibration_error_detects_a_miscalibrated_score():
    rng = np.random.default_rng(4)
    z = rng.normal(0.5, 1.4, 200_000)
    got = evaluate.calibration_error(z)
    assert got["mean_calibration_error"] > 0.01


# ---------------------------------------------------------------------------
# normality gate
# ---------------------------------------------------------------------------
def test_normality_gate_passes_a_standard_normal_score():
    rng = np.random.default_rng(5)
    got = evaluate.normality_gate(rng.normal(0, 1, 100_000))
    assert got["passes_normality_gate"] is True


@pytest.mark.parametrize("mu,sd", [(0.3, 1.0), (0.0, 1.3), (0.0, 0.8)])
def test_normality_gate_fails_outside_the_preregistered_tolerances(mu, sd):
    rng = np.random.default_rng(6)
    got = evaluate.normality_gate(rng.normal(mu, sd, 100_000))
    assert got["passes_normality_gate"] is False


# ---------------------------------------------------------------------------
# weighted estimation and design awareness
# ---------------------------------------------------------------------------
def test_weighted_mean_respects_the_weights():
    values = np.array([0.0, 1.0])
    weights = np.array([1.0, 3.0])
    got = evaluate.weighted_estimate(values, weights, design_available=False)
    assert got["estimate"] == pytest.approx(0.75)


def test_design_based_interval_is_wider_than_the_naive_one_under_clustering():
    """Clustered data: ignoring the design understates the variance. That is why it is labelled."""
    rng = np.random.default_rng(7)
    n_clusters, per_cluster = 40, 50
    cluster_effect = rng.normal(0, 1.0, n_clusters)
    values = np.concatenate([effect + rng.normal(0, 0.5, per_cluster)
                             for effect in cluster_effect])
    psu = np.repeat(np.arange(n_clusters), per_cluster)
    weights = np.ones_like(values)
    strata = np.ones_like(psu)
    design = evaluate.weighted_estimate(values, weights, psu, strata, design_available=True)
    naive = evaluate.weighted_estimate(values, weights, design_available=False)
    assert design["design_based"] is True
    assert naive["design_based"] is False
    assert design["se"] > 2 * naive["se"]


def test_design_flag_is_false_when_no_psu_is_supplied():
    values = np.random.default_rng(8).normal(0, 1, 500)
    got = evaluate.weighted_estimate(values, np.ones(500), psu=None, design_available=True)
    assert got["design_based"] is False


def test_single_psu_stratum_does_not_break_the_variance():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    got = evaluate.weighted_estimate(values, np.ones(4), psu=np.array([1, 1, 2, 2]),
                                     strata=np.array([1, 1, 2, 2]), design_available=True)
    assert np.isfinite(got["estimate"])


def test_evaluate_reference_reports_grid_escape_rate():
    taus = references.TAU_GRID
    q = _gaussian_q(90, 4, taus, 4)
    y = np.array([90.0, 60.0, 120.0, 91.0])  # two far outside the grid
    z = references.chaz(y, q, taus)
    got = evaluate.evaluate_reference(y, q, taus, z)
    assert got["pct_outside_quantile_grid"] == pytest.approx(50.0)
