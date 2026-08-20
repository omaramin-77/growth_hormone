"""Tests for the anthropometric data-quality diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growthref import quality


def _rng():
    return np.random.default_rng(20260808)


# ---------------------------------------------------------------------------
# Myers' Blended Index
# ---------------------------------------------------------------------------
def test_myers_is_near_zero_with_no_digit_preference():
    """MR16 §3.3: the index "should ideally be zero if there were no heaping"."""
    values = pd.Series(_rng().uniform(40, 140, 50_000))
    assert quality.myers_index(values, 40, 140, scale=10) < 1.5


def test_myers_is_maximal_when_every_value_shares_one_terminal_digit():
    """Bounds the other end of the 0-90 scale, so the index is not silently mis-scaled."""
    values = pd.Series(np.round(_rng().uniform(40, 140, 50_000), 0))  # every value ends in .0
    assert quality.myers_index(values, 40, 140, scale=10) == pytest.approx(90.0, abs=0.01)


def test_myers_uses_the_recorded_precision_digit():
    """Height is recorded to 0.1 cm, so the terminal digit is the millimetre place.

    Reading the centimetre digit instead returns a near-zero index for data that is heavily
    heaped at whole centimetres — the bug that made all 75 surveys look better than MR16 says
    any survey is.
    """
    values = pd.Series(np.round(_rng().uniform(40, 140, 50_000), 0))
    assert quality.myers_index(values, 40, 140, scale=10) > 80, "0.1 cm digit: maximal heaping"
    assert quality.myers_index(values, 40, 140, scale=1) < 2, "cm digit: no preference visible"


def test_myers_returns_nan_on_too_few_observations():
    assert np.isnan(quality.myers_index(pd.Series([87.5, 88.1]), 40, 140, scale=10))


def test_myers_detects_a_partial_preference_between_the_extremes():
    rng = _rng()
    clean = rng.uniform(40, 140, 30_000)
    heaped = np.round(rng.uniform(40, 140, 30_000), 0)
    mixed = pd.Series(np.concatenate([clean, heaped]))
    index = quality.myers_index(mixed, 40, 140, scale=10)
    assert 20 < index < 70


# ---------------------------------------------------------------------------
# Terminal-digit preference
# ---------------------------------------------------------------------------
def test_terminal_digit_ratio_is_one_without_preference():
    values = pd.Series(_rng().uniform(40, 140, 50_000))
    got = quality.terminal_digit_preference(values)
    assert got["ratio"] == pytest.approx(1.0, abs=0.05)
    assert got["difference"] == pytest.approx(0.0, abs=1.0)


def test_terminal_digit_ratio_is_five_when_all_values_end_in_zero_or_five():
    """Only 2 of 10 digits are 'preferred', so total preference gives a ratio of 5."""
    values = pd.Series(np.round(_rng().uniform(40, 140, 20_000) * 2, 1) / 2)
    values = pd.Series(np.where(np.arange(len(values)) % 2 == 0,
                                np.round(values, 0), np.round(values, 0) + 0.5))
    got = quality.terminal_digit_preference(values)
    assert got["ratio"] == pytest.approx(5.0, abs=0.01)


# ---------------------------------------------------------------------------
# Age heaping
# ---------------------------------------------------------------------------
def test_age_heaping_is_one_without_heaping():
    ages = pd.Series(np.repeat(np.arange(0, 60), 100))
    got = quality.age_heaping(ages)
    for value in got.values():
        assert value == pytest.approx(1.0, abs=0.01)


def test_age_heaping_detects_excess_at_a_round_age():
    ages = list(np.repeat(np.arange(0, 60), 100)) + [24] * 200
    got = quality.age_heaping(pd.Series(ages))
    assert got["heap_24m"] == pytest.approx(3.0, abs=0.01)
    assert got["heap_12m"] == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------------------
# HAZ-vs-age slope
# ---------------------------------------------------------------------------
def test_haz_slope_recovers_a_known_decline():
    """MR16 p.4 reads a declining HAZ profile as a possible infant-length quality problem."""
    age = pd.Series(np.tile(np.arange(0, 60), 50).astype(float))
    haz = pd.Series(-0.05 * age)  # -0.6 z per year by construction
    assert quality.haz_age_slope(haz, age) == pytest.approx(-0.6, abs=1e-6)


def test_haz_slope_is_zero_when_flat():
    age = pd.Series(np.tile(np.arange(0, 60), 50).astype(float))
    haz = pd.Series(np.full(len(age), -1.4))
    assert quality.haz_age_slope(haz, age) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Severity banding — records concerns, never excludes
# ---------------------------------------------------------------------------
def test_severity_bands_follow_the_documented_thresholds():
    assert quality._severity(1.3, 8.0, 2.0)[0] == "none"
    assert quality._severity(2.05, 8.0, 2.0)[0] == "moderate"
    assert quality._severity(1.3, 25.0, 2.0)[0] == "moderate"
    assert quality._severity(1.3, 8.0, 12.0)[0] == "moderate"
    assert quality._severity(2.05, 25.0, 2.0)[0] == "high"


def test_severity_reports_every_reason_it_fired_on():
    band, concerns = quality._severity(2.05, 25.0, 12.0)
    assert band == "high" and len(concerns) == 3


def test_recommendation_never_says_exclude():
    """The study protocol, Phase 2, is explicit: add a recommendation but DO NOT auto-exclude."""
    band, _ = quality._severity(2.5, 30.0, 20.0)
    assert band == "high"
    # scorecard() maps any concern to "review", never to "exclude"; nothing downstream reads it.
    frame = pd.DataFrame({
        "program": ["DHS"] * 200, "survey_code": ["XX00"] * 200, "country_iso3": ["XXX"] * 200,
        "survey_year": [2020] * 200,
        "haz": np.linspace(-3, 1, 200), "waz": np.linspace(-3, 1, 200),
        "whz": np.linspace(-3, 1, 200),
        "child_height_cm": np.linspace(50, 110, 200),
        "child_weight_kg": np.linspace(4, 20, 200),
        "child_age_months": np.tile(np.arange(0, 50), 4).astype(float),
        "mother_height_cm": np.full(200, 155.0),
    })
    row = quality.scorecard(frame, n_before_flags=250, n_flagged=50)
    assert row["recommendation"] in {"include", "review"}
    assert row["recommendation"] != "exclude"
