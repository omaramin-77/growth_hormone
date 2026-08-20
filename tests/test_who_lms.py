"""Tests for the WHO-2006 z-score engine, each checked against the vendored WHO anthro source
rather than against a remembered convention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growthref import who_lms


def _lms(table: str, sex: int, age: int) -> pd.Series:
    df = who_lms._read_table(table)
    return df[(df["sex"] == sex) & (df["age"] == age)].iloc[0]


def test_round_up_is_half_up_not_bankers():
    """utils.R L32-L43: floor, then +1 when the remainder is >= 0.5."""
    got = who_lms.round_up(np.array([0.4, 0.5, 1.5, 2.5, 2.49]))
    assert list(got) == [0.0, 1.0, 2.0, 3.0, 2.0]


def test_age_months_to_days_uses_30_4375():
    """utils.R L19-L27 with ANTHRO_DAYS_OF_MONTH = 30.4375 (anthro-package.R L17)."""
    assert who_lms.DAYS_OF_MONTH == 30.4375
    assert list(who_lms.age_months_to_days(np.array([0, 1, 24]))) == [0.0, 30.0, 731.0]


def test_child_at_who_median_scores_zero():
    """A child measured at the WHO median for its sex and age must score exactly z = 0."""
    for sex in (1, 2):
        med = _lms("lenanthro", sex, 730)["m"]
        out = who_lms.zscores(sex=[sex], age_days=[730], age_months=[24.0],
                              height_cm=[med], weight_kg=[12.0], measured_lying=[True])
        assert out["zlen"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_length_for_age_standard_has_l_equal_one_everywhere():
    """The reason the adjusted/unadjusted distinction is numerically moot for HAZ.

    With L = 1 the adjusted formula collapses algebraically to the unadjusted one, so the WHO
    package's choice of ``compute_zscore`` for length-for-age changes no number. Pinned here
    because the argument in docs/DEVIATIONS.md D2 depends on it.
    """
    df = who_lms._read_table("lenanthro")
    assert (df["l"] == 1).all()


def test_haz_follows_the_unadjusted_formula_beyond_three_sd():
    """z-score-length-for-age.R L28 overrides the default with the UNadjusted formula."""
    row = _lms("lenanthro", 1, 730)
    l, m, s = row["l"], row["m"], row["s"]
    height = float(m * (1 + l * s * -4.0) ** (1 / l))  # well below -3 SD
    out = who_lms.zscores(sex=[1], age_days=[730], age_months=[24.0],
                          height_cm=[height], weight_kg=[12.0], measured_lying=[True])
    unadjusted = who_lms.compute_zscore(np.array([height]), np.array([m]),
                                        np.array([l]), np.array([s]))[0]
    assert out["zlen"].iloc[0] == pytest.approx(round(unadjusted, 2), abs=1e-9)


def test_adjusted_and_unadjusted_differ_where_l_is_not_one():
    """Guards the previous test from being vacuous: the two formulas really are different."""
    row = _lms("weianthro", 1, 730)
    l, m, s = row["l"], row["m"], row["s"]
    weight = float(m * (1 + l * s * -4.0) ** (1 / l))
    unadjusted = who_lms.compute_zscore(np.array([weight]), np.array([m]),
                                        np.array([l]), np.array([s]))[0]
    adjusted = who_lms.compute_zscore_adjusted(np.array([weight]), np.array([m]),
                                               np.array([l]), np.array([s]))[0]
    assert unadjusted != pytest.approx(adjusted, abs=1e-6)


def test_waz_is_adjusted_beyond_three_sd():
    """Weight-for-age keeps the default adjusted formula (z-score-weight-for-age.R L24)."""
    row = _lms("weianthro", 1, 730)
    l, m, s = row["l"], row["m"], row["s"]
    weight = float(m * (1 + l * s * -4.0) ** (1 / l))
    out = who_lms.zscores(sex=[1], age_days=[730], age_months=[24.0],
                          height_cm=[87.0], weight_kg=[weight], measured_lying=[True])
    adjusted = who_lms.compute_zscore_adjusted(np.array([weight]), np.array([m]),
                                               np.array([l]), np.array([s]))[0]
    assert out["zwei"].iloc[0] == pytest.approx(round(adjusted, 2), abs=1e-9)


def test_length_height_adjustment_boundary_and_direction():
    """z-score-helper.R L96-L124: +0.7 standing under 731 days, -0.7 lying at 731 and over."""
    age = np.array([730.0, 731.0, 730.0, 731.0])
    lying = pd.Series([False, True, True, False])  # standing, lying, lying, standing
    out = who_lms.adjust_lenhei(age, lying, np.array([80.0, 80.0, 80.0, 80.0]))
    assert list(out) == [80.7, 79.3, 80.0, 80.0]


def test_unknown_position_gets_no_adjustment():
    """A pd.NA position must be treated as unknown, not silently as lying or standing."""
    lying = pd.Series([pd.NA, True, False], dtype="boolean")
    out = who_lms.adjust_lenhei(np.array([800.0, 800.0, 800.0]), lying, np.array([90.0] * 3))
    assert list(out) == [90.0, 89.3, 90.0]


def test_flag_thresholds_match_who_defaults():
    """HAZ |z|>6; WAZ z<-6 or z>5 (asymmetric); WHZ |z|>5 — z-score.R L101/L104/L107."""
    assert who_lms.FLAG_HAZ == (-6.0, 6.0)
    assert who_lms.FLAG_WAZ == (-6.0, 5.0)
    assert who_lms.FLAG_WHZ == (-5.0, 5.0)


def test_flag_thresholds_match_config():
    """The engine and the pre-registered config must not drift apart."""
    import yaml

    cfg = yaml.safe_load((who_lms.REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    assert tuple(th["flag_haz"]) == who_lms.FLAG_HAZ
    assert tuple(th["flag_waz"]) == who_lms.FLAG_WAZ
    assert tuple(th["flag_whz"]) == who_lms.FLAG_WHZ


def test_age_sixty_months_and_over_is_invalid():
    """z-score-helper.R L172: z-scores are computed only for children under 60 months."""
    out = who_lms.zscores(sex=[1, 1], age_days=[1820, 1820], age_months=[59.9, 60.0],
                          height_cm=[110.0, 110.0], weight_kg=[18.0, 18.0],
                          measured_lying=[False, False])
    assert not np.isnan(out["zlen"].iloc[0])
    assert np.isnan(out["zlen"].iloc[1])


def test_nonpositive_measures_become_na():
    """z-score-helper.R L157: a measure <= 0 yields NA rather than a nonsense z."""
    out = who_lms.zscores(sex=[1], age_days=[730], age_months=[24.0],
                          height_cm=[0.0], weight_kg=[-1.0], measured_lying=[True])
    assert np.isnan(out["zlen"].iloc[0])
    assert np.isnan(out["zwei"].iloc[0])


def test_whz_switches_table_at_731_days():
    """Weight-for-length below 731 days, weight-for-height at/above (z-score-weight-for-lenhei.R)."""
    wfl = who_lms._read_table("wflanthro")
    wfh = who_lms._read_table("wfhanthro")
    m_l = wfl[(wfl["sex"] == 1) & (wfl["length"] == 87.0)].iloc[0]["m"]
    m_h = wfh[(wfh["sex"] == 1) & (wfh["height"] == 87.0)].iloc[0]["m"]
    assert m_l != pytest.approx(m_h), "test is vacuous if the two tables agree at 87 cm"
    # Same child measurement, one day either side of the switch, position matching the basis.
    out = who_lms.zscores(sex=[1, 1], age_days=[730, 731], age_months=[24.0, 24.0],
                          height_cm=[87.0, 87.0], weight_kg=[m_l, m_h],
                          measured_lying=[True, False])
    assert out["zwfl"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert out["zwfl"].iloc[1] == pytest.approx(0.0, abs=1e-9)


def test_out_of_table_age_yields_na_not_extrapolation():
    out = who_lms.zscores(sex=[1], age_days=[5000], age_months=[59.0],
                          height_cm=[100.0], weight_kg=[15.0], measured_lying=[False])
    assert np.isnan(out["zlen"].iloc[0])
