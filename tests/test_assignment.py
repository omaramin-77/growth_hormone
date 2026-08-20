"""Tests for the train / external-test country assignment rule."""

from __future__ import annotations

from growthref.assignment import assign_country


def test_dhs_only_goes_to_train():
    assert assign_country(True, False, 2018, None, True) == ("train", "DHS only")


def test_mics_only_goes_to_external():
    assert assign_country(False, True, None, 2021, False) == ("external", "MICS only")


def test_overlap_default_is_train():
    a, _ = assign_country(True, True, 2022, 2019, True)  # DHS newer
    assert a == "train"


def test_overlap_dhs_slightly_older_still_train():
    # HND: DHS 2012 vs MICS 2019 = 7 years -> not > 8 -> train
    assert assign_country(True, True, 2012, 2019, True)[0] == "train"


def test_boundary_exactly_8_years_is_train():
    # "more than 8 years" is strict: a difference of exactly 8 stays with DHS.
    assert assign_country(True, True, 2011, 2019, True)[0] == "train"


def test_overlap_dhs_more_than_8y_older_goes_external():
    # KGZ: 2012 vs 2023 = 11 years
    a, reason = assign_country(True, True, 2012, 2023, True)
    assert a == "external" and ">8y older" in reason


def test_overlap_very_old_dhs_goes_external():
    # KAZ: 1999 vs 2024 = 25 years
    assert assign_country(True, True, 1999, 2024, True)[0] == "external"


def test_missing_v438_forces_external():
    # even if contemporaneous, no maternal height -> keep MICS
    a, reason = assign_country(True, True, 2020, 2021, False)
    assert a == "external" and "v438" in reason


def test_unknown_dhs_year_defaults_to_train():
    # non-Gregorian calendar declines the staleness comparison -> default train
    assert assign_country(True, True, None, 2024, True)[0] == "train"
