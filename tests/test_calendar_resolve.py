"""Tests for DHS survey-year calendar resolution."""

from __future__ import annotations

from growthref.calendar_resolve import resolve_year

YMIN, YMAX = 1985, 2027


def test_gregorian_self_dating():
    # Egypt-like: v007 == v008-derived year, both plausible Gregorian.
    r = resolve_year("EG61", 2014.0, 1373.0, year_min=YMIN, year_max=YMAX)
    assert r.calendar_system == "Gregorian"
    assert r.gregorian_year == 2014
    assert r.conversion_confidence == "high"
    assert r.raw_reported_year == 2014  # raw preserved


def test_two_digit_year_normalised_but_raw_preserved():
    # Kazakhstan 1999 DHS-IV: v007 stored as 99; v008-derived 1999.
    r = resolve_year("KK42", 99.0, 1196.0, year_min=YMIN, year_max=YMAX)
    assert r.calendar_system == "Gregorian"
    assert r.gregorian_year == 1999
    assert r.raw_reported_year == 99          # as-stored raw is NOT overwritten
    assert "2-digit" in r.note


def test_documented_bikram_sambat_conversion():
    # Nepal NP82: v007 2078 BS -> documented Gregorian 2022.
    r = resolve_year("NP82", 2078.0, 2147.0, year_min=YMIN, year_max=YMAX)
    assert r.calendar_system == "Bikram Sambat"
    assert r.gregorian_year == 2022
    assert r.conversion_confidence == "high"
    assert r.raw_reported_year == 2078        # raw preserved, never overwritten
    assert "FR379" in r.conversion_source or "Nepal DHS 2022" in r.conversion_source


def test_unresolved_when_out_of_window_and_undocumented():
    r = resolve_year("XX99", 3000.0, 5000.0, year_min=YMIN, year_max=YMAX)
    assert r.calendar_system == "UNRESOLVED"
    assert r.gregorian_year is None
    assert r.conversion_confidence == "low"
