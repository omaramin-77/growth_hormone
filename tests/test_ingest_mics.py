"""Tests for MICS ingest behaviours that must not regress."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growthref import ingest_mics
from growthref.ingest_dhs import SCHEMA


def test_sentinels_are_stripped_by_threshold_not_enumeration():
    """An undocumented code must not survive as a measurement (DEVIATIONS D12)."""
    # 999.7 on height and 99.3 on weight appear in the data but were absent from the docs.
    height = pd.Series([87.5, 999.4, 999.7, 1000.0, np.nan])
    cleaned, n = ingest_mics._strip_sentinels(height, "height_cm")
    assert n == 3
    assert cleaned.iloc[0] == 87.5
    assert cleaned.iloc[1:4].isna().all()

    weight = pd.Series([12.0, 99.3, 99.9])
    cleaned_w, n_w = ingest_mics._strip_sentinels(weight, "weight_kg")
    assert n_w == 2 and cleaned_w.iloc[0] == 12.0


def test_zscore_sentinels_cover_the_9997_variant():
    z = pd.Series([-2.31, 99.97, 99.98, 99.99, -99.99])
    cleaned, n = ingest_mics._strip_sentinels(z, "zscore")
    assert n == 4, "the negative sentinel must be caught too"
    assert cleaned.iloc[0] == -2.31


def test_age_days_sentinel_threshold_catches_9999():
    """CAGED carries a 9999 no-response code in 29/39 surveys; the oldest real age is 1826."""
    age = pd.Series([1826.0, 9999.0, 730.0])
    cleaned, n = ingest_mics._strip_sentinels(age, "age_days")
    assert n == 1 and cleaned.iloc[1] is not cleaned.iloc[1] or np.isnan(cleaned.iloc[1])
    assert cleaned.iloc[0] == 1826.0


def test_who_variables_are_the_starred_ones_never_nchs():
    """The unsuffixed HAZ/WAZ/WHZ are NCHS/1977 and must never be substituted."""
    assert ingest_mics.Z_WHO_VARS == {"haz": "HAZ2", "waz": "WAZ2", "whz": "WHZ2"}
    assert set(ingest_mics.Z_WHO_VARS.values()).isdisjoint(ingest_mics.Z_NCHS_VARS.values())


def test_per_index_flag_maps_one_to_true():
    flags = ingest_mics._flag_boolean(pd.Series([0.0, 1.0, np.nan]), None, 1)
    assert list(flags[:2]) == [False, True]
    assert pd.isna(flags.iloc[2])


def test_bitwise_flag_decodes_each_index_separately():
    """FLAG is a 0-7 bitwise code: 1 = HAZ, 2 = WHZ, 4 = WAZ, summed (variable_notes 5.1)."""
    combined = pd.Series([0.0, 1.0, 2.0, 4.0, 5.0, 7.0])
    haz = ingest_mics._flag_boolean(None, combined, 1)
    whz = ingest_mics._flag_boolean(None, combined, 2)
    waz = ingest_mics._flag_boolean(None, combined, 4)
    assert list(haz) == [False, True, False, False, True, True]
    assert list(whz) == [False, False, True, False, False, True]
    assert list(waz) == [False, False, False, True, True, True]


def test_per_index_flag_wins_over_the_bitwise_fallback():
    per_index = pd.Series([1.0, 0.0])
    combined = pd.Series([0.0, 7.0])
    got = ingest_mics._flag_boolean(per_index, combined, 1)
    assert list(got) == [True, False]


def test_schema_is_shared_with_dhs_plus_provenance_only():
    """MICS must land in the same target schema, extended only by provenance columns."""
    assert not set(SCHEMA) & set(ingest_mics.EXTRA_COLUMNS)
    for col in ("child_height_cm_raw", "child_weight_kg_raw", "design_based_ci_available"):
        assert col in ingest_mics.EXTRA_COLUMNS


def test_mother_edu_years_is_not_a_mics_concept():
    """v133 has no MICS equivalent; the cross-programme covariate is the level (D9)."""
    assert "mother_edu_years" not in ingest_mics.CONCEPTS
    assert "mother_edu_level" in ingest_mics.CONCEPTS
