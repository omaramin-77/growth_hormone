"""Tests for the harmonised maternal-education decoder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growthref import education as edu


def test_unambiguous_labels_map_to_their_level():
    table = edu.resolve_value_labels({0: "no education", 1: "primary", 2: "secondary", 3: "higher"})
    assert list(table["level4"]) == [0.0, 1.0, 2.0, 3.0]
    assert list(table["level3"]) == [0.0, 0.0, 1.0, 2.0]


def test_none_primary_conflation_resolves_on_level3_but_not_level4():
    """The central reason the 3-level scale is the primary one (D9 finding 3)."""
    table = edu.resolve_value_labels({1: "Primary or none", 2: "Secondary", 3: "Higher"})
    row = table[table["code"] == 1].iloc[0]
    assert row["level3"] == 0.0, "up-to-primary is one category on the 3-level scale"
    assert np.isnan(row["level4"]), "none vs primary is unrecoverable on the 4-level scale"


def test_secondary_and_above_stays_ambiguous_on_both_scales():
    """A top category absorbing tertiary cannot be placed, and must not be guessed."""
    table = edu.resolve_value_labels({0: "Aucun", 1: "Primaire", 2: "Secondaire et plus"})
    row = table[table["code"] == 2].iloc[0]
    assert np.isnan(row["level3"])
    assert np.isnan(row["level4"])


def test_missing_and_dont_know_carry_no_level():
    table = edu.resolve_value_labels({0: "no education", 9: "Missing/DK", 8: "don't know"})
    for code in (9, 8):
        row = table[table["code"] == code].iloc[0]
        assert row["span"] == ""
        assert np.isnan(row["level3"]) and np.isnan(row["level4"])


def test_accent_and_case_insensitive():
    """'Supérieur' and 'Superieur' are the same category written two ways."""
    a = edu.resolve_value_labels({3: "Supérieur"}).iloc[0]
    b = edu.resolve_value_labels({3: "Superieur"}).iloc[0]
    assert a["level3"] == b["level3"] == 2.0


def test_unknown_label_raises_rather_than_guessing():
    with pytest.raises(edu.UnknownEducationLabel, match="not in LABEL_SPANS"):
        edu.resolve_value_labels({0: "Some entirely new category"})


def test_literal_none_label_is_no_education_not_missing():
    """XKX_2019 labels its no-education category 'None'; it must not be read as absent."""
    row = edu.resolve_value_labels({0: "None"}).iloc[0]
    assert row["level3"] == 0.0
    assert row["level4"] == 0.0


def test_encode_maps_codes_and_leaves_unlabelled_as_na():
    labels = {0: "no education", 1: "primary", 2: "secondary", 3: "higher", 9: "missing"}
    codes = pd.Series([0, 2, 3, 9, 7, None])
    level3, level4 = edu.encode(codes, labels)
    assert list(level3[:3]) == [0.0, 1.0, 2.0]
    assert np.isnan(level3.iloc[3]), "a 'missing' category carries no level"
    assert np.isnan(level3.iloc[4]), "a code with no label is NA, never guessed"
    assert np.isnan(level3.iloc[5])
    assert list(level4[:3]) == [0.0, 2.0, 3.0]


def test_level3_is_monotone_in_level4():
    """The two scales must order the same way, or the sensitivity is not comparable."""
    for span, _ in edu._RAW_SPANS:
        l3, l4 = edu.span_to_level3(span), edu.span_to_level4(span)
        if not np.isnan(l3) and not np.isnan(l4):
            assert edu._LEVEL3_OF[int(l4)] == l3


def test_every_span_table_label_is_reachable():
    """Guards against a typo leaving a label in the table that _norm can never produce."""
    for span, labels in edu._RAW_SPANS:
        for label in labels:
            assert edu._norm(label) in edu.LABEL_SPANS
            assert edu.LABEL_SPANS[edu._norm(label)] == span
