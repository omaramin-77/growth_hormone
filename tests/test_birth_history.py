"""Tests for the MICS birth-order derivation and its validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growthref import birth_history as bhmod


# ---------------------------------------------------------------------------
# parse_bands
# ---------------------------------------------------------------------------
def test_parse_bands_standard_mics_scheme():
    """The scheme every one of the 33 external-test surveys carrying brthord uses."""
    bands = bhmod.parse_bands({1.0: "1", 2.0: "2-3", 3.0: "4-6", 4.0: "7+"})
    assert bands == {1: (1, 1.0), 2: (2, 3.0), 3: (4, 6.0), 4: (7, float("inf"))}


def test_parse_bands_rejects_a_non_band_label():
    """A survey banding birth order differently must fail loudly, not be coerced."""
    with pytest.raises(bhmod.BandParseError, match="not a parseable band"):
        bhmod.parse_bands({1.0: "first born", 2.0: "later"})


def test_parse_bands_rejects_empty_labels():
    with pytest.raises(bhmod.BandParseError, match="no value labels"):
        bhmod.parse_bands({})


# ---------------------------------------------------------------------------
# derive_birth_order
# ---------------------------------------------------------------------------
def _history(rows):
    return pd.DataFrame(rows, columns=["HH1", "HH2", "WM3", "BHLN", "BH4C"])


def test_rank_is_by_date_within_mother():
    bh = _history([
        (1, 1, 2, 1, 2141), (1, 1, 2, 2, 2162), (1, 1, 2, 3, 2175),
        (1, 1, 5, 1, 2387),                      # a different mother restarts at 1
        (2, 1, 2, 1, 2200),                      # a different cluster restarts at 1
    ])
    assert list(bhmod.derive_birth_order(bh)) == [1.0, 2.0, 3.0, 1.0, 1.0]


def test_rank_follows_date_not_row_order():
    """Rows stored out of chronological order must still rank chronologically."""
    bh = _history([(1, 1, 2, 3, 2300), (1, 1, 2, 1, 2100), (1, 1, 2, 2, 2200)])
    assert list(bhmod.derive_birth_order(bh)) == [3.0, 1.0, 2.0]


def test_twins_take_consecutive_ranks_broken_by_line_number():
    """Twins share a century-month date; BHLN decides their order, and neither is skipped."""
    bh = _history([(1, 1, 2, 1, 2100), (1, 1, 2, 3, 2290), (1, 1, 2, 2, 2290)])
    got = bhmod.derive_birth_order(bh)
    assert sorted(got) == [1.0, 2.0, 3.0]
    assert got.iloc[2] == 2.0 and got.iloc[1] == 3.0, "lower BHLN ranks first"


def test_birth_with_no_date_is_not_ranked():
    bh = _history([(1, 1, 2, 1, 2100), (1, 1, 2, 2, np.nan), (1, 1, 2, 3, 2200)])
    got = bhmod.derive_birth_order(bh)
    assert np.isnan(got.iloc[1]), "a birth with no date gets no invented position"
    assert list(got.dropna()) == [1.0, 2.0]


def test_derive_raises_when_required_columns_absent():
    with pytest.raises(KeyError, match="cannot derive birth order"):
        bhmod.derive_birth_order(pd.DataFrame({"HH1": [1], "HH2": [1]}))


def test_derive_preserves_index_alignment():
    bh = _history([(1, 1, 2, 1, 2100), (1, 1, 2, 2, 2200)])
    bh.index = [17, 42]
    got = bhmod.derive_birth_order(bh)
    assert list(got.index) == [17, 42]


# ---------------------------------------------------------------------------
# band_containment
# ---------------------------------------------------------------------------
BANDS = {1: (1, 1.0), 2: (2, 3.0), 3: (4, 6.0), 4: (7, float("inf"))}


def test_containment_accepts_a_correct_reconstruction():
    brthord = pd.Series([1, 2, 2, 3, 3, 3, 4])
    derived = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    rate, n = bhmod.band_containment(brthord, derived, BANDS)
    assert rate == 1.0 and n == 7


def test_containment_rejects_a_mis_ordered_reconstruction():
    """The check must have power: a reversed ranking should fail it."""
    brthord = pd.Series([1, 2, 2, 3, 3, 3, 4])
    derived = pd.Series([7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    rate, _ = bhmod.band_containment(brthord, derived, BANDS)
    assert rate < 0.5


def test_containment_excludes_rather_than_assumes_agreement():
    brthord = pd.Series([1, np.nan, 2])
    derived = pd.Series([1.0, 5.0, np.nan])
    rate, n = bhmod.band_containment(brthord, derived, BANDS)
    assert n == 1 and rate == 1.0


def test_containment_reports_nan_when_nothing_comparable():
    rate, n = bhmod.band_containment(pd.Series([np.nan]), pd.Series([np.nan]), BANDS)
    assert np.isnan(rate) and n == 0


# ---------------------------------------------------------------------------
# child_birth_order
# ---------------------------------------------------------------------------
def test_only_positive_roster_lines_are_linkable():
    """BH8 is filled only for a child alive and in the household; 0/NaN mean 'not here'."""
    bh = pd.DataFrame({"HH1": [1, 1, 1], "HH2": [1, 1, 1], "BH8": [3.0, 0.0, np.nan]})
    derived = pd.Series([1.0, 2.0, 3.0])
    frame, n_linkable, n_ambiguous = bhmod.child_birth_order(bh, derived, "AN3")
    assert n_linkable == 1 and n_ambiguous == 0
    assert list(frame["AN3"]) == [3.0] and list(frame["birth_order"]) == [1.0]


def test_ambiguous_keys_are_dropped_not_resolved():
    """Two births claiming one roster line cannot both be that child; neither is guessed."""
    bh = pd.DataFrame({"HH1": [1, 1, 1], "HH2": [1, 1, 1], "BH8": [3.0, 3.0, 4.0]})
    derived = pd.Series([1.0, 2.0, 3.0])
    frame, n_linkable, n_ambiguous = bhmod.child_birth_order(bh, derived, "AN3")
    assert n_linkable == 3
    assert n_ambiguous == 2
    assert list(frame["AN3"]) == [4.0], "the contested line yields no birth order at all"


def test_same_line_in_different_households_is_not_ambiguous():
    bh = pd.DataFrame({"HH1": [1, 2], "HH2": [1, 1], "BH8": [3.0, 3.0]})
    derived = pd.Series([1.0, 1.0])
    frame, _, n_ambiguous = bhmod.child_birth_order(bh, derived, "AN3")
    assert n_ambiguous == 0 and len(frame) == 2
