"""Tests for the reclassification analysis and the normalising-disadvantage measure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growthref import reclassify


def _frame(who, cond, weights=None, **extra) -> pd.DataFrame:
    n = len(who)
    data = {"chaz_WHO": who, "chaz_COND": cond,
            "sample_weight": np.ones(n) if weights is None else weights}
    data.update(extra)
    return pd.DataFrame(data)


def test_reclassification_cells_partition_the_sample():
    rng = np.random.default_rng(0)
    df = _frame(rng.normal(-1, 1.5, 5000), rng.normal(-1, 1.5, 5000))
    table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND")
    total = sum(table[cell]["n"] for cell in
                ("both_flagged", "neither_flagged", "down_shift", "up_shift"))
    assert total == table["n_compared"]
    percentages = sum(table[cell]["pct_weighted"] for cell in
                      ("both_flagged", "neither_flagged", "down_shift", "up_shift"))
    assert percentages == pytest.approx(100.0, abs=0.01)


def test_down_and_up_shift_have_the_stated_directions():
    """down-shift = WHO flags, conditional does not; up-shift = the reverse."""
    df = _frame(who=[-3.0, -1.0, -3.0, -1.0], cond=[-1.0, -3.0, -3.0, -1.0])
    table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND")
    assert table["down_shift"]["n"] == 1
    assert table["up_shift"]["n"] == 1
    assert table["both_flagged"]["n"] == 1
    assert table["neither_flagged"]["n"] == 1


def test_reclassification_is_weighted():
    df = _frame(who=[-3.0, -1.0], cond=[-1.0, -1.0], weights=[9.0, 1.0])
    table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND")
    assert table["down_shift"]["pct_weighted"] == pytest.approx(90.0)
    assert table["who_flagged_pct"] == pytest.approx(90.0)


def test_children_missing_either_score_are_excluded_not_assumed():
    df = _frame(who=[-3.0, np.nan, -3.0], cond=[-1.0, -1.0, np.nan])
    table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND")
    assert table["n_compared"] == 1


def test_cutpoint_is_respected():
    df = _frame(who=[-2.4, -2.4], cond=[-1.0, -1.0])
    assert reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND", -2.0
                                             )["down_shift"]["n"] == 2
    assert reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND", -2.5
                                             )["down_shift"]["n"] == 0


def test_net_change_matches_the_two_flagged_shares():
    rng = np.random.default_rng(1)
    df = _frame(rng.normal(-1.5, 1.2, 3000), rng.normal(-1.0, 1.0, 3000))
    table = reclassify.reclassification_table(df, "chaz_WHO", "chaz_COND")
    assert table["net_change_pct"] == pytest.approx(
        table["cond_flagged_pct"] - table["who_flagged_pct"], abs=1e-6)


# ---------------------------------------------------------------------------
# the normalising-disadvantage measure
# ---------------------------------------------------------------------------
def test_disadvantage_gradient_detects_flattening():
    """A reference that conditions on wealth flattens the wealth gradient in flagging.

    Constructed so the WHO-style score is strongly graded by wealth and the conditional score is
    not. The measure must show the gradient shrinking, because that shrinkage is the study's
    central interpretive hazard.
    """
    rng = np.random.default_rng(2)
    quintiles = np.repeat([1, 2, 3, 4, 5], 4000)
    who = rng.normal(-2.6 + 0.45 * (quintiles - 1), 0.7)
    cond = rng.normal(-0.9, 0.7, len(quintiles))
    df = _frame(who, cond, wealth_quintile=quintiles)
    table = reclassify.disadvantage_gradient(df, {"WHO": "chaz_WHO", "COND": "chaz_COND"})
    who_gradient = table.attrs["gradient_WHO"]
    cond_gradient = table.attrs["gradient_COND"]
    assert who_gradient > 20, "the constructed WHO gradient must be steep"
    assert abs(cond_gradient) < 5, "the constructed conditional gradient must be flat"
    assert who_gradient > cond_gradient


def test_disadvantage_gradient_reports_every_reference_supplied():
    rng = np.random.default_rng(3)
    q = np.repeat([1, 2, 3], 500)
    df = _frame(rng.normal(-2, 1, 1500), rng.normal(-1, 1, 1500), wealth_quintile=q)
    table = reclassify.disadvantage_gradient(df, {"WHO": "chaz_WHO", "COND": "chaz_COND"})
    assert {"flagged_pct_WHO", "flagged_pct_COND"} <= set(table.columns)
    assert len(table) == 3


# ---------------------------------------------------------------------------
# stratified analysis and descriptive groups
# ---------------------------------------------------------------------------
def test_stratified_reclassification_covers_every_level():
    rng = np.random.default_rng(4)
    levels = np.repeat([1, 2, 3, 4, 5], 400)
    df = _frame(rng.normal(-1.5, 1, 2000), rng.normal(-1.5, 1, 2000), wealth_quintile=levels)
    table = reclassify.stratified_reclassification(df, "chaz_WHO", "chaz_COND",
                                                   "wealth_quintile")
    assert sorted(table["level"]) == [1, 2, 3, 4, 5]
    assert (table["n"] == 400).all()


def test_enriched_phenotype_requires_both_conditions():
    df = _frame(who=[-1.0] * 4, cond=[-3.0, -3.0, -1.0, -1.0])
    df["whz"] = [0.5, -2.0, 0.5, -2.0]
    got = reclassify.enriched_phenotype(df, "chaz_COND", "whz")
    assert got["n"] == 1, "only low conditional score AND not wasted qualifies"


def test_characterise_compares_group_against_the_rest():
    df = _frame(who=[-3.0] * 20 + [-1.0] * 20, cond=[-1.0] * 20 + [-1.0] * 20)
    df["mother_height_cm"] = [150.0] * 20 + [160.0] * 20
    mask = pd.Series([True] * 20 + [False] * 20)
    table = reclassify.characterise(df, mask, ["mother_height_cm"])
    group = table[table.subset == "group"]["mean"].iloc[0]
    rest = table[table.subset == "rest"]["mean"].iloc[0]
    assert group == pytest.approx(150.0)
    assert rest == pytest.approx(160.0)


def test_classify_is_nan_safe():
    got = reclassify.classify(np.array([-3.0, np.nan, 0.0]))
    assert got[0] == 1.0 and got[2] == 0.0 and np.isnan(got[1])
