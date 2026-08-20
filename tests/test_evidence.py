"""Tests for the evidence helpers and the cross-traceability checks."""

from __future__ import annotations

import pandas as pd

from growthref.evidence import CASCADE_ORDER, cascade_wide, check_traceability, per_survey_n, usable_pct


def _cascade():
    rows = []
    for i, step in enumerate(CASCADE_ORDER):
        rows.append({"program": "DHS", "survey": "AM72", "step": step,
                     "n": 1000 - i * 50})
    return pd.DataFrame(rows)


def test_cascade_wide_and_per_survey_n():
    w = cascade_wide(_cascade())
    assert list(w.columns) == ["program", "survey"] + CASCADE_ORDER
    n = per_survey_n(_cascade())
    assert n.loc[0, "usable_haz_n"] == 1000 - CASCADE_ORDER.index("valid_haz") * 50


def test_usable_pct():
    assert usable_pct(100, 20, 200) == 40.0
    assert usable_pct(0, 0, 0) != usable_pct(0, 0, 0)  # NaN


def test_traceability_flags_missing_column_and_unknown_ref():
    master = pd.DataFrame([{"country_iso3": "BEN", "evidence_refs": "GHOST.csv;REAL.csv"}])
    problems = check_traceability(master, ["country_iso3", "in_programs"], {"REAL.csv"})
    assert any("missing required column: in_programs" in p for p in problems)
    assert any("unknown file: GHOST.csv" in p for p in problems)


def test_traceability_passes_when_clean():
    master = pd.DataFrame([{"country_iso3": "BEN", "in_programs": "both", "evidence_refs": "REAL.csv"}])
    problems = check_traceability(master, ["country_iso3", "in_programs", "evidence_refs"], {"REAL.csv"})
    assert problems == []


def test_traceability_flags_blank_refs():
    master = pd.DataFrame([{"country_iso3": "BEN", "evidence_refs": ""}])
    problems = check_traceability(master, ["country_iso3"], {"REAL.csv"})
    assert any("empty evidence_refs" in p for p in problems)
