"""Tests for the target-list MICS variable mapper."""

from __future__ import annotations

from growthref.mics_map import MICS_TARGETS, Target, _resolve_one


def _meta(**files):
    """Build a {tag: (names, labels)} metadata dict from {tag: {var: label}}."""
    return {tag: (set(varmap), dict(varmap)) for tag, varmap in files.items()}


def test_exact_match_wins_and_is_high_confidence():
    t = Target("wealth_quintile", "socioeconomic", ["windex5"], ("hh", "ch"))
    meta = _meta(hh={"windex5": "Wealth index quintile"}, ch={"melevel": "Mother's education"})
    var, label, src, mtype, conf, ambig = _resolve_one(t, meta)
    assert var == "windex5" and src == "hh" and mtype == "exact" and conf == "high"


def test_candidate_preference_order():
    t = Target("haz_who", "anthro", ["HAZ2"], ("ch",))
    meta = _meta(ch={"HAZ2": "Height for age z-score WHO", "HAZ": "Height for age z-score NCHS"})
    var, *_ = _resolve_one(t, meta)
    assert var == "HAZ2"  # WHO variant preferred, not the NCHS HAZ


def test_absent_when_no_candidate_present():
    t = Target("mother_height_cm", "maternal", ["WAN9"], ("wm",))
    meta = _meta(wm={"WB4": "Age of woman"})
    var, label, src, mtype, conf, ambig = _resolve_one(t, meta)
    assert var == "" and mtype == "absent" and conf == "none"


def test_ambiguity_recorded_when_candidate_in_multiple_files():
    t = Target("stratum", "design", ["stratum"], ("ch", "hh"))
    meta = _meta(ch={"stratum": "Stratum"}, hh={"stratum": "Stratum"})
    var, label, src, mtype, conf, ambig = _resolve_one(t, meta)
    assert var == "stratum" and "stratum@hh" in ambig


def test_target_concepts_are_unique():
    concepts = [t.concept for t in MICS_TARGETS]
    assert len(concepts) == len(set(concepts))
