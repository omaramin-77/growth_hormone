"""Tests for growthref.metadata — label matching, recode-file lookup, metadata read."""

from __future__ import annotations

from pathlib import Path

import pytest

from growthref.metadata import (
    DHS_IR_VARS,
    DHS_KR_VARS,
    find_recode_file,
    label_matches,
    read_var_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DHS_EXTRACTED = REPO_ROOT / "data" / "extracted" / "dhs"


# ----------------------------------------------------------------- label_matches


@pytest.mark.parametrize(
    "label,expected",
    [
        ("child's height in centimeters (1 decimal)", "height"),
        ("Child's length or height (centimetres)", "height"),  # both present; height wins
        ("child measured lying down (recumbent length)", "length"),
        ("respondent's weight in kilograms (1 decimal)", "weight"),
        ("Age of child when anthropometric measures were taken", "age"),
        ("anthropometric result", "anthro"),
        ("current age of child in months", "age"),
    ],
)
def test_label_matches_hits(label, expected):
    assert label_matches(label) == expected


@pytest.mark.parametrize(
    "label",
    [
        "vaccination coverage",       # contains 'age' but not as a word
        "percentage of households",   # 'age' inside 'percentage'
        "message to respondent",      # 'age' inside 'message'
        "region of residence",
        "",
        None,
    ],
)
def test_label_matches_avoids_age_false_positives(label):
    assert label_matches(label) is None


def test_label_matches_age_word_boundary_true():
    assert label_matches("mother's age at birth") == "age"


# --------------------------------------------------------------- var-list sanity


def test_var_lists_are_deduplicated_within_recode():
    assert len(DHS_KR_VARS) == len(set(DHS_KR_VARS))
    assert len(DHS_IR_VARS) == len(set(DHS_IR_VARS))


def test_shared_keys_present_in_both_recode_lists():
    for key in ("v001", "v002", "v003"):
        assert key in DHS_KR_VARS and key in DHS_IR_VARS


# ----------------------------------------------- real-file reads (skip if absent)


def _sample_survey_dir() -> Path | None:
    if not DHS_EXTRACTED.exists():
        return None
    dirs = [d for d in DHS_EXTRACTED.iterdir() if d.is_dir()]
    return dirs[0] if dirs else None


def test_find_recode_file_on_real_survey():
    d = _sample_survey_dir()
    if d is None:
        pytest.skip("no extracted DHS surveys present")
    kr = find_recode_file(d, "KR")
    ir = find_recode_file(d, "IR")
    assert kr is not None and kr.suffix.lower() == ".dta"
    assert ir is not None and ir.suffix.lower() == ".dta"
    assert find_recode_file(d, "ZZ") is None


def test_read_var_metadata_loads_names_and_labels():
    d = _sample_survey_dir()
    if d is None:
        pytest.skip("no extracted DHS surveys present")
    kr = find_recode_file(d, "KR")
    names, labels = read_var_metadata(kr)
    # Core anthropometry variables exist in every KR file.
    assert {"hw3", "hw70", "v001"} <= names
    assert isinstance(labels.get("hw3"), str) and labels["hw3"]


# ---------------------------------------------------------------------------
# Extraction outcome classification (docs/DEVIATIONS.md D10)
# ---------------------------------------------------------------------------
def test_classify_extraction_distinguishes_data_limitation_from_pipeline_bug():
    from growthref.metadata import classify_extraction

    # The archive never had it -> a fact about the data.
    assert classify_extraction(in_archive=False, extracted=False) == "ABSENT_FROM_ARCHIVE"
    # The archive had it and we still do not -> our bug, never reportable as a data limitation.
    assert classify_extraction(in_archive=True, extracted=False) == "EXTRACTION_FAILED"
    assert classify_extraction(in_archive=True, extracted=True) == "EXTRACTED"
    # Extracted without having been seen in the archive can only mean a stale leftover file;
    # it must still report as extracted rather than silently as absent.
    assert classify_extraction(in_archive=False, extracted=True) == "EXTRACTED"


def test_mics_extract_files_is_a_superset_of_the_mapping_files():
    from growthref.metadata import MICS_EXTRACT_FILES, MICS_FILES

    assert set(MICS_FILES) < set(MICS_EXTRACT_FILES)
    assert "bh.sav" in MICS_EXTRACT_FILES
    assert "bh.sav" not in MICS_FILES, "adding bh to MICS_FILES would change mics_name_mapping"
