"""Tests for growthref.naming — DHS filename and MICS folder parsing."""

from __future__ import annotations

import pytest

from growthref.naming import (
    DHS_COUNTRY,
    REGION,
    parse_dhs_filename,
    parse_mics_folder,
)


# --------------------------------------------------------------------------- DHS


def test_dhs_standard_kr_file():
    r = parse_dhs_filename("AMKR72DT.zip")
    assert r.ok
    assert r.country_code == "AM"
    assert r.country_name == "Armenia"
    assert r.country_iso3 == "ARM"
    assert r.recode_type == "KR"
    assert r.version == "72"
    assert r.format == "DT"
    assert r.region == "Europe & Central Asia"
    assert r.survey_stem == "AM72"


def test_dhs_handles_missing_extension_and_case():
    assert parse_dhs_filename("amkr72dt").recode_type == "KR"
    assert parse_dhs_filename("IAIR7EDT.ZIP").country_name == "India"


def test_dhs_alnum_version_field():
    # Ethiopia phase 8A, Ghana phase 8C, DR phase 6A — VV carries a letter.
    assert parse_dhs_filename("ETKR8ADT.zip").version == "8A"
    assert parse_dhs_filename("GHIR8CDT.zip").version == "8C"
    assert parse_dhs_filename("DRKR6ADT.zip").version == "6A"


@pytest.mark.parametrize(
    "fname,recode",
    [
        ("KKHW41DT.zip", "HW"),  # WHO Height/Weight scores file
        ("MAHW42DT.zip", "HW"),
        ("KKWI42DT.zip", "WI"),  # wealth index
        ("PKSQ71DT.zip", "SQ"),  # supplemental
        ("BDVA81DT.zip", "VA"),  # verbal autopsy
    ],
)
def test_dhs_special_recodes(fname, recode):
    r = parse_dhs_filename(fname)
    assert r.ok
    assert r.recode_type == recode


def test_dhs_survey_stem_groups_recodes_of_one_survey():
    # All recodes of the Nigeria 2023-24 survey share stem NG8B.
    stems = {parse_dhs_filename(f"NG{rc}8BDT.zip").survey_stem for rc in ("KR", "IR", "PR")}
    assert stems == {"NG8B"}


def test_dhs_unknown_country_is_surfaced_not_guessed():
    r = parse_dhs_filename("ZZKR71DT.zip")
    assert not r.ok
    assert r.country_name == "UNKNOWN"
    assert "not in DHS_COUNTRY" in r.note


def test_dhs_malformed_stem_flagged():
    r = parse_dhs_filename("readme.txt")
    assert not r.ok
    assert "does not match" in r.note


# -------------------------------------------------------------------------- MICS


def test_mics_clean_national_folder():
    r = parse_mics_folder("AFG_2022_MICS6_v01_M")
    assert r.ok
    assert r.country_iso3 == "AFG"
    assert r.year == 2022
    assert r.round == "MICS6"
    assert r.subpopulation == ""
    assert r.region == "South & Southeast Asia"


def test_mics_mics7_round():
    r = parse_mics_folder("NPL_2024_MICS7_v01_M")
    assert r.ok
    assert r.round == "MICS7"
    assert r.year == 2024


def test_mics_parenthesized_special_population_is_flagged():
    r = parse_mics_folder("XKX(Roma, Ashkali, and Egyptian Communities)_2019_MICS6_v01_M")
    assert r.country_iso3 == "XKX"
    assert r.year == 2019
    assert r.round == "MICS6"
    assert r.subpopulation == "Roma, Ashkali, and Egyptian Communities"
    assert not r.ok  # commas/spaces inside parens, still parsed, but flagged
    assert "special-population" in r.note


def test_mics_subnational_pakistan_provinces_flagged():
    r = parse_mics_folder("PAK(Balochistan)_2019_MICS6_v01_M")
    assert r.country_iso3 == "PAK"
    assert r.subpopulation == "Balochistan"
    assert not r.ok


def test_mics_roma_settlements_variants_flagged():
    for name in (
        "MKD(Roma Settlements)_2018_MICS6_v01_M",
        "MNE(Roma Settlements)_2018_MICS6_v01_M",
        "SRB(Roma Settlements)_2019_MICS6_v01_M",
    ):
        r = parse_mics_folder(name)
        assert not r.ok
        assert r.subpopulation == "Roma Settlements"


def test_mics_unparseable_folder():
    r = parse_mics_folder("not-a-survey-folder")
    assert not r.ok
    assert "does not match" in r.note


# ---------------------------------------------------------------- table integrity


def test_every_dhs_country_iso3_has_a_region():
    missing = {code: iso3 for code, (_, iso3) in DHS_COUNTRY.items() if iso3 not in REGION}
    assert not missing, f"DHS ISO3s absent from REGION map: {missing}"
