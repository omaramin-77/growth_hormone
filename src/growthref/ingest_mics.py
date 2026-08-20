"""Reads one MICS survey's ch, wm, hh and bh files and harmonises them into the same target schema
as the DHS ingest. Variable names, sentinels, flags and design variables are resolved per survey
from the files themselves rather than by analogy with DHS.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from growthref import birth_history, education, who_lms
from growthref.ingest_dhs import SCHEMA
from growthref.metadata import read_data, read_full_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"
MAPPING_PATH = REPO_ROOT / "outputs" / "manifests" / "mics_name_mapping.csv"

#: WHO-2006 z-score variables. The unsuffixed HAZ/WAZ/WHZ are NCHS/1977 and are NEVER used —
#: config `mics_zscore_reference_var: HAZ2` (variable_notes.md §5.1, DEVIATIONS D12).
Z_WHO_VARS = {"haz": "HAZ2", "waz": "WAZ2", "whz": "WHZ2"}
Z_NCHS_VARS = {"haz": "HAZ", "waz": "WAZ", "whz": "WHZ"}

#: Sentinel thresholds. A value at or above the threshold is a special code, not a measurement.
#: Thresholds rather than enumerated codes: the observed sets are wider than documented and a
#: survey may carry a code none of the inspected ones did (DEVIATIONS D12).
SENTINEL_MIN = {
    "height_cm": 999.0,   # AN11: observed 999.4/.5/.6/.7/.9
    "weight_kg": 99.0,    # AN8:  observed 99.3/.4/.5/.6/.7/.9
    "zscore": 99.0,       # HAZ2/WAZ2/WHZ2: observed 99.97/99.98/99.99
    "age_days": 5000.0,   # CAGED: 9999 in 29/39 surveys (~600 children). A no-response code,
                          # not an age -- the oldest child in scope is 1826 days.
}

#: MICS-only provenance columns appended after the shared schema.
EXTRA_COLUMNS = [
    "child_height_cm_raw", "child_weight_kg_raw",
    "haz_flagged", "waz_flagged", "whz_flagged",
    "birth_order_source", "design_based_ci_available",
]

#: Concepts read from the per-survey name mapping. Absence is recorded, never fatal.
CONCEPTS = [
    "cluster", "household", "child_line", "mother_line_ch",
    "child_age_months", "child_age_days", "child_sex",
    "child_height_cm", "child_weight_kg", "measured_lying_standing",
    "haz_who", "waz_who", "whz_who", "haz_flag", "waz_flag", "whz_flag", "anthro_flag",
    "mother_height_cm", "mother_weight_kg", "mother_edu_level",
    "woman_line", "woman_dob_cmc", "dob_cmc",
    "wealth_quintile", "wealth_score", "region", "urban_rural",
    "size_at_birth", "birth_weight_kg",
    "water_source", "sanitation_type",
    "weight_child", "psu", "stratum",
]

_MIN_MERGE_RATE = 0.95
_SURVEY_RE = re.compile(r"^(?P<iso3>[A-Z]{3})_(?P<year>\d{4})_MICS(?P<round>\d)")


def _log(msg: str) -> None:
    print(f"[ingest-mics] {msg}")


def _load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_names(survey: str) -> dict[str, dict[str, str] | None]:
    """concept -> {'variable', 'source_file'} for one survey, from the Phase-0.5 name mapping.

    A concept the mapping marks absent returns ``None`` — the caller creates an all-NA column and
    records the absence, so *the variable does not exist* is never confused with *the variable
    exists and is empty*.
    """
    mapping = pd.read_csv(MAPPING_PATH)
    sub = mapping[mapping["survey"] == survey]
    if sub.empty:
        raise KeyError(f"{survey}: absent from {MAPPING_PATH.name}; cannot resolve variables")
    out: dict[str, dict[str, str] | None] = {}
    for concept in CONCEPTS:
        row = sub[sub["concept"] == concept]
        if row.empty or pd.isna(row.iloc[0]["variable"]):
            out[concept] = None
            continue
        out[concept] = {"variable": str(row.iloc[0]["variable"]),
                        "source_file": str(row.iloc[0]["source_file"]),
                        "match_type": str(row.iloc[0].get("match_type", "")),
                        "label": str(row.iloc[0].get("label", ""))}
    return out


def _read_file(survey_dir: Path, tag: str, wanted: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read the wanted columns a MICS file actually carries; report the rest as absent."""
    path = survey_dir / f"{tag}.sav"
    if not path.exists():
        return pd.DataFrame(), list(wanted)
    available = set(read_full_metadata(path).column_names)
    present = [v for v in dict.fromkeys(wanted) if v in available]
    absent = [v for v in dict.fromkeys(wanted) if v not in available]
    if not present:
        return pd.DataFrame(), absent
    return read_data(path, usecols=present), absent


def _strip_sentinels(values: pd.Series, kind: str) -> tuple[pd.Series, int]:
    """Blank out special codes by threshold; return (cleaned, n_removed)."""
    numeric = pd.to_numeric(values, errors="coerce")
    sentinel = numeric.abs() >= SENTINEL_MIN[kind]
    return numeric.mask(sentinel), int(sentinel.sum())


def _flag_boolean(per_index: pd.Series | None, combined: pd.Series | None,
                  bit: int) -> pd.Series | None:
    """Per-index flag as a boolean, from either encoding.

    MICS carries ``HAZFLAG``/``WAZFLAG``/``WHZFLAG`` (``0 = No error``, ``1 = Error flag``) and a
    combined bitwise ``FLAG`` (``1 = HAZ``, ``2 = WHZ``, ``4 = WAZ``, summed) — variable_notes.md
    §5.1. The per-index variables are present in 39/39 surveys and are preferred; the bitwise
    variable is the documented fallback for the one survey lacking ``FLAG``'s companions.
    """
    if per_index is not None:
        numeric = pd.to_numeric(per_index, errors="coerce")
        return numeric.where(numeric.isna(), numeric == 1).astype("boolean")
    if combined is not None:
        numeric = pd.to_numeric(combined, errors="coerce")
        return numeric.where(numeric.isna(),
                             (numeric.fillna(0).astype("Int64") & bit) > 0).astype("boolean")
    return None


def load_mics_survey(survey: str) -> pd.DataFrame:
    """Load and harmonise one MICS survey into the shared Phase-1 target schema."""
    cfg = _load_config()
    if cfg.get("mics_zscore_reference_var") != "HAZ2":  # locked decision; guard against drift
        raise RuntimeError(
            f"config mics_zscore_reference_var={cfg.get('mics_zscore_reference_var')!r}; "
            "MICS ingest requires HAZ2 (WHO-2006). The unsuffixed HAZ is NCHS."
        )

    survey_dir = REPO_ROOT / cfg["paths"]["data_extracted"] / "mics" / survey
    if not survey_dir.is_dir():
        raise FileNotFoundError(f"{survey}: extracted folder not found: {survey_dir}")

    match = _SURVEY_RE.match(survey)
    country_iso3 = match.group("iso3") if match else "UNKNOWN"
    survey_year = int(match.group("year")) if match else None
    mics_round = f"MICS{match.group('round')}" if match else "UNKNOWN"

    names = resolve_names(survey)
    absent_concepts = [c for c, v in names.items() if v is None]
    if absent_concepts:
        _log(f"{survey}: concepts absent from this survey -> NA columns: {absent_concepts}")

    def var(concept: str) -> str | None:
        entry = names.get(concept)
        return entry["variable"] if entry else None

    def src(concept: str) -> str | None:
        entry = names.get(concept)
        return entry["source_file"] if entry else None

    # ---- assemble the per-file read lists from the resolved names ----------
    wanted: dict[str, list[str]] = {"ch": [], "wm": [], "hh": [], "hl": []}
    for concept in CONCEPTS:
        entry = names.get(concept)
        if entry and entry["source_file"] in wanted:
            wanted[entry["source_file"]].append(entry["variable"])
    # Keys needed for the merges regardless of which concepts resolved to them.
    wanted["ch"] += ["HH1", "HH2"]
    wanted["wm"] += ["HH1", "HH2"]
    wanted["hh"] += ["HH1", "HH2"]
    # Age at measurement, where the survey has it (2/39 — DEVIATIONS D11).
    wanted["ch"] += ["CAGED_AN", "CAGE_AN", "CAGED", "CAGE"]
    # Date of measurement and date of interview, to put age on the measurement basis (see _age).
    wanted["ch"] += ["AN13Y", "AN13M", "AN13D", "CDOI"]

    ch, ch_absent = _read_file(survey_dir, "ch", wanted["ch"])
    wm, wm_absent = _read_file(survey_dir, "wm", wanted["wm"])
    hh, hh_absent = _read_file(survey_dir, "hh", wanted["hh"])
    if ch.empty:
        raise FileNotFoundError(f"{survey}: ch.sav missing or unreadable")
    n_ch = len(ch)
    _log(f"{survey}: read ch rows={n_ch}; wm rows={len(wm)}; hh rows={len(hh)}")

    report: dict[str, Any] = {
        "survey_code": survey, "country_iso3": country_iso3, "survey_year": survey_year,
        "mics_round": mics_round, "n_rows": n_ch,
        "absent_concepts": absent_concepts,
        "absent_variables": {"ch": ch_absent, "wm": wm_absent, "hh": hh_absent},
        "merges": {}, "sentinels_removed": {},
    }

    merged = ch.copy()

    # ---- ch -> wm (mother/caregiver), on cluster + household + mother line ----
    mother_line_var = var("mother_line_ch")
    woman_line_var = var("woman_line")
    if not wm.empty and mother_line_var in merged.columns and woman_line_var in wm.columns:
        wm_ren = wm.rename(columns={woman_line_var: mother_line_var})
        dup = int(wm_ren.duplicated(subset=["HH1", "HH2", mother_line_var]).sum())
        if dup:
            _log(f"{survey}: WARNING wm has {dup} duplicate (HH1,HH2,line) rows -> dropping all "
                 "ambiguous keys rather than choosing one")
            ambiguous = wm_ren.duplicated(subset=["HH1", "HH2", mother_line_var], keep=False)
            wm_ren = wm_ren.loc[~ambiguous]
        before = len(merged)
        merged = merged.merge(wm_ren, on=["HH1", "HH2", mother_line_var], how="left",
                              indicator="_m_wm", suffixes=("", "_wm"))
        matched = int((merged["_m_wm"] == "both").sum())
        rate = matched / before if before else 0.0
        _log(f"{survey}: ch->wm merge: input={before} -> matched={matched} ({rate:.2%}), "
             f"output={len(merged)}")
        report["merges"]["ch_wm"] = {"input": before, "matched": matched,
                                     "rate": round(rate, 5), "output": len(merged),
                                     "ambiguous_dropped": dup}
        if rate < _MIN_MERGE_RATE:
            _log(f"{survey}: NOTE ch->wm match rate {rate:.2%} < {_MIN_MERGE_RATE:.0%}. Unlike "
                 "the DHS KR->IR merge this is not necessarily an error: ch.sav covers every "
                 "under-five in the household, wm.sav only interviewed women 15-49. Recorded; "
                 "the unmatched children get NA maternal covariates, never imputed values.")
    else:
        report["merges"]["ch_wm"] = {"input": n_ch, "matched": 0, "rate": 0.0,
                                     "output": n_ch, "note": "mother/woman line unresolved"}
        _log(f"{survey}: ch->wm merge SKIPPED (mother/woman line unresolved)")

    # ---- ch -> hh (household), on cluster + household ----------------------
    if not hh.empty:
        dup = int(hh.duplicated(subset=["HH1", "HH2"]).sum())
        hh_use = hh.loc[~hh.duplicated(subset=["HH1", "HH2"], keep=False)] if dup else hh
        before = len(merged)
        merged = merged.merge(hh_use, on=["HH1", "HH2"], how="left", indicator="_m_hh",
                              suffixes=("", "_hh"))
        matched = int((merged["_m_hh"] == "both").sum())
        rate = matched / before if before else 0.0
        _log(f"{survey}: ch->hh merge: input={before} -> matched={matched} ({rate:.2%})")
        report["merges"]["ch_hh"] = {"input": before, "matched": matched,
                                     "rate": round(rate, 5), "output": len(merged),
                                     "ambiguous_dropped": dup}

    # ---- birth order from the birth history (DEVIATIONS D10) ---------------
    child_line_var = var("child_line") or "AN3"
    birth_order, bo_source = _birth_order(survey_dir, merged, child_line_var, survey, report)

    # ---- measurements: strip sentinels by threshold, keep the raw value -----
    height_raw = pd.to_numeric(merged.get(var("child_height_cm")), errors="coerce") \
        if var("child_height_cm") else pd.Series(np.nan, index=merged.index)
    weight_raw = pd.to_numeric(merged.get(var("child_weight_kg")), errors="coerce") \
        if var("child_weight_kg") else pd.Series(np.nan, index=merged.index)
    height, n_h = _strip_sentinels(height_raw, "height_cm")
    weight, n_w = _strip_sentinels(weight_raw, "weight_kg")
    report["sentinels_removed"]["child_height_cm"] = n_h
    report["sentinels_removed"]["child_weight_kg"] = n_w

    # ---- WHO-2006 z-scores (never the NCHS variants) -----------------------
    supplied: dict[str, pd.Series] = {}
    for key, who_var in Z_WHO_VARS.items():
        column = merged.get(who_var)
        if column is None:
            supplied[key] = pd.Series(np.nan, index=merged.index)
            report["sentinels_removed"][who_var] = 0
            continue
        cleaned, n_z = _strip_sentinels(column, "zscore")
        supplied[key] = cleaned
        report["sentinels_removed"][who_var] = n_z
    _log(f"{survey}: sentinels removed -> {report['sentinels_removed']}")

    # ---- flags -------------------------------------------------------------
    combined = merged.get(var("anthro_flag")) if var("anthro_flag") else None
    flags = {
        "haz": _flag_boolean(merged.get(var("haz_flag")), combined, 1),
        "whz": _flag_boolean(merged.get(var("whz_flag")), combined, 2),
        "waz": _flag_boolean(merged.get(var("waz_flag")), combined, 4),
    }
    for key, series in flags.items():
        report[f"pct_{key}_flagged"] = (round(100 * float(series.fillna(False).mean()), 3)
                                        if series is not None else None)

    # ---- age ---------------------------------------------------------------
    age_days, age_months, age_source = _age(merged, names, survey)
    report["age_days_source"] = age_source

    # ---- measured lying/standing ------------------------------------------
    # AN12: 1 = LYING DOWN, 2 = STANDING UP, 9 = NO RESPONSE (file codebook; same direction as
    # DHS hw15 — variable_notes.md §3b). 9 becomes NA, never coerced to a position.
    lying_var = var("measured_lying_standing")
    measured_lying = pd.Series(pd.NA, index=merged.index, dtype="boolean")
    if lying_var and lying_var in merged.columns:
        position = pd.to_numeric(merged[lying_var], errors="coerce")
        measured_lying[position == 1] = True
        measured_lying[position == 2] = False

    # ---- maternal education, decoded from this survey's own value labels ---
    edu2, edu3, edu4 = _education(survey_dir, merged, names, survey, report)

    # ---- mother's age at this child's birth --------------------------------
    child_dob = pd.to_numeric(merged.get(var("dob_cmc")), errors="coerce") \
        if var("dob_cmc") else pd.Series(np.nan, index=merged.index)
    woman_dob = pd.to_numeric(merged.get(var("woman_dob_cmc")), errors="coerce") \
        if var("woman_dob_cmc") else pd.Series(np.nan, index=merged.index)
    mother_age_at_birth = (child_dob - woman_dob) / 12.0

    # ---- design ------------------------------------------------------------
    psu = merged.get(var("psu")) if var("psu") else None
    stratum = merged.get(var("stratum")) if var("stratum") else None
    has_psu = psu is not None and pd.to_numeric(psu, errors="coerce").notna().any()
    has_stratum = stratum is not None and pd.to_numeric(stratum, errors="coerce").notna().any()
    design_ok = bool(has_psu and has_stratum)
    report["design_based_ci_available"] = design_ok
    report["has_psu"], report["has_stratum"] = bool(has_psu), bool(has_stratum)
    if not design_ok:
        _log(f"{survey}: design_based_ci_available=False (psu={has_psu}, stratum={has_stratum}) "
             "— reported unweighted-design rather than inventing a design")

    # ---- assemble ----------------------------------------------------------
    out = pd.DataFrame(index=merged.index)
    out["survey_code"] = survey
    out["program"] = "MICS"
    out["country_iso3"] = country_iso3
    out["survey_year"] = survey_year
    out["cluster"] = merged.get("HH1")
    out["household"] = merged.get("HH2")
    out["mother_line"] = merged.get(mother_line_var) if mother_line_var else np.nan
    out["child_age_months"] = age_months
    out["child_age_days"] = age_days
    out["age_days_source"] = age_source
    # The DHS-only hw1-vs-dates consistency diagnostic has no MICS analogue: MICS supplies the
    # age in days directly rather than date parts we reconstruct from. NA, not a fabricated 0.
    out["age_hw1_gap_months"] = np.nan
    out["child_sex"] = merged.get(var("child_sex")) if var("child_sex") else np.nan
    out["child_height_cm"] = height
    out["child_weight_kg"] = weight
    out["measured_lying"] = measured_lying
    out["haz_dhs_supplied"] = supplied["haz"]
    out["waz_dhs_supplied"] = supplied["waz"]
    out["whz_dhs_supplied"] = supplied["whz"]
    # DHS hw13 (result of measurement) has no MICS equivalent; MICS marks an unsuccessful
    # measurement by the sentinel codes already stripped above. Left NA rather than fabricated,
    # and Phase 2 uses measurement presence instead.
    out["measure_status"] = np.nan
    out["mother_height_cm"] = (merged.get(var("mother_height_cm"))
                               if var("mother_height_cm") else np.nan)
    out["mother_weight_kg"] = (merged.get(var("mother_weight_kg"))
                               if var("mother_weight_kg") else np.nan)
    out["mother_age_at_birth"] = mother_age_at_birth
    out["mother_edu_years"] = np.nan          # not constructible in MICS (DEVIATIONS D9)
    out["mother_edu_level2"] = edu2
    out["mother_edu_level3"] = edu3
    out["mother_edu_level4"] = edu4
    out["wealth_quintile"] = merged.get(var("wealth_quintile")) if var("wealth_quintile") else np.nan
    out["wealth_score"] = merged.get(var("wealth_score")) if var("wealth_score") else np.nan
    out["region"] = merged.get(var("region")) if var("region") else np.nan
    out["urban_rural"] = merged.get(var("urban_rural")) if var("urban_rural") else np.nan
    out["birth_order"] = birth_order
    out["size_at_birth"] = merged.get(var("size_at_birth")) if var("size_at_birth") else np.nan
    out["birth_weight_kg"] = merged.get(var("birth_weight_kg")) if var("birth_weight_kg") else np.nan
    out["months_breastfed"] = np.nan          # MICS carries ever/still breastfed, not duration
    out["water_source"] = merged.get(var("water_source")) if var("water_source") else np.nan
    out["sanitation_type"] = merged.get(var("sanitation_type")) if var("sanitation_type") else np.nan
    out["sample_weight"] = merged.get(var("weight_child")) if var("weight_child") else np.nan
    out["psu"] = psu if psu is not None else np.nan
    out["strata"] = stratum if stratum is not None else np.nan

    # MICS-only provenance
    out["child_height_cm_raw"] = height_raw
    out["child_weight_kg_raw"] = weight_raw
    out["haz_flagged"] = flags["haz"] if flags["haz"] is not None else pd.NA
    out["waz_flagged"] = flags["waz"] if flags["waz"] is not None else pd.NA
    out["whz_flagged"] = flags["whz"] if flags["whz"] is not None else pd.NA
    out["birth_order_source"] = bo_source
    out["design_based_ci_available"] = design_ok

    out = out[SCHEMA + EXTRA_COLUMNS]
    assert len(out) == n_ch, "ingest must not drop rows"

    report["coverage"] = {
        col: {"n_non_missing": int(out[col].notna().sum()),
              "pct_non_missing": round(100 * float(out[col].notna().mean()), 1)}
        for col in out.columns
    }
    out.attrs["report"] = report
    return out


def _measurement_month_offset(merged: pd.DataFrame) -> pd.Series | None:
    """Whole months between the date of interview and the date of measurement, or None.

    Positive means the interview came *after* the measurement, so the age at interview overstates
    the age at measurement by that many months.
    """
    if not {"AN13Y", "AN13M", "CDOI"} <= set(merged.columns):
        return None
    year = pd.to_numeric(merged["AN13Y"], errors="coerce")
    month = pd.to_numeric(merged["AN13M"], errors="coerce")
    interview = pd.to_numeric(merged["CDOI"], errors="coerce")
    valid = year.between(1900, 2100) & month.between(1, 12) & interview.notna()
    measured_cmc = (year - 1900) * 12 + month
    offset = (interview - measured_cmc).where(valid)
    # A |offset| beyond a year is a corrupt date, not a real gap; leave those children uncorrected.
    return offset.where(offset.abs() <= 12, 0.0)


def _birth_order(survey_dir: Path, merged: pd.DataFrame, child_line_var: str,
                 survey: str, report: dict) -> tuple[pd.Series, str]:
    """Derived birth order merged onto the child rows (see :mod:`growthref.birth_history`)."""
    bh_path = survey_dir / "bh.sav"
    empty = pd.Series(np.nan, index=merged.index)
    if not bh_path.exists():
        report["birth_order"] = {"status": "BH_ABSENT_FROM_ARCHIVE", "pct_non_missing": 0.0}
        _log(f"{survey}: no birth history -> birth_order NA for all children (recorded, "
             "never imputed)")
        return empty, "unavailable_no_birth_history"

    meta = read_full_metadata(bh_path)
    available = set(meta.column_names)
    woman_key = "WM3" if "WM3" in available else ("LN" if "LN" in available else None)
    needed = {"HH1", "HH2", "BH8", "BH4C", "brthord"}
    if woman_key is None or not needed <= available:
        report["birth_order"] = {"status": "MISSING_CORE_VARIABLES", "pct_non_missing": 0.0}
        return empty, "unavailable_missing_variables"

    cols = ["HH1", "HH2", woman_key, "BH8", "BH4C", "brthord"]
    if "BHLN" in available:
        cols.append("BHLN")
    bh = read_data(bh_path, usecols=cols)

    derived = birth_history.derive_birth_order(bh, woman_key)
    bands = birth_history.parse_bands(meta.variable_value_labels.get("brthord", {}))
    containment, n_cmp = birth_history.band_containment(bh["brthord"], derived, bands)
    if np.isnan(containment) or containment < 0.999:
        report["birth_order"] = {"status": "SEMANTICS_UNVERIFIED",
                                 "band_containment": None if np.isnan(containment)
                                 else round(containment, 5), "pct_non_missing": 0.0}
        _log(f"{survey}: birth-order reconstruction failed validation "
             f"(band containment {containment}) -> NA for all children")
        return empty, "unavailable_failed_validation"

    link, n_linkable, n_ambiguous = birth_history.child_birth_order(bh, derived, child_line_var)
    keys = ["HH1", "HH2", child_line_var]
    if not set(keys) <= set(merged.columns):
        report["birth_order"] = {"status": "CH_KEYS_MISSING", "pct_non_missing": 0.0}
        return empty, "unavailable_child_key_missing"

    joined = merged[keys].merge(link, on=keys, how="left")
    joined.index = merged.index
    order = joined["birth_order"]
    report["birth_order"] = {
        "status": "USABLE",
        "band_containment": round(containment, 5),
        "band_containment_n": n_cmp,
        "n_linkable_births": n_linkable,
        "n_ambiguous_keys_dropped": n_ambiguous,
        "pct_non_missing": round(100 * float(order.notna().mean()), 2),
    }
    _log(f"{survey}: birth_order derived (band containment {containment:.5f}); "
         f"{order.notna().mean():.1%} of children linked, {n_ambiguous} ambiguous keys dropped")
    return order, "derived_from_birth_history"


def _age(merged: pd.DataFrame, names: dict, survey: str) -> tuple[pd.Series, pd.Series, str]:
    """Age in days and months, on the **age-at-measurement** basis wherever the data allow.

    The WHO-2006 z-score is defined on the child's age when measured (Guide §11.4), which is not
    always the interview date: anthropometry can be taken at a later visit. MICS supplies:

    * ``CAGED_AN`` — age in days at measurement. Exact, but present in only 2/39 surveys
      (DEVIATIONS D11).
    * ``CAGED`` — age in days at *interview*. Present in 39/39.
    * ``AN13Y``/``AN13M`` — date of measurement (36/39) and ``CDOI`` — date of interview, both
      century-month codes, giving the whole-month offset between the two.

    A correction shifting ``CAGED`` onto the measurement month using those dates was implemented
    and tested **uniformly across all 39 surveys**. It was then **reverted**: it raises
    CUB_2019's reproduction from r = 0.981 to r = 0.999 but lowers 21 other surveys, taking the
    gate from 37/39 to 16/39. That is evidence that MICS's own z-score pipeline used the
    ``CAGED`` basis in almost every survey, so ``CAGED`` is used unmodified. Retaining a change
    that helps one survey and harms twenty-one would be tuning to a result. The residual for
    CUB_2019 and IRQ_2018 is reported by the gate instead (DEVIATIONS D13).

    ``CAGED`` also carries a ``9999`` no-response code in 29/39 surveys; it is stripped here by
    threshold, like the other MICS sentinels (DEVIATIONS D12).
    """
    if "CAGED_AN" in merged.columns and pd.to_numeric(
            merged["CAGED_AN"], errors="coerce").notna().any():
        days, n_sent = _strip_sentinels(merged["CAGED_AN"], "age_days")
        source = "CAGED_AN (age at measurement)"
    elif "CAGED" in merged.columns:
        days, n_sent = _strip_sentinels(merged["CAGED"], "age_days")
        source = "CAGED (age at interview)"
        # NOT corrected to the measurement month. The correction was implemented, applied
        # uniformly and tested (see the docstring): it improves CUB_2019 markedly but degrades
        # 21 other surveys, taking the gate from 37/39 to 16/39. The evidence is therefore that
        # MICS computed its stored z-scores on the CAGED basis in almost every survey. Keeping a
        # change that helps one survey and harms twenty-one would be tuning, so it is reverted
        # and the residual for CUB_2019 and IRQ_2018 is reported instead (DEVIATIONS D13).
        n_shifted = 0
    else:
        days = pd.Series(np.nan, index=merged.index)
        source, n_sent = "unresolved", 0
    if n_sent:
        _log(f"{survey}: stripped {n_sent} age-in-days sentinel value(s)")

    if "CAGE_AN" in merged.columns and pd.to_numeric(
            merged["CAGE_AN"], errors="coerce").notna().any():
        months = pd.to_numeric(merged["CAGE_AN"], errors="coerce")
    elif "CAGE" in merged.columns:
        months = pd.to_numeric(merged["CAGE"], errors="coerce")
    else:
        months = pd.Series(np.nan, index=merged.index)
    _log(f"{survey}: age source = {source}")
    return days, months, source


def _education(survey_dir: Path, merged: pd.DataFrame, names: dict, survey: str,
               report: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Harmonised maternal education, decoded from this survey's own value labels."""
    entry = names.get("mother_edu_level")
    empty = pd.Series(np.nan, index=merged.index)
    if entry is None or entry["variable"] not in merged.columns:
        report["education"] = {"status": "VARIABLE_ABSENT"}
        return empty, empty, empty
    source_file = entry["source_file"]
    path = survey_dir / f"{source_file}.sav"
    if not path.exists():
        report["education"] = {"status": "SOURCE_FILE_MISSING"}
        return empty, empty, empty
    value_labels = read_full_metadata(path).variable_value_labels.get(entry["variable"], {})
    if not value_labels:
        report["education"] = {"status": "NO_VALUE_LABELS"}
        return empty, empty, empty
    level2, level3, level4 = education.encode_all(merged[entry["variable"]], value_labels)
    report["education"] = {
        "status": "OK", "variable": entry["variable"],
        "pct_level2": round(100 * float(level2.notna().mean()), 2),
        "pct_level3": round(100 * float(level3.notna().mean()), 2),
        "pct_level4": round(100 * float(level4.notna().mean()), 2),
    }
    _log(f"{survey}: mother_edu_level3 non-missing {level3.notna().mean():.2%}; "
         f"level4 {level4.notna().mean():.2%}")
    return level2, level3, level4
