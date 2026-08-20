#!/usr/bin/env python
"""Assigns every country to either the DHS training set or the MICS external-test set, so no
country appears in both. Writes outputs/manifests/survey_assignment.csv and updates the survey
lists in config.yaml.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from growthref.assignment import assign_country
from growthref.metadata import find_recode_file
from growthref.naming import DHS_COUNTRY, load_dhs_survey_ids

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"
DHS_EX = REPO_ROOT / "data" / "extracted" / "dhs"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
CONFIG = REPO_ROOT / "config.yaml"
ASSIGN_CSV = MANIFESTS / "survey_assignment.csv"
CURRENT_YEAR = dt.date.today().year


def dhs_survey_year(stem: str) -> tuple[int | None, str]:
    """Gregorian survey year from v008 (CMC) of the survey's IR file, plus a note.

    year = 1900 + floor((v008-1)/12). Years beyond the current year indicate a non-Gregorian
    calendar (e.g. Nepal's Bikram Sambat); we do not compare those (return None) and note it.
    """
    ir = find_recode_file(DHS_EX / stem, "IR")
    if ir is None:
        return None, "no IR file"
    df, _ = pyreadstat.read_dta(str(ir), usecols=["v008"])
    cmc = df["v008"].dropna()
    if cmc.empty:
        return None, "v008 empty"
    year = int(np.floor((cmc.median() - 1) / 12) + 1900)
    if year > CURRENT_YEAR:
        return None, f"non-Gregorian calendar (v008->{year}); not compared, treated as current"
    return year, ""


def build_dhs_surveys() -> pd.DataFrame:
    """One row per DHS survey (grouped by surv_id): iso3, stem (KR-stem), has_v438."""
    inv = pd.read_csv(MANIFESTS / "dhs_inventory.csv")
    inv["stem"] = inv["country_code"] + inv["version"].astype(str)
    url_ids = load_dhs_survey_ids(RAW)
    inv["surv_id"] = inv["filename"].str.upper().map(url_ids).fillna(inv["stem"])

    # survey folder = the KR file's stem for each surv_id (matches data/extracted/dhs/<stem>)
    kr = inv[inv["recode_type"] == "KR"].drop_duplicates("surv_id")
    stem_by_sid = dict(zip(kr["surv_id"], kr["stem"]))

    # has_v438 per survey from the variable availability matrix
    avail = pd.read_csv(MANIFESTS / "dhs_variable_availability.csv").set_index("survey")

    rows = []
    for sid, stem in stem_by_sid.items():
        cc = stem[:2]
        iso3 = DHS_COUNTRY.get(cc, ("?", "?"))[1]
        has_v438 = bool(avail.loc[stem, "IR:v438"]) if stem in avail.index else False
        rows.append({"surv_id": sid, "stem": stem, "country_code": cc, "iso3": iso3,
                     "has_v438": has_v438})
    return pd.DataFrame(rows)


def build_mics_surveys() -> pd.DataFrame:
    """National MICS surveys only (parse_ok); one row per survey folder with iso3, year."""
    inv = pd.read_csv(MANIFESTS / "mics_inventory.csv")
    nat = inv[inv["parse_ok"].astype(bool)].copy()
    nat["year"] = nat["year"].astype(int)
    return nat[["filename", "country_iso3", "round", "year"]].rename(
        columns={"country_iso3": "iso3", "filename": "folder"}
    )


def set_yaml_list(text: str, key: str, items: list[str]) -> str:
    """Replace `key: []` or an existing `key:` list block with a fresh list (idempotent)."""
    block = (f"{key}:\n" + "".join(f"  - {it}\n" for it in items)) if items else f"{key}: []\n"
    pat = re.compile(rf"^{re.escape(key)}:.*(?:\n  - .*)*\n?", re.M)
    return pat.sub(block, text, count=1)


def main() -> int:
    dhs = build_dhs_surveys()
    mics = build_mics_surveys()

    dhs_iso = set(dhs["iso3"])
    mics_iso = set(mics["iso3"])
    all_iso = sorted(dhs_iso | mics_iso)

    # DHS survey year per overlap country (most-recent survey); needed only for overlap.
    overlap = dhs_iso & mics_iso
    year_by_stem: dict[str, tuple[int | None, str]] = {}
    for stem in dhs[dhs["iso3"].isin(overlap)]["stem"]:
        year_by_stem[stem] = dhs_survey_year(stem)

    rows = []
    train_surveys: list[str] = []
    external_surveys: list[str] = []

    for iso in all_iso:
        d = dhs[dhs["iso3"] == iso]
        m = mics[mics["iso3"] == iso].sort_values("year")
        has_dhs, has_mics = not d.empty, not m.empty
        country = DHS_COUNTRY.get(d["country_code"].iloc[0], ("", ""))[0] if has_dhs else iso

        # DHS side: most-recent survey drives the comparison; note the year.
        dhs_stems = sorted(d["stem"])
        dhs_year, dhs_note, dhs_stem_recent, has_v438 = None, "", "", True
        if has_dhs:
            # choose most-recent DHS survey by year where known
            yrs = {s: year_by_stem.get(s, (None, ""))[0] for s in dhs_stems}
            dhs_stem_recent = max(dhs_stems, key=lambda s: (yrs.get(s) or -1))
            dhs_year, dhs_note = year_by_stem.get(dhs_stem_recent, (None, ""))
            has_v438 = bool(d[d["stem"] == dhs_stem_recent]["has_v438"].iloc[0])

        # MICS side: most-recent national round.
        mics_folder, mics_year = "", None
        if has_mics:
            recent = m.iloc[-1]
            mics_folder, mics_year = recent["folder"], int(recent["year"])

        assignment, reason = assign_country(
            has_dhs, has_mics, dhs_year, mics_year, has_v438
        )
        if dhs_note:
            reason = f"{reason}; {dhs_note}"
        # PAK special: DHS-only because its only MICS is subnational (already excluded).
        if iso == "PAK" and has_dhs and not has_mics:
            reason = "DHS only (MICS is subnational-only, excluded)"

        if assignment == "train":
            train_surveys.extend(dhs_stems)         # all DHS rounds of a training country
        else:
            if has_mics:
                external_surveys.append(mics_folder)  # most-recent national MICS

        rows.append({
            "iso3": iso, "country": country,
            "dhs_survey": ",".join(dhs_stems) if has_dhs else "",
            "dhs_year": dhs_year if dhs_year is not None else (dhs_note or ""),
            "has_v438": has_v438 if has_dhs else "",
            "mics_survey": mics_folder, "mics_year": mics_year if mics_year is not None else "",
            "in_programs": "both" if (has_dhs and has_mics) else ("DHS" if has_dhs else "MICS"),
            "assignment": assignment, "reason": reason,
        })

    assign_df = pd.DataFrame(rows).sort_values(["assignment", "iso3"]).reset_index(drop=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    assign_df.to_csv(ASSIGN_CSV, index=False)

    train_surveys = sorted(set(train_surveys))
    external_surveys = sorted(set(external_surveys))

    # --- invariant: no ISO3 in both lists
    train_iso = set(dhs[dhs["stem"].isin(train_surveys)]["iso3"])
    ext_iso = set(mics[mics["folder"].isin(external_surveys)]["iso3"])
    both = train_iso & ext_iso
    assert not both, f"INVARIANT VIOLATED: countries in both lists: {both}"

    # --- update config.yaml (preserve comments)
    text = CONFIG.read_text(encoding="utf-8")
    text = set_yaml_list(text, "train_surveys", train_surveys)
    text = set_yaml_list(text, "external_test_surveys", external_surveys)
    text = set_yaml_list(text, "survey_include_list", train_surveys + external_surveys)
    CONFIG.write_text(text, encoding="utf-8")

    # --- report
    n_excep = int((assign_df["reason"].str.contains(">8y|lacks maternal")).sum())
    print(f"[assign] countries: {len(assign_df)}  "
          f"(both={int((assign_df['in_programs']=='both').sum())}, "
          f"DHS-only={int((assign_df['in_programs']=='DHS').sum())}, "
          f"MICS-only={int((assign_df['in_programs']=='MICS').sum())})")
    print(f"[assign] train_surveys (DHS): {len(train_surveys)}")
    print(f"[assign] external_test_surveys (MICS): {len(external_surveys)}")
    print(f"[assign] overlap exceptions fired (DHS dropped): {n_excep}")
    print(f"[assign] invariant OK: no country in both lists")
    print(f"[assign] table -> {ASSIGN_CSV.relative_to(REPO_ROOT)}")
    print("\nOverlap countries (both programs):")
    for _, r in assign_df[assign_df["in_programs"] == "both"].iterrows():
        print(f"  {r['iso3']} {r['country']:<20} DHS {r['dhs_year']} vs MICS {r['mics_year']}"
              f"  -> {r['assignment'].upper():<8} ({r['reason']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
