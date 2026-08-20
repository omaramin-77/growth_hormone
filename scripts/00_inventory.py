#!/usr/bin/env python
"""Inventories the survey archives in data/raw/ without extracting them, writing one manifest per
programme. Reports surveys per programme and region, and flags DHS surveys missing a KR or IR
file.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from growthref.naming import (
    MICS_SURVEY_DIR_RE,
    load_dhs_survey_ids,
    parse_dhs_filename,
    parse_mics_folder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
DHS_CSV = MANIFESTS / "dhs_inventory.csv"
MICS_CSV = MANIFESTS / "mics_inventory.csv"

MB = 1024 * 1024

DHS_COLUMNS = [
    "filename", "country_code", "country_name", "recode_type", "version", "format",
    "size_mb", "_region", "_survey_stem", "_ok", "_note",
]
MICS_COLUMNS = [
    "filename", "country_iso3", "round", "year", "size_mb", "parse_ok", "note", "_region",
]


def _size_mb(path: Path) -> float:
    return round(path.stat().st_size / MB, 2)


def _is_under(path: Path, dirname: str) -> bool:
    return dirname in path.parts


# --------------------------------------------------------------------------- DHS


def build_dhs_inventory() -> tuple[pd.DataFrame, int]:
    """Every DHS-named zip in data/raw/ (i.e. not inside MICS_Datasets)."""
    zips = sorted(
        p for p in RAW.rglob("*")
        if p.is_file() and p.suffix.lower() == ".zip" and not _is_under(p, "MICS_Datasets")
    )
    rows = []
    for p in zips:
        d = parse_dhs_filename(p.name)
        rows.append({
            "filename": p.name,
            "country_code": d.country_code,
            "country_name": d.country_name,
            "recode_type": d.recode_type,
            "version": d.version,
            "format": d.format,
            "size_mb": _size_mb(p),
            # kept for the summary only, dropped before writing the CSV:
            "_region": d.region,
            "_survey_stem": d.survey_stem,
            "_ok": d.ok,
            "_note": d.note,
        })
    df = pd.DataFrame(rows, columns=DHS_COLUMNS)
    return df, len(zips)


# -------------------------------------------------------------------------- MICS


def build_mics_inventory() -> tuple[pd.DataFrame, int]:
    """Every MICS survey folder under data/raw/.

    A survey folder is the distribution root ``ISO3[...]_YEAR_MICSn_v0N_M`` — the trailing
    ``_v0N_M`` distinguishes it from the nested ``..._Datasets`` folder inside it, which
    also contains 'MICS' in its name.
    """
    folders = sorted(
        p for p in RAW.rglob("*")
        if p.is_dir() and MICS_SURVEY_DIR_RE.search(p.name)
    )
    rows = []
    for folder in folders:
        inner = sorted(folder.rglob("*.zip"))
        size_mb = round(sum(z.stat().st_size for z in inner) / MB, 2) if inner else 0.0
        m = parse_mics_folder(folder.name)
        note = m.note
        if not inner:
            note = ("; ".join(x for x in (note, "no inner .zip found") if x))
        rows.append({
            "filename": folder.name,
            "country_iso3": m.country_iso3,
            "round": m.round,
            "year": m.year,
            "size_mb": size_mb,
            "parse_ok": m.ok and bool(inner),
            "note": note,
            "_region": m.region,
        })
    df = pd.DataFrame(rows, columns=MICS_COLUMNS)
    return df, len(folders)


# ----------------------------------------------------------------------- summary


def print_summary(dhs: pd.DataFrame, mics: pd.DataFrame, url_ids: dict[str, str]) -> None:
    print("\n" + "=" * 72)
    print("INVENTORY SUMMARY")
    print("=" * 72)

    # Survey key = DHS surv_id (authoritative); fall back to country+version stem for any
    # file not found in the URL list.
    if not dhs.empty:
        dhs = dhs.copy()
        dhs["_survey_key"] = [
            url_ids.get(str(fn).upper(), stem)
            for fn, stem in zip(dhs["filename"], dhs["_survey_stem"])
        ]

    # ---- surveys per program
    dhs_surveys = (
        dhs[["_survey_key", "country_name", "_region"]].drop_duplicates("_survey_key")
        if not dhs.empty else pd.DataFrame(columns=["_survey_key", "country_name", "_region"])
    )
    n_dhs = len(dhs_surveys)
    n_mics = len(mics)
    print("\nSurveys per program:")
    print(f"  DHS  : {n_dhs} surveys  ({len(dhs)} files)")
    print(f"  MICS : {n_mics} surveys  ({int(mics['parse_ok'].sum()) if not mics.empty else 0} "
          f"clean national, {n_mics - (int(mics['parse_ok'].sum()) if not mics.empty else 0)} "
          f"flagged)")

    # ---- surveys per region
    print("\nSurveys per region:")
    per_region: dict[str, dict[str, int]] = defaultdict(lambda: {"DHS": 0, "MICS": 0})
    for r in dhs_surveys["_region"]:
        per_region[r]["DHS"] += 1
    if not mics.empty:
        for r in mics["_region"]:
            per_region[r]["MICS"] += 1
    print(f"  {'region':<28}{'DHS':>5}{'MICS':>6}")
    for region in sorted(per_region):
        c = per_region[region]
        print(f"  {region:<28}{c['DHS']:>5}{c['MICS']:>6}")

    # ---- DHS surveys missing KR or IR
    print("\nDHS surveys missing a KR (children) or IR (women) recode:")
    if dhs.empty:
        print("  (no DHS files present yet — run scripts/00_download_dhs.py first)")
    else:
        recodes_by_survey = defaultdict(set)
        name_by_survey = {}
        stems_by_survey = defaultdict(set)
        for _, row in dhs.iterrows():
            key = row["_survey_key"]
            recodes_by_survey[key].add(row["recode_type"])
            name_by_survey[key] = row["country_name"]
            stems_by_survey[key].add(row["_survey_stem"])
        missing = []
        for key in sorted(recodes_by_survey):
            have = recodes_by_survey[key]
            lacks = [rc for rc in ("KR", "IR") if rc not in have]
            if lacks:
                label = "/".join(sorted(stems_by_survey[key]))
                missing.append((label, name_by_survey[key], key, ",".join(lacks)))
        if not missing:
            print("  none — every DHS survey has both KR and IR.")
        else:
            for label, cname, key, lacks in missing:
                print(f"  {label:<12} {cname:<22} (surv_id={key})  missing: {lacks}")

    # ---- DHS parse problems (surfaced, not silently dropped)
    if not dhs.empty:
        bad = dhs[~dhs["_ok"]]
        if not bad.empty:
            print("\nDHS files that could not be confidently parsed (resolve manually):")
            for _, row in bad.iterrows():
                print(f"  {row['filename']:<16} {row['_note']}")

    # ---- MICS flagged rows
    if not mics.empty:
        flagged = mics[~mics["parse_ok"]]
        if not flagged.empty:
            print("\nMICS folders flagged for manual resolution:")
            for _, row in flagged.iterrows():
                print(f"  {row['filename']:<55} {row['note']}")


def main() -> int:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    print(f"[inventory] scanning {RAW} ...")

    dhs, n_dhs_files = build_dhs_inventory()
    mics, n_mics_folders = build_mics_inventory()
    print(f"[inventory] scanned {n_dhs_files} DHS zip(s), {n_mics_folders} MICS folder(s)")

    dhs_out = dhs.drop(columns=[c for c in dhs.columns if c.startswith("_")], errors="ignore")
    mics_out = mics.drop(columns=[c for c in mics.columns if c.startswith("_")], errors="ignore")
    dhs_out.to_csv(DHS_CSV, index=False)
    mics_out.to_csv(MICS_CSV, index=False)
    print(f"[inventory] wrote {len(dhs_out)} rows -> {DHS_CSV.relative_to(REPO_ROOT)}")
    print(f"[inventory] wrote {len(mics_out)} rows -> {MICS_CSV.relative_to(REPO_ROOT)}")

    url_ids = load_dhs_survey_ids(RAW)
    print_summary(dhs, mics, url_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
