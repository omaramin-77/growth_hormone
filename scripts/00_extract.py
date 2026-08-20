#!/usr/bin/env python
"""Extracts the DHS KR/IR/HW recodes and the MICS ch/wm/hh/hl/bh files from the raw archives into
data/extracted/. Skipped archive members are logged to outputs/manifests/extract_skiplog.csv.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

from growthref.metadata import MICS_EXTRACT_FILES, classify_extraction
from growthref.naming import (
    MICS_SURVEY_DIR_RE,
    load_dhs_survey_ids,
    parse_dhs_filename,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"
EXTRACTED = REPO_ROOT / "data" / "extracted"
SKIPLOG = REPO_ROOT / "outputs" / "manifests" / "extract_skiplog.csv"
MICS_STATUS = REPO_ROOT / "outputs" / "manifests" / "mics_extraction_status.csv"

# DHS: recodes we keep, and the member extension we want out of them.
DHS_KEEP_RECODES = {"KR", "IR", "HW"}
# MICS: the data files we keep (basename, lowercased). Single source of truth in metadata.py.
MICS_KEEP = {f.lower() for f in MICS_EXTRACT_FILES}
# Keywords marking a nested zip as a subnational/subset dataset, not the national file.
MICS_SUBSET_HINTS = ("province", "selected", "roma", "settlement", "subset", "region")


def _is_under(path: Path, dirname: str) -> bool:
    return dirname in path.parts


def _member_basename(member: str) -> str:
    return member.replace("\\", "/").rstrip("/").split("/")[-1]


def extract_dhs(skiplog: list[dict]) -> None:
    zips = sorted(
        p for p in RAW.rglob("*")
        if p.is_file() and p.suffix.lower() == ".zip" and not _is_under(p, "MICS_Datasets")
    )
    if not zips:
        print("[extract][DHS] no DHS zips present — run scripts/00_download_dhs.py first.")
        return

    # Survey folder = the KR file's stem for each surv_id, so a survey's KR/IR/HW all land
    # together even when an ancillary HW file carries a different version digit (KK, MA).
    url_ids = load_dhs_survey_ids(RAW)
    folder_by_survid: dict[str, str] = {}
    for p in zips:
        d = parse_dhs_filename(p.name)
        if d.ok and d.recode_type == "KR":
            sid = url_ids.get(p.name.upper())
            if sid:
                folder_by_survid[sid] = d.survey_stem

    print(f"[extract][DHS] {len(zips)} zip(s) to consider")
    per_survey_extracted: dict[str, int] = {}
    for p in zips:
        d = parse_dhs_filename(p.name)
        if not d.ok:
            skiplog.append({"program": "DHS", "survey": "?", "member": p.name,
                            "reason": f"unparseable filename: {d.note}"})
            continue
        if d.recode_type not in DHS_KEEP_RECODES:
            skiplog.append({"program": "DHS", "survey": d.survey_stem, "member": p.name,
                            "reason": f"recode {d.recode_type} not needed"})
            continue

        sid = url_ids.get(p.name.upper())
        survey = folder_by_survid.get(sid, d.survey_stem)  # KR-stem folder; fallback to own
        out_dir = EXTRACTED / "dhs" / survey
        out_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        with zipfile.ZipFile(p) as zf:
            for member in zf.namelist():
                base = _member_basename(member)
                if base.lower().endswith(".dta"):
                    target = out_dir / base
                    if not target.exists():
                        with zf.open(member) as src, open(target, "wb") as dst:
                            dst.write(src.read())
                    n += 1
                else:
                    skiplog.append({"program": "DHS", "survey": survey,
                                    "member": f"{p.name}:{base}",
                                    "reason": "non-.DTA member inside kept recode"})
        per_survey_extracted[survey] = per_survey_extracted.get(survey, 0) + n
        tag = "" if survey == d.survey_stem else f"  [grouped from {d.survey_stem}]"
        print(f"[extract][DHS] {p.name:16} -> {survey}/ ({n} .DTA){tag}")

    print(f"[extract][DHS] surveys touched: {len(per_survey_extracted)}; "
          f"total .DTA extracted: {sum(per_survey_extracted.values())}")


def _subset_rank(member_name: str) -> int:
    """0 for a national-looking nested zip, 1 for a subset one (so national sorts first)."""
    low = _member_basename(member_name).lower()
    return 1 if any(h in low for h in MICS_SUBSET_HINTS) else 0


def _extract_targets(zf: zipfile.ZipFile, out_dir: Path, survey: str, source: str,
                     skiplog: list[dict], flags: set[str], seen: set[str]) -> int:
    """Extract MICS_KEEP files from an open zip, recursing into nested zips.

    First write wins (national dataset, processed before subset nested zips). Returns the
    number of target files written from this archive level (and its descendants).

    ``seen`` accumulates every target basename OFFERED by the archive, whether or not this call
    wrote it. That is what lets the status manifest distinguish "the raw archive does not contain
    this file" (a genuine data limitation) from "we did not extract it" (an extraction gap) —
    the distinction D10 turned on.
    """
    kept = 0
    nested: list[str] = []
    for member in zf.namelist():
        if member.endswith("/"):
            continue
        base = _member_basename(member)
        low = base.lower()
        if low in MICS_KEEP:
            seen.add(low)
            target = out_dir / low
            if not target.exists():
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                kept += 1
        elif low.endswith(".zip"):
            nested.append(member)
        else:
            skiplog.append({"program": "MICS", "survey": survey,
                            "member": f"{source}:{base}", "reason": "not a kept MICS file"})
    # Recurse into nested zips, national-looking first; flag the survey for manual review.
    for member in sorted(nested, key=_subset_rank):
        flags.add(survey)
        with zf.open(member) as src:
            data = src.read()
        with zipfile.ZipFile(io.BytesIO(data)) as inner_zf:
            kept += _extract_targets(inner_zf, out_dir, survey,
                                     f"{source}:{_member_basename(member)}", skiplog, flags,
                                     seen)
    return kept


def extract_mics(skiplog: list[dict]) -> None:
    folders = sorted(
        p for p in RAW.rglob("*")
        if p.is_dir() and MICS_SURVEY_DIR_RE.search(p.name)
    )
    if not folders:
        print("[extract][MICS] no MICS survey folders found.")
        return

    print(f"[extract][MICS] {len(folders)} survey folder(s)")
    total_kept = 0
    flagged: list[str] = []
    status: list[dict] = []
    for folder in folders:
        inner = sorted(folder.rglob("*.zip"))
        if not inner:
            skiplog.append({"program": "MICS", "survey": folder.name, "member": "-",
                            "reason": "no inner .zip found"})
            for target in sorted(MICS_KEEP):
                status.append({"survey": folder.name, "file": target,
                               "in_archive": False, "extracted": False,
                               "status": "NO_INNER_ZIP"})
            print(f"[extract][MICS] {folder.name:40} NO inner zip")
            continue
        out_dir = EXTRACTED / "mics" / folder.name
        out_dir.mkdir(parents=True, exist_ok=True)
        kept = 0
        flags: set[str] = set()
        seen: set[str] = set()
        for zpath in inner:
            with zipfile.ZipFile(zpath) as zf:
                kept += _extract_targets(zf, out_dir, folder.name, zpath.name, skiplog, flags,
                                         seen)
        total_kept += kept
        present = {p.name.lower() for p in out_dir.glob("*.sav")}

        # Per-target status. ABSENT_FROM_ARCHIVE is a property of the source data;
        # EXTRACTION_FAILED means the archive offered the file and we still do not have it,
        # which is a pipeline bug and must never be reported as a data limitation.
        for target in sorted(MICS_KEEP):
            in_archive = target in seen
            extracted = target in present
            state = classify_extraction(in_archive, extracted)
            status.append({"survey": folder.name, "file": target,
                           "in_archive": in_archive, "extracted": extracted, "status": state})

        missing = MICS_KEEP - present
        marks = []
        if missing:
            marks.append(f"missing: {sorted(missing)}")
        if flags:
            marks.append("NESTED zips -> review national vs subset")
            flagged.append(folder.name)
        note = f"  ({'; '.join(marks)})" if marks else ""
        print(f"[extract][MICS] {folder.name:40} -> {len(present)} file(s){note}")

    MICS_STATUS.parent.mkdir(parents=True, exist_ok=True)
    with open(MICS_STATUS, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["survey", "file", "in_archive", "extracted", "status"])
        w.writeheader()
        w.writerows(status)

    print(f"[extract][MICS] total kept files: {total_kept}")
    by_state: dict[str, int] = {}
    for row in status:
        by_state[row["status"]] = by_state.get(row["status"], 0) + 1
    print(f"[extract][MICS] per-file status: {by_state}")
    failed = [r for r in status if r["status"] == "EXTRACTION_FAILED"]
    if failed:
        print(f"[extract][MICS] !! {len(failed)} file(s) present in the archive but NOT "
              "extracted — this is a pipeline bug, not a data limitation:")
        for r in failed:
            print(f"    {r['survey']}: {r['file']}")
    print(f"[extract][MICS] status manifest -> {MICS_STATUS.relative_to(REPO_ROOT)}")
    if flagged:
        print(f"[extract][MICS] {len(flagged)} survey(s) had nested zips (extracted the "
              f"national-looking set, flagged for review): {', '.join(flagged)}")


def main() -> int:
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    SKIPLOG.parent.mkdir(parents=True, exist_ok=True)
    skiplog: list[dict] = []

    extract_dhs(skiplog)
    extract_mics(skiplog)

    with open(SKIPLOG, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["program", "survey", "member", "reason"])
        w.writeheader()
        w.writerows(skiplog)
    print(f"\n[extract] skipped {len(skiplog)} member(s) — log -> "
          f"{SKIPLOG.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
