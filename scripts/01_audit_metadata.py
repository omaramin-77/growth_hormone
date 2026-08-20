#!/usr/bin/env python
"""Stage 1 of the survey audit: every table that needs only file metadata, plus the single cheapest
data read per DHS survey. Writes the inventories, variable availability and coverage, MICS
concept mapping, survey years and temporal gaps.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import yaml

from growthref.assignment import STALE_YEARS
from growthref.metadata import (
    DHS_IR_VARS,
    DHS_KR_VARS,
    MICS_FILES,
    find_recode_file,
    read_var_metadata,
)
from growthref.mics_map import FILE_TAGS, MICS_TARGETS, map_survey
from growthref.naming import (
    DHS_COUNTRY,
    MICS_SURVEY_DIR_RE,
    load_dhs_survey_ids,
    parse_dhs_filename,
    parse_mics_folder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"
DHS_EX = REPO_ROOT / "data" / "extracted" / "dhs"
MICS_EX = REPO_ROOT / "data" / "extracted" / "mics"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
CONFIG = REPO_ROOT / "config.yaml"
CURRENT_YEAR = dt.date.today().year
MB = 1024 * 1024

# A v008-derived Gregorian year outside this window is implausible -> flag as a national
# (non-Gregorian) calendar, requiring a documented conversion (gathered in 02_docs_mics.py).
YEAR_MIN, YEAR_MAX = 1985, CURRENT_YEAR + 1

# DHS design / linkage variables present in KR (for the survey-design presence summary).
DHS_DESIGN_VARS = ["v005", "v021", "v022", "v023", "v001", "v002", "v003"]


def _size_mb(path: Path) -> float:
    return round(path.stat().st_size / MB, 2)


def log(msg: str) -> None:
    print(f"[01-meta] {msg}")


# ===========================================================================
# Inventories (regenerated, not trusted from disk)
# ===========================================================================

def build_dhs_inventory() -> pd.DataFrame:
    zips = sorted(
        p for p in RAW.rglob("*")
        if p.is_file() and p.suffix.lower() == ".zip" and "MICS_Datasets" not in p.parts
    )
    url_ids = load_dhs_survey_ids(RAW)
    rows = []
    for p in zips:
        d = parse_dhs_filename(p.name)
        rows.append({
            "filename": p.name, "surv_id": url_ids.get(p.name.upper(), ""),
            "country_code": d.country_code, "country_name": d.country_name,
            "country_iso3": d.country_iso3, "recode_type": d.recode_type,
            "version": d.version, "survey_stem": d.survey_stem, "format": d.format,
            "region": d.region, "size_mb": _size_mb(p), "parse_ok": d.ok, "note": d.note,
        })
    df = pd.DataFrame(rows)
    log(f"DHS inventory: scanned {len(zips)} zips -> {len(df)} rows")
    return df


def build_mics_inventory() -> pd.DataFrame:
    folders = sorted(p for p in RAW.rglob("*") if p.is_dir() and MICS_SURVEY_DIR_RE.search(p.name))
    rows = []
    for folder in folders:
        inner = sorted(folder.rglob("*.zip"))
        size_mb = round(sum(z.stat().st_size for z in inner) / MB, 2) if inner else 0.0
        m = parse_mics_folder(folder.name)
        status = "national" if m.ok else ("special_or_subnational" if m.subpopulation else "unparsed")
        rows.append({
            "filename": folder.name, "country_iso3": m.country_iso3, "round": m.round,
            "year": m.year, "subpopulation": m.subpopulation, "status": status,
            "size_mb": size_mb, "region": m.region,
            "parse_ok": m.ok and bool(inner), "note": m.note,
        })
    df = pd.DataFrame(rows)
    log(f"MICS inventory: scanned {len(folders)} folders -> {len(df)} rows")
    return df


# ===========================================================================
# File completeness (§3.2)
# ===========================================================================

def build_file_completeness() -> pd.DataFrame:
    rows = []
    dhs_dirs = sorted(d for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    for sdir in dhs_dirs:
        have = {rc: (find_recode_file(sdir, rc) is not None) for rc in ("KR", "IR", "HW")}
        rows.append({
            "program": "DHS", "survey": sdir.name,
            "has_KR": int(have["KR"]), "has_IR": int(have["IR"]), "has_HW": int(have["HW"]),
            "has_ch": "", "has_wm": "", "has_hh": "", "has_hl": "",
            "complete": int(have["KR"] and have["IR"]),
        })
    mics_dirs = sorted(d for d in MICS_EX.iterdir() if d.is_dir()) if MICS_EX.exists() else []
    for sdir in mics_dirs:
        have = {f.replace(".sav", ""): (sdir / f).exists() for f in MICS_FILES}
        rows.append({
            "program": "MICS", "survey": sdir.name,
            "has_KR": "", "has_IR": "", "has_HW": "",
            "has_ch": int(have["ch"]), "has_wm": int(have["wm"]),
            "has_hh": int(have["hh"]), "has_hl": int(have["hl"]),
            "complete": int(all(have.values())),
        })
    df = pd.DataFrame(rows)
    log(f"file completeness: {len(dhs_dirs)} DHS + {len(mics_dirs)} MICS surveys -> {len(df)} rows")
    return df


# ===========================================================================
# DHS variable availability (§3.3) — exact names
# ===========================================================================

def build_dhs_availability() -> tuple[pd.DataFrame, list[dict]]:
    surveys = sorted(d for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    kr_cols = [f"KR:{v}" for v in DHS_KR_VARS]
    ir_cols = [f"IR:{v}" for v in DHS_IR_VARS]
    rows, failures = [], []
    for sdir in surveys:
        code = sdir.name
        row = {"survey": code, "country": DHS_COUNTRY.get(code[:2], ("UNKNOWN", ""))[0]}
        for recode, varlist, prefix in (("KR", DHS_KR_VARS, "KR"), ("IR", DHS_IR_VARS, "IR")):
            fpath = find_recode_file(sdir, recode)
            names: set[str] = set()
            if fpath is None:
                failures.append({"survey": code, "file": f"<{recode} missing>", "reason": "not found"})
            else:
                try:
                    names, _ = read_var_metadata(fpath)
                except Exception as exc:  # noqa: BLE001
                    failures.append({"survey": code, "file": fpath.name, "reason": str(exc)})
            for v in varlist:
                row[f"{prefix}:{v}"] = int(v in names)
        rows.append(row)
    df = pd.DataFrame(rows, columns=["survey", "country"] + kr_cols + ir_cols)
    log(f"DHS variable availability: {len(df)} surveys x {len(kr_cols) + len(ir_cols)} vars")
    return df, failures


def coverage_frame(avail: pd.DataFrame, id_cols: list[str]) -> pd.DataFrame:
    var_cols = [c for c in avail.columns if c not in id_cols]
    n = len(avail)
    rows = [{"variable": c, "n_surveys": int(avail[c].sum()),
             "pct": round(100 * avail[c].sum() / n, 1) if n else 0.0} for c in var_cols]
    return pd.DataFrame(rows).sort_values(["pct", "variable"], ascending=[False, True])


# ===========================================================================
# MICS mapping (§3.3) — target-list, replaces keyword filter
# ===========================================================================

def build_mics_mapping(mics_inv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    dirs = sorted(d for d in MICS_EX.iterdir() if d.is_dir()) if MICS_EX.exists() else []
    round_by_folder = dict(zip(mics_inv["filename"], mics_inv["round"]))
    all_rows, failures = [], []
    for sdir in dirs:
        rnd = round_by_folder.get(sdir.name, "")
        maps, fails = map_survey(sdir, rnd)
        all_rows.extend(maps)
        failures.extend(fails)
    mapping = pd.DataFrame([m.__dict__ for m in all_rows])
    log(f"MICS mapping: {len(dirs)} surveys x {len(MICS_TARGETS)} concepts -> {len(mapping)} rows")

    # availability_v2: survey x concept, 1 if exact match
    avail = (mapping.assign(exact=(mapping["match_type"] == "exact").astype(int))
             .pivot_table(index="survey", columns="concept", values="exact", aggfunc="max")
             .reset_index())
    concept_order = [t.concept for t in MICS_TARGETS]
    avail = avail[["survey"] + [c for c in concept_order if c in avail.columns]]

    # coverage_v2: per concept
    cov_rows = []
    n = mapping["survey"].nunique()
    for t in MICS_TARGETS:
        sub = mapping[mapping["concept"] == t.concept]
        n_exact = int((sub["match_type"] == "exact").sum())
        n_label = int((sub["match_type"] == "label").sum())
        n_absent = int((sub["match_type"] == "absent").sum())
        cov_rows.append({
            "concept": t.concept, "domain": t.domain, "n_exact": n_exact, "n_label": n_label,
            "n_absent": n_absent, "pct_exact": round(100 * n_exact / n, 1) if n else 0.0,
            "pct_any": round(100 * (n_exact + n_label) / n, 1) if n else 0.0,
        })
    coverage = pd.DataFrame(cov_rows)
    return mapping, avail, coverage, failures


# ===========================================================================
# DHS survey years (§3.21) — v008-derived, typed, calendar-flagged
# ===========================================================================

def dhs_survey_years() -> pd.DataFrame:
    surveys = sorted(d for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    rows = []
    for sdir in surveys:
        stem = sdir.name
        # Read v008 from KR (smaller than IR for India); fall back to IR.
        src = find_recode_file(sdir, "KR") or find_recode_file(sdir, "IR")
        cmc_median, cmc_year, flag, note = np.nan, None, "", ""
        if src is None:
            note = "no KR/IR file"
        else:
            try:
                df, _ = pyreadstat.read_dta(str(src), usecols=["v008"])
                cmc = df["v008"].dropna()
                if cmc.empty:
                    note = "v008 empty"
                else:
                    cmc_median = float(cmc.median())
                    cmc_year = int(np.floor((cmc_median - 1) / 12) + 1900)
                    if YEAR_MIN <= cmc_year <= YEAR_MAX:
                        flag = "gregorian_plausible"
                    else:
                        flag = "non_gregorian_suspected"
                        note = (f"v008 median {cmc_median:.0f} -> Gregorian-assumption year "
                                f"{cmc_year} implausible; national calendar suspected — corrected "
                                f"year requires documented conversion (see 02_docs_mics.py)")
            except Exception as exc:  # noqa: BLE001
                note = f"v008 read error: {exc}"
        rows.append({
            "survey": stem, "country_iso3": DHS_COUNTRY.get(stem[:2], ("", "?"))[1],
            "v008_median": cmc_median, "cmc_year_gregorian": cmc_year,
            "calendar_flag": flag, "note": note,
        })
        log(f"  year {stem}: cmc_year={cmc_year} [{flag}]")
    df = pd.DataFrame(rows)
    n_bad = int((df["calendar_flag"] == "non_gregorian_suspected").sum())
    log(f"DHS survey years: {len(df)} surveys; {n_bad} non-Gregorian-suspected (deferred)")
    return df


# ===========================================================================
# Survey metadata (§3.1) — metadata-only fields
# ===========================================================================

def build_survey_metadata(dhs_inv: pd.DataFrame, mics_inv: pd.DataFrame,
                          dhs_avail: pd.DataFrame, years: pd.DataFrame) -> pd.DataFrame:
    rows = []
    year_by_stem = dict(zip(years["survey"], years["cmc_year_gregorian"]))
    flag_by_stem = dict(zip(years["survey"], years["calendar_flag"]))
    avail_idx = dhs_avail.set_index("survey") if not dhs_avail.empty else pd.DataFrame()

    # DHS: aggregate inventory to one row per survey_stem present in extracted/
    dhs_stems = sorted(d.name for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    for stem in dhs_stems:
        inv = dhs_inv[dhs_inv["survey_stem"] == stem]
        cc = stem[:2]
        design_present = [v for v in DHS_DESIGN_VARS
                          if stem in avail_idx.index and avail_idx.loc[stem].get(f"KR:{v}", 0) == 1]
        rows.append({
            "program": "DHS", "survey": stem, "country": DHS_COUNTRY.get(cc, ("UNKNOWN", ""))[0],
            "country_iso3": DHS_COUNTRY.get(cc, ("", "?"))[1],
            "region": inv["region"].iloc[0] if not inv.empty else "",
            "year": year_by_stem.get(stem), "year_calendar_flag": flag_by_stem.get(stem, ""),
            "round_version": stem[2:], "recodes_or_files": ",".join(sorted(inv["recode_type"].unique())),
            "n_files_raw": int(len(inv)), "size_mb_raw": round(float(inv["size_mb"].sum()), 2),
            "status": "national", "subpopulation": "",
            "design_vars_present": ",".join(design_present),
        })

    # MICS: one row per survey folder
    for _, r in mics_inv.iterrows():
        rows.append({
            "program": "MICS", "survey": r["filename"], "country": r["country_iso3"],
            "country_iso3": r["country_iso3"], "region": r["region"],
            "year": r["year"], "year_calendar_flag": "gregorian",
            "round_version": r["round"], "recodes_or_files": ",".join(FILE_TAGS),
            "n_files_raw": "", "size_mb_raw": r["size_mb"],
            "status": r["status"], "subpopulation": r["subpopulation"],
            "design_vars_present": "",
        })
    df = pd.DataFrame(rows)
    log(f"survey metadata: {len(df)} rows ({len(dhs_stems)} DHS + {len(mics_inv)} MICS)")
    return df


# ===========================================================================
# Nationality / population status (§3.13)
# ===========================================================================

def build_nationality_status(mics_inv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dhs_stems = sorted(d.name for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    for stem in dhs_stems:
        rows.append({
            "program": "DHS", "survey": stem,
            "country_iso3": DHS_COUNTRY.get(stem[:2], ("", "?"))[1],
            "status": "national", "subpopulation": "",
            "evidence": "DHS standard national survey (filename convention)",
            "source": "DHS filename parse (naming.py); documentation confirmation pending",
        })
    for _, r in mics_inv.iterrows():
        status = "national"
        evidence = "MICS national distribution folder"
        if r["subpopulation"]:
            status = "special_or_subnational"
            evidence = f"parenthetical subpopulation in folder name: {r['subpopulation']}"
        rows.append({
            "program": "MICS", "survey": r["filename"], "country_iso3": r["country_iso3"],
            "status": status, "subpopulation": r["subpopulation"], "evidence": evidence,
            "source": "MICS folder-name parse (naming.py); documentation confirmation pending",
        })
    df = pd.DataFrame(rows)
    n_special = int((df["status"] == "special_or_subnational").sum())
    log(f"nationality status: {len(df)} rows; {n_special} flagged special/subnational")
    return df


# ===========================================================================
# Temporal (§3.11) + multi-round (§3.12)
# ===========================================================================

def build_temporal(dhs_inv: pd.DataFrame, mics_inv: pd.DataFrame, years: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # DHS surveys with a usable Gregorian year
    year_by_stem = dict(zip(years["survey"], years["cmc_year_gregorian"]))
    flag_by_stem = dict(zip(years["survey"], years["calendar_flag"]))
    dhs_stems = sorted(d.name for d in DHS_EX.iterdir() if d.is_dir()) if DHS_EX.exists() else []
    dhs_by_iso: dict[str, list[tuple[str, int | None, str]]] = defaultdict(list)
    for stem in dhs_stems:
        iso = DHS_COUNTRY.get(stem[:2], ("", "?"))[1]
        dhs_by_iso[iso].append((stem, year_by_stem.get(stem), flag_by_stem.get(stem, "")))

    mics_nat = mics_inv[mics_inv["parse_ok"].astype(bool)]
    mics_by_iso: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for _, r in mics_nat.iterrows():
        mics_by_iso[r["country_iso3"]].append((r["filename"], int(r["year"])))

    # temporal_gaps: overlap countries, every DHS-MICS pairwise gap
    rows = []
    for iso in sorted(set(dhs_by_iso) & set(mics_by_iso)):
        for d_stem, d_year, d_flag in sorted(dhs_by_iso[iso]):
            # A non-Gregorian DHS year makes the gap uninterpretable: report it as undetermined
            # rather than computing a bogus difference and implying the >8y rule was evaluated.
            gregorian = (d_flag == "gregorian_plausible") and (d_year is not None)
            for m_folder, m_year in sorted(mics_by_iso[iso], key=lambda x: x[1]):
                gap = (m_year - d_year) if gregorian else None
                rows.append({
                    "country_iso3": iso, "dhs_survey": d_stem, "dhs_year": d_year,
                    "dhs_calendar_flag": d_flag, "mics_survey": m_folder, "mics_year": m_year,
                    "gap_years": gap,
                    "exceeds_stale_rule": (int(gap > STALE_YEARS) if gap is not None else ""),
                    "stale_rule_years": STALE_YEARS,
                })
    temporal = pd.DataFrame(rows)
    log(f"temporal gaps: {temporal['country_iso3'].nunique() if not temporal.empty else 0} "
        f"overlap countries -> {len(temporal)} DHS×MICS pairs")

    # multiround: countries with >1 DHS round OR >1 MICS national round
    mr_rows = []
    for iso in sorted(set(dhs_by_iso) | set(mics_by_iso)):
        d_list = sorted(dhs_by_iso.get(iso, []))
        m_list = sorted(mics_by_iso.get(iso, []), key=lambda x: x[1])
        if len(d_list) > 1 or len(m_list) > 1:
            mr_rows.append({
                "country_iso3": iso,
                "n_dhs_rounds": len(d_list), "dhs_rounds": ";".join(s for s, _, _ in d_list),
                "dhs_years": ";".join(str(y) for _, y, _ in d_list),
                "n_mics_rounds": len(m_list), "mics_rounds": ";".join(f for f, _ in m_list),
                "mics_years": ";".join(str(y) for _, y in m_list),
            })
    multiround = pd.DataFrame(mr_rows)
    log(f"multi-round: {len(multiround)} countries with >1 DHS or >1 MICS round")
    return temporal, multiround


# ===========================================================================
# Snapshot the EXISTING config auto-assignment (provisional; not a decision)
# ===========================================================================

def snapshot_prior_assignment() -> pd.DataFrame:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rows = []
    for s in cfg.get("train_surveys", []) or []:
        rows.append({"survey": s, "program": "DHS", "prior_assignment": "train",
                     "source": "config.yaml train_surveys (Phase 0.5d auto)"})
    for s in cfg.get("external_test_surveys", []) or []:
        rows.append({"survey": s, "program": "MICS", "prior_assignment": "external",
                     "source": "config.yaml external_test_surveys (Phase 0.5d auto)"})
    df = pd.DataFrame(rows)
    log(f"prior assignment snapshot: {len(df)} surveys (PROVISIONAL — decision deferred)")
    return df


def main() -> int:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    log("=== Stage 1 metadata audit ===")

    dhs_inv = build_dhs_inventory()
    mics_inv = build_mics_inventory()
    dhs_inv.to_csv(MANIFESTS / "dhs_inventory.csv", index=False)
    mics_inv.to_csv(MANIFESTS / "mics_inventory.csv", index=False)

    file_comp = build_file_completeness()
    file_comp.to_csv(MANIFESTS / "file_completeness.csv", index=False)

    dhs_avail, dhs_fail = build_dhs_availability()
    dhs_avail.to_csv(MANIFESTS / "dhs_variable_availability.csv", index=False)
    coverage_frame(dhs_avail, ["survey", "country"]).to_csv(
        MANIFESTS / "dhs_variable_coverage.csv", index=False)

    mapping, mics_avail, mics_cov, mics_fail = build_mics_mapping(mics_inv)
    mapping.to_csv(MANIFESTS / "mics_name_mapping.csv", index=False)
    mics_avail.to_csv(MANIFESTS / "mics_variable_availability_v2.csv", index=False)
    mics_cov.to_csv(MANIFESTS / "mics_coverage_v2.csv", index=False)

    years = dhs_survey_years()
    years.to_csv(MANIFESTS / "dhs_survey_years.csv", index=False)

    survey_meta = build_survey_metadata(dhs_inv, mics_inv, dhs_avail, years)
    survey_meta.to_csv(MANIFESTS / "survey_metadata.csv", index=False)

    nat = build_nationality_status(mics_inv)
    nat.to_csv(MANIFESTS / "nationality_population_status.csv", index=False)

    temporal, multiround = build_temporal(dhs_inv, mics_inv, years)
    temporal.to_csv(MANIFESTS / "temporal_gaps.csv", index=False)
    multiround.to_csv(MANIFESTS / "multiround.csv", index=False)

    prior = snapshot_prior_assignment()
    prior.to_csv(MANIFESTS / "survey_assignment_prior.csv", index=False)

    # ---- read issues surfaced, never swallowed
    for f in dhs_fail + mics_fail:
        log(f"  [read-issue] {f.get('survey')} {f.get('file')}: {f.get('reason')}")

    # ---- MICS label-only matches (need review) surfaced explicitly
    label_only = mapping[mapping["match_type"] == "label"]
    if not label_only.empty:
        log(f"MICS label-only matches (low confidence, review): {len(label_only)}")
        for _, r in label_only.iterrows():
            log(f"    {r['survey']} {r['concept']} -> {r['variable']} ({r['label']!r})")

    log("=== Stage 1 metadata audit complete ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
