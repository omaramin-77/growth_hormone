#!/usr/bin/env python
"""Builds the DHS and MICS variable-availability matrices from file metadata only, without reading
data rows. Writes per-survey availability, per-variable coverage, and the list of surveys
missing maternal height.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from growthref.metadata import (
    DHS_IR_VARS,
    DHS_KR_VARS,
    MICS_FILES,
    MICS_KEYS,
    find_recode_file,
    label_matches,
    read_var_metadata,
)
from growthref.naming import DHS_COUNTRY, MICS_SURVEY_DIR_RE, parse_mics_folder

REPO_ROOT = Path(__file__).resolve().parents[1]
DHS_DIR = REPO_ROOT / "data" / "extracted" / "dhs"
MICS_DIR = REPO_ROOT / "data" / "extracted" / "mics"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"

COVERAGE_THRESHOLD = 0.80  # keep a covariate only if present in >= this share of surveys
DECIMAL_EVIDENCE_SURVEYS = ["EG61", "PE6I", "NG8B"]  # spanning phases/regions
DECIMAL_EVIDENCE_KR = ["hw2", "hw3", "hw70"]
DECIMAL_EVIDENCE_IR = ["v437", "v438"]

# Covariate-bearing DHS variables (exclude survey keys/design vars/weights and z-score outputs)
# whose coverage decides whether the target-schema covariate can be populated. v438 (maternal
# height) is handled separately: its coverage selects FULL vs REDUCED, it is not threshold-dropped.
COVARIATE_SOURCE_VARS = {
    "IR:v438": "mother_height_cm",
    "IR:v437": "mother_weight_kg",
    "IR:v106": "mother_edu_level",
    "IR:v133": "mother_edu_years",
    "IR:v190": "wealth_quintile",
    "IR:v190a": "wealth_quintile_urbanrural",
    "IR:v024": "region",
    "IR:v025": "urban_rural",
    "IR:v212": "mother_age_first_birth",
    "IR:v113": "water_source",
    "IR:v116": "sanitation_type",
    "KR:bord": "birth_order",
    "KR:m18": "size_at_birth",
    "KR:m19": "birth_weight_kg",
    "KR:m4": "months_breastfed",
    "KR:b4": "child_sex",
}


# --------------------------------------------------------------------------- DHS


def audit_dhs() -> tuple[pd.DataFrame, list[dict]]:
    """Return (availability matrix, list of read failures) for DHS KR/IR files."""
    surveys = sorted(d for d in DHS_DIR.iterdir() if d.is_dir()) if DHS_DIR.exists() else []
    kr_cols = [f"KR:{v}" for v in DHS_KR_VARS]
    ir_cols = [f"IR:{v}" for v in DHS_IR_VARS]
    rows: list[dict] = []
    failures: list[dict] = []
    for sdir in surveys:
        code = sdir.name
        cc = code[:2]
        row = {"survey": code, "country": DHS_COUNTRY.get(cc, ("UNKNOWN", ""))[0]}
        for recode, varlist, prefix in (("KR", DHS_KR_VARS, "KR"), ("IR", DHS_IR_VARS, "IR")):
            fpath = find_recode_file(sdir, recode)
            names: set[str] = set()
            if fpath is None:
                failures.append({"survey": code, "file": f"<{recode} missing>",
                                 "reason": "recode file not found"})
            else:
                try:
                    names, _ = read_var_metadata(fpath)
                except Exception as exc:  # noqa: BLE001
                    failures.append({"survey": code, "file": fpath.name, "reason": str(exc)})
            for v in varlist:
                row[f"{prefix}:{v}"] = int(v in names)
        rows.append(row)
    cols = ["survey", "country"] + kr_cols + ir_cols
    df = pd.DataFrame(rows, columns=cols)
    return df, failures


# -------------------------------------------------------------------------- MICS


def audit_mics() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Return (availability matrix, tidy labels, failures) for MICS ch/wm/hh/hl files."""
    folders = (
        sorted(p for p in MICS_DIR.iterdir() if p.is_dir()) if MICS_DIR.exists() else []
    )
    label_rows: list[dict] = []
    presence: list[dict] = []  # {survey, round, "<file>:<VAR>": 1, ...}
    failures: list[dict] = []
    for sdir in folders:
        m = parse_mics_folder(sdir.name)
        rec = {"survey": sdir.name, "round": m.round}
        for fname in MICS_FILES:
            fpath = sdir / fname
            short = fname.replace(".sav", "")
            if not fpath.exists():
                failures.append({"survey": sdir.name, "file": fname, "reason": "missing"})
                continue
            try:
                names, labels = read_var_metadata(fpath)
            except Exception as exc:  # noqa: BLE001
                failures.append({"survey": sdir.name, "file": fname, "reason": str(exc)})
                continue
            # keyword-matched variables
            for var in names:
                kw = label_matches(labels.get(var))
                if kw:
                    col = f"{short}:{var}"
                    rec[col] = 1
                    label_rows.append({"survey": sdir.name, "round": m.round, "file": short,
                                       "variable": var, "label": labels.get(var, ""),
                                       "matched_keyword": kw})
            # standard keys
            for key in MICS_KEYS:
                if key in names:
                    rec[f"{short}:{key}"] = 1
        presence.append(rec)

    avail = pd.DataFrame(presence).fillna(0)
    # order: survey, round, then columns sorted by file then name
    meta_cols = ["survey", "round"]
    var_cols = sorted(c for c in avail.columns if c not in meta_cols)
    avail = avail[meta_cols + var_cols]
    for c in var_cols:
        avail[c] = avail[c].astype(int)
    labels_df = pd.DataFrame(
        label_rows, columns=["survey", "round", "file", "variable", "label", "matched_keyword"]
    ).sort_values(["survey", "file", "variable"]).reset_index(drop=True)
    return avail, labels_df, failures


# ----------------------------------------------------------------------- outputs


def coverage_frame(avail: pd.DataFrame, id_cols: list[str]) -> pd.DataFrame:
    var_cols = [c for c in avail.columns if c not in id_cols]
    n = len(avail)
    rows = [{"variable": c, "n_surveys": int(avail[c].sum()),
             "pct": round(100 * avail[c].sum() / n, 1) if n else 0.0}
            for c in var_cols]
    return pd.DataFrame(rows).sort_values(["pct", "variable"], ascending=[False, True])


def write_decimal_evidence(path: Path) -> None:
    lines = ["DECIMAL EVIDENCE — verbatim variable labels (Phase 0.5b)",
             "Recorded for cross-check against the DHS-8 Guide in Phase 0.5c.",
             "No decimal is interpreted or applied here.", "=" * 70, ""]
    for code in DECIMAL_EVIDENCE_SURVEYS:
        sdir = DHS_DIR / code
        lines.append(f"### Survey {code}")
        if not sdir.exists():
            lines.append("  (survey folder not found)\n")
            continue
        for recode, varlist in (("KR", DECIMAL_EVIDENCE_KR), ("IR", DECIMAL_EVIDENCE_IR)):
            fpath = find_recode_file(sdir, recode)
            lines.append(f"  [{recode}] {fpath.name if fpath else '<missing>'}")
            if fpath is None:
                continue
            try:
                _, labels = read_var_metadata(fpath)
            except Exception as exc:  # noqa: BLE001
                lines.append(f"    <read error: {exc}>")
                continue
            for v in varlist:
                lines.append(f"    {v:6} = {labels.get(v, '<variable absent>')!r}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    print("[audit] reading DHS metadata (KR + IR) ...")
    dhs, dhs_fail = audit_dhs()
    print("[audit] reading MICS metadata (ch/wm/hh/hl) ...")
    mics, mics_labels, mics_fail = audit_mics()

    # --- write matrices + coverage
    dhs.to_csv(MANIFESTS / "dhs_variable_availability.csv", index=False)
    dhs_cov = coverage_frame(dhs, ["survey", "country"])
    dhs_cov.to_csv(MANIFESTS / "dhs_variable_coverage.csv", index=False)
    mics.to_csv(MANIFESTS / "mics_variable_availability.csv", index=False)
    mics_labels.to_csv(MANIFESTS / "mics_variable_labels.csv", index=False)
    mics_cov = coverage_frame(mics, ["survey", "round"])
    mics_cov.to_csv(MANIFESTS / "mics_variable_coverage.csv", index=False)
    write_decimal_evidence(MANIFESTS / "decimal_evidence.txt")

    print(f"[audit] DHS surveys: {len(dhs)}; MICS surveys: {len(mics)}")
    for f in dhs_fail + mics_fail:
        print(f"  [read-issue] {f['survey']} {f['file']}: {f['reason']}")

    # --- CRITICAL: v438 (maternal height)
    print("\n" + "=" * 72)
    print("CRITICAL FINDING — DHS surveys lacking v438 (maternal height)")
    print("=" * 72)
    v438 = dhs[dhs["IR:v438"] == 0][["survey", "country"]].copy()
    miss = dhs[["survey", "country"]].copy()
    miss["has_v437"] = dhs["IR:v437"]
    miss["has_v438"] = dhs["IR:v438"]
    miss.to_csv(MANIFESTS / "surveys_missing_maternal_height.csv", index=False)
    if v438.empty:
        print("  none — every DHS survey carries v438.")
    else:
        print(f"  {len(v438)} survey(s) lack maternal height (REDUCED-model only):")
        for _, r in v438.iterrows():
            print(f"    {r['survey']:<6} {r['country']}")

    # --- coverage tables
    print("\nDHS variable coverage (% of surveys):")
    for _, r in dhs_cov.iterrows():
        print(f"  {r['variable']:<10} {r['pct']:>5.1f}%  ({r['n_surveys']}/{len(dhs)})")

    # --- which surveys lack each sub-100% DHS variable (silent-gap surfacing)
    partial = dhs_cov[dhs_cov["pct"] < 100.0]
    if not partial.empty:
        print("\nDHS variables below 100% — surveys that lack them:")
        for _, r in partial.iterrows():
            var = r["variable"]
            lacking = dhs[dhs[var] == 0]["survey"].tolist()
            print(f"  {var:<10} lacking in: {', '.join(lacking)}")

    # --- recommended covariate_list at threshold
    print(f"\nRecommended covariate_list at >= {COVERAGE_THRESHOLD:.0%} coverage:")
    covset = dict(zip(dhs_cov["variable"], dhs_cov["pct"]))
    keep, drop, border = [], [], []
    for var, target in COVARIATE_SOURCE_VARS.items():
        pct = covset.get(var, 0.0)
        if var == "IR:v438":
            continue  # decides FULL vs REDUCED, never threshold-dropped
        (keep if pct >= COVERAGE_THRESHOLD * 100 else drop).append((target, var, pct))
        if abs(pct - COVERAGE_THRESHOLD * 100) <= 5:
            border.append((target, var, pct))
    for target, var, pct in keep:
        print(f"  KEEP  {target:<28} <- {var:<10} ({pct:.1f}%)")
    for target, var, pct in drop:
        print(f"  DROP  {target:<28} <- {var:<10} ({pct:.1f}%)")
    if border:
        print("  borderline (within 5pp of threshold — review):")
        for target, var, pct in border:
            print(f"    {target:<28} <- {var:<10} ({pct:.1f}%)")
    v438_pct = covset.get("IR:v438", 0.0)
    print(f"\n  maternal height IR:v438 coverage = {v438_pct:.1f}% -> "
          f"FULL model where present; REDUCED model elsewhere and for MICS.")

    print("\n[audit] wrote 7 files to", MANIFESTS.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
