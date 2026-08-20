#!/usr/bin/env python
"""Audits whether maternal education is comparable across DHS and MICS, using only the surveys' own
embedded value labels. Writes outputs/manifests/mics_education_audit.csv.
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd
import yaml

from growthref.metadata import read_full_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"


def _mics_wm_path(survey: str) -> str | None:
    hits = glob.glob(str(REPO_ROOT / "data" / "extracted" / "mics" / survey / "**" / "wm.sav"),
                     recursive=True)
    return hits[0] if hits else None


def _dhs_ir_path(survey: str) -> str | None:
    hits = glob.glob(str(REPO_ROOT / "data" / "extracted" / "dhs" / survey / "*IR*"))
    return hits[0] if hits else None


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    rows: list[dict] = []

    # ---- DHS side: v106 (level) and v133 (single years) ----
    for survey in cfg["train_surveys"]:
        path = _dhs_ir_path(survey)
        if path is None:
            continue
        meta = read_full_metadata(path)
        labels = meta.variable_value_labels.get("v106", {})
        for code, label in sorted(labels.items(), key=lambda kv: kv[0]):
            rows.append({"programme": "DHS", "survey": survey, "variable": "v106",
                         "code": code, "label": label})
        rows.append({"programme": "DHS", "survey": survey, "variable": "v133",
                     "code": "", "label": meta.column_names_to_labels.get("v133", "ABSENT")})

    # ---- MICS side: welevel (level), WB6A/WB6B (level + grade, MICS6 only) ----
    for survey in cfg["external_test_surveys"]:
        path = _mics_wm_path(survey)
        if path is None:
            rows.append({"programme": "MICS", "survey": survey, "variable": "wm.sav",
                         "code": "", "label": "FILE NOT FOUND"})
            continue
        meta = read_full_metadata(path)
        labels = meta.variable_value_labels.get("welevel", {})
        for code, label in sorted(labels.items(), key=lambda kv: kv[0]):
            rows.append({"programme": "MICS", "survey": survey, "variable": "welevel",
                         "code": code, "label": label})
        for var in ("WB6A", "WB6B"):
            rows.append({"programme": "MICS", "survey": survey, "variable": var, "code": "",
                         "label": meta.column_names_to_labels.get(var, "ABSENT")})

    audit = pd.DataFrame(rows)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    audit.to_csv(MANIFESTS / "mics_education_audit.csv", index=False)

    # ---- summary ----
    print("=" * 100)
    print("MATERNAL EDUCATION — DHS/MICS COMPARABILITY AUDIT")
    print("=" * 100)

    dhs_years = audit[(audit.programme == "DHS") & (audit.variable == "v133")]
    print(f"\n1. Single-year education (DHS v133): present in "
          f"{int((dhs_years.label != 'ABSENT').sum())}/{len(dhs_years)} DHS training surveys.")
    mics_wb6b = audit[(audit.programme == "MICS") & (audit.variable == "WB6B")]
    print(f"   MICS WB6B (highest grade at level): present in "
          f"{int((mics_wb6b.label != 'ABSENT').sum())}/{len(mics_wb6b)} external-test surveys; "
          "converting level+grade to years needs country-specific education-system knowledge.")
    print("   => single-year education is NOT constructible on the MICS side.")

    print("\n2. DHS v106 coding, distinct schemes across the 36 training surveys:")
    dhs_lv = audit[(audit.programme == "DHS") & (audit.variable == "v106")]
    schemes = (dhs_lv.groupby("survey")
               .apply(lambda g: " | ".join(f"{int(c)}={l}" for c, l in zip(g.code, g.label)),
                      include_groups=False))
    for scheme, grp in schemes.groupby(schemes):
        print(f"   [{len(grp):2d} surveys] {scheme}")

    print("\n3. MICS welevel coding, distinct schemes across the 39 external-test surveys:")
    mics_lv = audit[(audit.programme == "MICS") & (audit.variable == "welevel")]
    schemes_m = (mics_lv.groupby("survey")
                 .apply(lambda g: " | ".join(f"{int(c)}={l}" for c, l in zip(g.code, g.label)),
                        include_groups=False))
    for scheme, grp in sorted(schemes_m.groupby(schemes_m), key=lambda kv: -len(kv[1])):
        print(f"   [{len(grp):2d} surveys] {scheme}")
        print(f"                {', '.join(sorted(grp.index))}")

    n_schemes = schemes_m.nunique()
    print(f"\n   => {n_schemes} distinct welevel coding schemes across 39 surveys. The same "
          "integer\n      denotes different levels in different surveys, so the raw code is not "
          "poolable.")
    conflated = schemes_m[schemes_m.str.contains("or none|preschool or none", case=False)]
    print(f"   => {len(conflated)} surveys conflate 'none' with 'primary' in their lowest "
          "category,\n      so a 'no education' group cannot be recovered for them at all.")
    print(f"\nWrote {MANIFESTS / 'mics_education_audit.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
