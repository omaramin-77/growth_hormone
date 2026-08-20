#!/usr/bin/env python
"""Resolves every DHS v106 and MICS welevel category to the harmonised maternal-education scales,
one row per survey and code with the survey's own label text. Fails on any label not covered by
the explicit span table.
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd
import yaml

from growthref.education import UnknownEducationLabel, resolve_value_labels
from growthref.metadata import read_full_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"

#: The education variable each programme carries. DHS v106 is the near-uniform 4-category recode;
#: MICS welevel is the recoded level (38 distinct schemes across 39 surveys — see D9).
DHS_VAR, MICS_VAR = "v106", "welevel"


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    tables: list[pd.DataFrame] = []
    failures: list[tuple[str, str]] = []

    sources = (
        [("DHS", s, glob.glob(str(REPO_ROOT / "data/extracted/dhs" / s / "*IR*")), DHS_VAR)
         for s in cfg["train_surveys"]]
        + [("MICS", s, glob.glob(str(REPO_ROOT / "data/extracted/mics" / s / "**" / "wm.sav"),
                                 recursive=True), MICS_VAR)
           for s in cfg["external_test_surveys"]]
    )

    for programme, survey, paths, var in sources:
        if not paths:
            failures.append((survey, "source file not found"))
            continue
        value_labels = read_full_metadata(paths[0]).variable_value_labels.get(var, {})
        if not value_labels:
            failures.append((survey, f"{var} carries no value labels"))
            continue
        try:
            table = resolve_value_labels(value_labels)
        except UnknownEducationLabel as exc:
            failures.append((survey, str(exc)))
            continue
        table.insert(0, "variable", var)
        table.insert(0, "survey", survey)
        table.insert(0, "programme", programme)
        tables.append(table)

    if failures:
        print(f"{'!' * 90}\nUNRESOLVED SURVEYS ({len(failures)}) — fix before proceeding:")
        for survey, msg in failures:
            print(f"  {survey}: {msg}")
        print("!" * 90)
        return 1

    mapping = pd.concat(tables, ignore_index=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(MANIFESTS / "education_level_map.csv", index=False)

    # ---- per-survey coverage: how many of a survey's categories land on each scale ----
    real = mapping[mapping["span"] != ""]  # exclude don't-know / missing categories
    coverage = (real.groupby(["programme", "survey"])
                .agg(n_categories=("code", "size"),
                     n_level3=("level3", lambda s: int(s.notna().sum())),
                     n_level4=("level4", lambda s: int(s.notna().sum())))
                .reset_index())
    coverage["level3_complete"] = coverage["n_level3"] == coverage["n_categories"]
    coverage["level4_complete"] = coverage["n_level4"] == coverage["n_categories"]
    coverage.to_csv(MANIFESTS / "education_level_coverage.csv", index=False)

    print("=" * 96)
    print("HARMONISED MATERNAL EDUCATION — LEVEL MAP")
    print("=" * 96)
    print(f"\nResolved {len(mapping)} categories across {mapping['survey'].nunique()} surveys "
          f"with no unmapped label.")
    print(f"Substantive (non-missing) categories: {len(real)}")
    print(f"  assigned on level3 (primary):     {int(real['level3'].notna().sum())} "
          f"({100 * real['level3'].notna().mean():.1f}%)")
    print(f"  assigned on level4 (sensitivity): {int(real['level4'].notna().sum())} "
          f"({100 * real['level4'].notna().mean():.1f}%)")

    for scale in ("level3", "level4"):
        flag = f"{scale}_complete"
        incomplete = coverage[~coverage[flag]]
        print(f"\nSurveys where at least one category cannot be placed on {scale}: "
              f"{len(incomplete)}/{len(coverage)}")
        for prog, grp in incomplete.groupby("programme"):
            print(f"  {prog}: {len(grp)} — {', '.join(grp['survey'])}")

    print("\nCategories that stay ambiguous on the PRIMARY (level3) scale:")
    amb = real[real["level3"].isna()][["programme", "survey", "code", "label", "span"]]
    if amb.empty:
        print("  none")
    else:
        with pd.option_context("display.width", 200, "display.max_rows", None):
            print(amb.to_string(index=False))
        print("\n  These are vocational/technical tracks and open-ended 'and above' categories "
              "whose\n  position between upper secondary and tertiary differs by national "
              "education system.\n  They are left NA rather than assigned; the resulting "
              "missingness is carried into\n  Phase 2 and reported, never imputed.")

    print(f"\nWrote {MANIFESTS / 'education_level_map.csv'}")
    print(f"Wrote {MANIFESTS / 'education_level_coverage.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
