#!/usr/bin/env python
"""Checks that the locked survey, country and threshold decisions in config.yaml agree with the
evidence manifests and with the files on disk. Fails on any inconsistency and prints the
resulting cohort sizes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from growthref.metadata import MICS_FILES, find_recode_file, read_var_metadata
from growthref.naming import DHS_COUNTRY, parse_mics_folder
from growthref.preregistration import dhs_assignment, mics_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "config.yaml"
MAN = REPO_ROOT / "outputs" / "manifests"
PKG = REPO_ROOT / "outputs" / "decision_package"

DHS_EX = REPO_ROOT / "data" / "extracted" / "dhs"
MICS_EX = REPO_ROOT / "data" / "extracted" / "mics"

CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
FAILURES: list[str] = []


def check(condition: bool, ok_msg: str, fail_msg: str) -> None:
    if condition:
        print(f"  [PASS] {ok_msg}")
    else:
        print(f"  [FAIL] {fail_msg}")
        FAILURES.append(fail_msg)


def dhs_iso(stem: str) -> str:
    return DHS_COUNTRY.get(stem[:2], ("", "?"))[1]


def mics_iso(folder: str) -> str:
    return parse_mics_folder(folder).country_iso3


def readable(path: Path) -> bool:
    try:
        names, _ = read_var_metadata(path)
        return len(names) > 0
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    train = list(CFG["train_surveys"])
    external = list(CFG["external_test_surveys"])
    excluded = list(CFG["excluded_surveys"])
    excl_surveys = [e["survey"] for e in excluded]
    min_year = CFG["thresholds"]["min_survey_year"]

    print("=" * 72)
    print("VERIFY LOCKED DECISIONS (config.yaml)")
    print("=" * 72)

    # 1) no country_iso3 in both train and external
    train_iso = {dhs_iso(s) for s in train}
    ext_iso = {mics_iso(s) for s in external}
    both = train_iso & ext_iso
    check(not both, "no country_iso3 in both train and external",
          f"country_iso3 in BOTH programmes: {sorted(both)}")

    # 2) exact counts
    check(len(train) == 36, "train_surveys has exactly 36 entries",
          f"train_surveys has {len(train)}, expected 36")
    check(len(external) == 39, "external_test_surveys has exactly 39 entries",
          f"external_test_surveys has {len(external)}, expected 39")

    # 3) every survey in the two universes appears exactly once across train/external/excluded
    dhs_universe = set(pd.read_csv(MAN / "dhs_variable_availability.csv")["survey"])
    mics_universe = set(pd.read_csv(MAN / "mics_inventory.csv")["filename"])
    universe = dhs_universe | mics_universe
    assigned = train + external + excl_surveys
    assigned_set = set(assigned)
    dups = [s for s in assigned_set if assigned.count(s) > 1]
    unaccounted = universe - assigned_set
    extras = assigned_set - universe
    check(len(assigned) == len(assigned_set), "no survey assigned to more than one bucket",
          f"surveys in >1 bucket: {dups}")
    check(not unaccounted, f"all {len(universe)} surveys accounted for exactly once",
          f"unaccounted surveys ({len(unaccounted)}): {sorted(unaccounted)}")
    check(not extras, "no assigned survey outside the on-disk universe",
          f"assigned but not in universe: {sorted(extras)}")

    # 4) every excluded survey has a non-empty reason
    missing_reason = [e["survey"] for e in excluded
                      if not str(e.get("reason", "")).strip()]
    check(not missing_reason, f"all {len(excluded)} excluded surveys carry a reason",
          f"excluded surveys with empty reason: {missing_reason}")

    # 5) every train survey exists on disk with KR and IR readable
    bad_dhs = []
    for stem in train:
        kr = find_recode_file(DHS_EX / stem, "KR")
        ir = find_recode_file(DHS_EX / stem, "IR")
        if not (kr and ir and readable(kr) and readable(ir)):
            bad_dhs.append(stem)
    check(not bad_dhs, "every train survey has readable KR + IR on disk",
          f"train surveys missing/unreadable KR or IR: {bad_dhs}")

    # 6) every external survey has ch/wm/hh/hl readable
    bad_mics = []
    for folder in external:
        files = [MICS_EX / folder / f for f in MICS_FILES]
        if not all(p.exists() and readable(p) for p in files):
            bad_mics.append(folder)
    check(not bad_mics, "every external survey has readable ch/wm/hh/hl on disk",
          f"external surveys missing/unreadable data files: {bad_mics}")

    # 7) no train survey year < min_survey_year
    dhs_final = dhs_assignment()
    too_old = [s for s in train if int(dhs_final.loc[s, "year"]) < min_year]
    check(not too_old, f"no train survey older than min_survey_year ({min_year})",
          f"train surveys with year < {min_year}: {too_old}")

    # 8) SN8S is the only train survey flagged full_infeasible
    mhf = pd.read_csv(PKG / "maternal_height_feasibility.csv").set_index("survey")
    train_infeasible = {s for s in train
                        if s in mhf.index and int(mhf.loc[s, "full_infeasible_current_data"]) == 1}
    cfg_infeasible = set(CFG["full_infeasible_surveys"])
    check(train_infeasible == {"SN8S"} == cfg_infeasible,
          "SN8S is the only FULL-infeasible train survey (matches config)",
          f"FULL-infeasible train surveys={sorted(train_infeasible)}, "
          f"config full_infeasible_surveys={sorted(cfg_infeasible)}")

    # ---- one-page summary ----
    mics_final = mics_assignment()
    full_children = int(dhs_final.loc[train, "full_complete_n"].sum())
    reduced_children_train = int(dhs_final.loc[train, "reduced_complete_n"].sum())
    reduced_children_ext = int(mics_final.loc[external, "reduced_complete_n"].sum())
    excl_by_prog = pd.Series([e["programme"] for e in excluded]).value_counts().to_dict()

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  DHS training surveys      : {len(train)}  ({len(train_iso)} countries)")
    print(f"  MICS external-test surveys: {len(external)}  ({len(ext_iso)} countries)")
    print(f"  Excluded surveys          : {len(excluded)}  "
          f"(DHS {excl_by_prog.get('DHS', 0)}, MICS {excl_by_prog.get('MICS', 0)})")
    print(f"  Universe accounted for    : {len(assigned)} / {len(universe)}")
    print(f"  Countries in both sets    : {len(both)}")
    print("  ---")
    print(f"  Training children, FULL    (sum full_complete_n)   : {full_children:,}")
    print(f"  Training children, REDUCED (sum reduced_complete_n): {reduced_children_train:,}")
    print(f"    NOTE: reduced_complete_n predates the WASH drop; BO51 (0) recovers to ~7,716,")
    print(f"          so REDUCED training will be ~{reduced_children_train + 7716:,} once recomputed.")
    print(f"  External children, REDUCED (sum reduced_complete_n): {reduced_children_ext:,}")
    print("  ---")
    if FAILURES:
        print(f"  ASSERTIONS FAILED: {len(FAILURES)}")
        for f in FAILURES:
            print(f"    - {f}")
    else:
        print("  ALL ASSERTIONS PASSED.")

    if FAILURES:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
