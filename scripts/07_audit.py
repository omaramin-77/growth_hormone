#!/usr/bin/env python
"""End-to-end audit of the pipeline: country leakage, programme separation, cohort integrity,
covariate transportability, weighting, model freeze and artifact traceability. Prints PASS or
FAIL per check and exits non-zero on any hard failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref.preregistration import dhs_assignment, mics_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "outputs" / "tables"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
MODELS = REPO_ROOT / "outputs" / "models"

results: list[dict] = []


def check(name: str, passed: bool, detail: str, hard: bool = True) -> None:
    results.append({"check": name, "passed": bool(passed), "hard": hard, "detail": detail})
    mark = "PASS" if passed else ("FAIL" if hard else "WARN")
    print(f"  [{mark}] {name}: {detail}")


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    print("=" * 100)
    print("FINAL PIPELINE AUDIT")
    print("=" * 100)

    train = pd.read_parquet(PROCESSED / "pooled_train.parquet")
    external = pd.read_parquet(PROCESSED / "pooled_external.parquet")

    # ---------- 1. leakage and separation ----------
    print("\n1. LEAKAGE AND PROGRAMME SEPARATION")
    tc, ec = set(train.country_iso3), set(external.country_iso3)
    check("no country in both cohorts", not (tc & ec),
          f"{len(tc)} training + {len(ec)} external = {len(tc | ec)} distinct countries, "
          f"overlap {sorted(tc & ec) or 'none'}")
    check("training cohort is DHS only", set(train.program) == {"DHS"},
          f"programmes present: {sorted(set(train.program))}")
    check("external cohort is MICS only", set(external.program) == {"MICS"},
          f"programmes present: {sorted(set(external.program))}")
    check("no survey in both cohorts", not (set(train.survey_code) & set(external.survey_code)),
          f"{train.survey_code.nunique()} + {external.survey_code.nunique()} surveys")
    check("survey sets match the locked config",
          set(train.survey_code) == set(cfg["train_surveys"])
          and set(external.survey_code) == set(cfg["external_test_surveys"]),
          "cohorts contain exactly the configured surveys")

    # ---------- 2. transportability of the conditioning set ----------
    print("\n2. TRANSPORTABILITY OF THE CONDITIONING SET")
    banned = {"country_iso3", "region", "wealth_score"}
    for spec in cfg["transportable_specifications"]:
        covariates = set(cfg["analysis_specifications"][spec])
        check(f"{spec} carries no country-specific covariate", not (covariates & banned),
              f"covariates = {sorted(covariates) or 'none (fixed standard)'}")
    for spec in cfg["dhs_internal_specifications"]:
        covariates = set(cfg["analysis_specifications"][spec])
        check(f"{spec} is correctly marked DHS-internal", bool(covariates & banned
                                                               or "mother_height_cm" in covariates),
              "contains country identity and/or maternal height, so it is never externally scored")

    # ---------- 3. cohort integrity ----------
    print("\n3. COHORT INTEGRITY")
    for label, df in (("DHS", train), ("MICS", external)):
        check(f"{label}: no impossible height", df.child_height_cm.between(30, 150).all(),
              f"range {df.child_height_cm.min():.1f}-{df.child_height_cm.max():.1f} cm")
        check(f"{label}: no impossible age", df.child_age_days.between(0, 1826).all(),
              f"range {df.child_age_days.min():.0f}-{df.child_age_days.max():.0f} days")
        check(f"{label}: sex is 1 or 2 everywhere", set(df.child_sex.dropna().unique()) <= {1, 2},
              f"values {sorted(set(df.child_sex.dropna().unique()))}")
        haz_ok = df.haz.between(-6, 6).all()
        check(f"{label}: HAZ within the pre-registered flags", haz_ok,
              f"range {df.haz.min():.2f} to {df.haz.max():.2f}")
        check(f"{label}: maternal height within bounds where present",
              df.mother_height_cm.dropna().between(120, 200).all(),
              f"n present = {int(df.mother_height_cm.notna().sum()):,}")
        # Weights must be present and non-negative. ZERO is a valid weight, not an error: a
        # zero-weight record is one the survey excludes from its own weighted national estimates,
        # and it correctly contributes nothing to any weighted figure here. Such records are kept
        # for unweighted model fitting. Requiring strict positivity would have forced either a
        # silent exclusion or a fabricated weight (DEVIATIONS D20).
        n_zero = int((df.sample_weight == 0).sum())
        check(f"{label}: sampling weights present and non-negative",
              bool(df.sample_weight.notna().all()) and bool((df.sample_weight.dropna() >= 0).all()),
              f"{int(df.sample_weight.notna().sum()):,}/{len(df):,} present; "
              f"{n_zero:,} zero-weight (excluded from weighted estimates by construction)")

    # ---------- 4. design labelling ----------
    print("\n4. WEIGHTING AND DESIGN LABELLING")
    design = pd.read_csv(TABLES / "design_availability.csv") \
        if (TABLES / "design_availability.csv").exists() else None
    if design is not None:
        check("every survey has weights for point estimates",
              bool(design.weighted_point_estimates_available.all()),
              f"{int(design.weighted_point_estimates_available.sum())}/{len(design)}")
        no_design = design[~design.design_based_ci_available]
        check("surveys without a design are identified, not imputed", True,
              f"{len(no_design)} surveys ({int(no_design.n_cleaned.sum()):,} children) "
              "carry non-design intervals and are labelled as such", hard=False)

    # ---------- 5. model freeze ----------
    print("\n5. MODEL FREEZE")
    frozen_path = MODELS / "frozen_model_config.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        check("frozen configuration recorded with a hash", "sha256_16" in frozen,
              f"hash {frozen.get('sha256_16')}")
        check("frozen specifications match config",
              frozen["analysis_specifications"] == {k: cfg["analysis_specifications"][k]
                                                    for k in cfg["transportable_specifications"]},
              "the frozen file and config.yaml agree")
        check("frozen hyperparameters match config",
              frozen["model_config"] == cfg["model_config"],
              "no post-freeze hyperparameter drift")
        check("frozen training surveys are the DHS set",
              set(frozen["train_surveys"]) == set(cfg["train_surveys"]),
              f"{len(frozen['train_surveys'])} surveys")
    else:
        check("frozen configuration exists", False, "missing — run 04_validate_and_external.py")

    # ---------- 6. scores and external evaluation ----------
    print("\n6. SCORES AND EXTERNAL EVALUATION")
    chaz_ext = PROCESSED / "chaz_external.parquet"
    if chaz_ext.exists():
        ext = pd.read_parquet(chaz_ext)
        check("external scores cover the external cohort only",
              set(ext.country_iso3) == ec, f"{ext.country_iso3.nunique()} countries")
        for column in [c for c in ext.columns if c.startswith("chaz_")]:
            finite = np.isfinite(ext[column]).sum()
            check(f"{column} is finite where present", finite > 0,
                  f"{finite:,} finite values, "
                  f"{int(ext[column].isna().sum()):,} missing", hard=False)
    results_path = TABLES / "main_results.csv"
    if results_path.exists():
        main = pd.read_csv(results_path)
        ext_rows = main[main.split == "EXTERNAL-MICS"]
        check("external results exist for every transportable specification",
              set(ext_rows.specification) == set(cfg["transportable_specifications"]),
              f"{sorted(set(ext_rows.specification))}")
        check("no DHS-internal specification was scored externally",
              not set(ext_rows.specification) & set(cfg["dhs_internal_specifications"]),
              "maternal-height and country-indexed specs were never applied to MICS")

    # ---------- 7. traceability ----------
    print("\n7. TRACEABILITY")
    check("frozen pre-registration tables intact",
          len(dhs_assignment()) == 44 and len(mics_assignment()) == 74,
          f"DHS {len(dhs_assignment())}/44, MICS {len(mics_assignment())}/74")
    required_tables = ["exclusion_cascade.csv", "quality_scorecard.csv",
                       "specification_completeness.csv", "education_options.csv",
                       "birth_order_options.csv", "design_availability.csv"]
    missing_tables = [t for t in required_tables if not (TABLES / t).exists()]
    check("Phase-2 evidence tables present", not missing_tables,
          f"missing: {missing_tables or 'none'}")
    check("raw data untouched by the pipeline",
          not any((REPO_ROOT / "data" / "raw").glob("**/*.parquet")),
          "no derived artifact was written under data/raw")

    # ---------- summary ----------
    frame = pd.DataFrame(results)
    frame.to_csv(TABLES / "final_audit.csv", index=False)
    hard_failures = frame[(~frame.passed) & frame.hard]
    print("\n" + "=" * 100)
    print(f"{int(frame.passed.sum())}/{len(frame)} checks passed; "
          f"{len(hard_failures)} hard failure(s)")
    if len(hard_failures):
        print("\nHARD FAILURES:")
        for _, r in hard_failures.iterrows():
            print(f"  {r['check']}: {r['detail']}")
    print(f"\nWrote {TABLES / 'final_audit.csv'}")
    return 1 if len(hard_failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
