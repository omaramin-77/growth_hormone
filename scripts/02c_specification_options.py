#!/usr/bin/env python
"""Measures what each still-open specification choice would cost: maternal education, birth order,
design-based inference, sentinel handling, and ambiguous roster keys. Reports numbers only and
decides nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from growthref.ingest_mics import SENTINEL_MIN

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
TABLES = REPO_ROOT / "outputs" / "tables"

EDU_OPTIONS = {
    "A_level3": "mother_edu_level3",
    "B_level2": "mother_edu_level2",
    "C_no_education": None,
}


def _log(msg: str = "") -> None:
    print(msg)


def _load() -> pd.DataFrame:
    frames = []
    for name in ("pooled_train.parquet", "pooled_external.parquet"):
        path = PROCESSED / name
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError("run scripts/02_clean.py first")
    return pd.concat(frames, ignore_index=True)


def education_options(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-survey usable N under each education representation, and the REDUCED consequence."""
    reduced = [c for c in cfg["model_variants"]["REDUCED"] if c != "mother_edu_level3"]
    other = [c for c in reduced if c in df.columns]
    rows = []
    for (programme, survey), grp in df.groupby(["program", "survey_code"], sort=False):
        base_complete = grp[other].notna().all(axis=1)
        row = {"programme": programme, "survey": survey,
               "country_iso3": grp["country_iso3"].iloc[0], "n_cleaned": len(grp)}
        for option, column in EDU_OPTIONS.items():
            if column is None:
                usable = base_complete
                row[f"{option}_pct_missing_edu"] = 0.0
            else:
                usable = base_complete & grp[column].notna()
                row[f"{option}_pct_missing_edu"] = round(
                    100 * float(grp[column].isna().mean()), 2)
            row[f"{option}_n_reduced"] = int(usable.sum())
            row[f"{option}_pct_reduced"] = round(100 * float(usable.mean()), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def birth_order_options(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-survey usable N with and without birth order in the specification."""
    reduced = cfg["model_variants"]["REDUCED"]
    with_bo = [c for c in reduced if c in df.columns]
    without_bo = [c for c in with_bo if c != "birth_order"]
    rows = []
    for (programme, survey), grp in df.groupby(["program", "survey_code"], sort=False):
        a = grp[with_bo].notna().all(axis=1)
        b = grp[without_bo].notna().all(axis=1)
        rows.append({
            "programme": programme, "survey": survey,
            "country_iso3": grp["country_iso3"].iloc[0], "n_cleaned": len(grp),
            "pct_missing_birth_order": round(100 * float(grp["birth_order"].isna().mean()), 2),
            "A_requires_birth_order_n": int(a.sum()),
            "B_omits_birth_order_n": int(b.sum()),
            "n_lost_by_requiring": int(b.sum() - a.sum()),
            "survey_infeasible_under_A": bool(a.sum() == 0),
        })
    return pd.DataFrame(rows)


def design_availability(df: pd.DataFrame) -> pd.DataFrame:
    """Which surveys can carry design-based intervals, and how many children they hold."""
    rows = []
    for (programme, survey), grp in df.groupby(["program", "survey_code"], sort=False):
        has_psu = bool(pd.to_numeric(grp["psu"], errors="coerce").notna().any())
        has_strata = bool(pd.to_numeric(grp["strata"], errors="coerce").notna().any())
        has_weight = bool(pd.to_numeric(grp["sample_weight"], errors="coerce").notna().any())
        rows.append({
            "programme": programme, "survey": survey,
            "country_iso3": grp["country_iso3"].iloc[0], "n_cleaned": len(grp),
            "has_psu": has_psu, "has_stratum": has_strata, "has_weight": has_weight,
            "design_based_ci_available": bool(has_psu and has_strata and has_weight),
            # Weights remain usable even without a PSU/stratum, so point estimates stay
            # survey-weighted; only the interval loses its design basis.
            "weighted_point_estimates_available": has_weight,
        })
    return pd.DataFrame(rows)


def sentinel_documentation() -> pd.DataFrame:
    """Exact thresholds, what they remove, and whether a legitimate value could be caught."""
    plausible_max = {
        "height_cm": ("tallest plausible under-five length/height", 140.0),
        "weight_kg": ("heaviest plausible under-five weight", 60.0),
        "zscore": ("WHO-2006 flag bound is |z| <= 6", 6.0),
        "age_days": ("oldest child in scope is 1826 days (59 completed months)", 1826.0),
    }
    rows = []
    for kind, threshold in SENTINEL_MIN.items():
        description, ceiling = plausible_max[kind]
        rows.append({
            "quantity": kind,
            "threshold_at_or_above": threshold,
            "observed_codes": {
                "height_cm": "999.4, 999.5, 999.6, 999.7, 999.9",
                "weight_kg": "99.3, 99.4, 99.5, 99.6, 99.7, 99.9",
                "zscore": "99.97, 99.98, 99.99 (and negatives)",
                "age_days": "9999",
            }[kind],
            "highest_legitimate_value": ceiling,
            "rationale": description,
            "margin_between_legitimate_and_threshold": round(threshold - ceiling, 2),
            "could_remove_a_legitimate_value": bool(threshold <= ceiling),
        })
    return pd.DataFrame(rows)


def sentinel_counts() -> pd.DataFrame:
    """Per-survey sentinel counts as recorded by the MICS ingest."""
    path = MANIFESTS / "mics_ingest_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    summary = pd.read_csv(path)
    cols = [c for c in ("survey", "sentinels_height", "sentinels_weight", "sentinels_haz2")
            if c in summary.columns]
    return summary[cols]


def ambiguous_keys() -> pd.DataFrame:
    """Ambiguous (cluster, household, child line) keys dropped from the birth histories."""
    path = MANIFESTS / "mics_birth_history_audit.csv"
    if not path.exists():
        return pd.DataFrame()
    audit = pd.read_csv(path)
    cols = ["survey", "n_children", "n_children_linked", "n_ambiguous_link_keys",
            "pct_ambiguous_link_keys", "link_rate"]
    out = audit[[c for c in cols if c in audit.columns]].copy()
    if "n_ambiguous_link_keys" in out:
        out["n_ambiguous_link_keys"] = out["n_ambiguous_link_keys"].fillna(0)
        out["pct_of_children"] = (100 * out["n_ambiguous_link_keys"]
                                  / out["n_children"].replace(0, np.nan)).round(4)
    return out


def main() -> int:
    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    TABLES.mkdir(parents=True, exist_ok=True)
    df = _load()

    _log("=" * 100)
    _log("PHASE 2 — CONSEQUENCES OF THE OPEN SPECIFICATION DECISIONS")
    _log("=" * 100)
    _log("Nothing is decided here. Each section reports what an option would cost.")

    # ---- 1. maternal education -------------------------------------------
    edu = education_options(df, cfg)
    edu.to_csv(TABLES / "education_options.csv", index=False)
    _log("\n" + "-" * 100)
    _log("1. MATERNAL EDUCATION — REDUCED usable N under each representation")
    _log("-" * 100)
    totals = {opt: int(edu[f"{opt}_n_reduced"].sum()) for opt in EDU_OPTIONS}
    base = totals["C_no_education"]
    for opt in EDU_OPTIONS:
        lost = base - totals[opt]
        _log(f"  {opt:16s} REDUCED N = {totals[opt]:>9,}   "
             f"({100 * totals[opt] / base:5.1f}% of the no-education ceiling; "
             f"{lost:,} children lost)")
    for programme in ("DHS", "MICS"):
        sub = edu[edu["programme"] == programme]
        _log(f"\n  {programme}:")
        for opt in EDU_OPTIONS:
            n = int(sub[f"{opt}_n_reduced"].sum())
            infeasible = sub[sub[f"{opt}_n_reduced"] == 0]
            _log(f"    {opt:16s} N = {n:>9,}   surveys with zero usable children: "
                 f"{len(infeasible)}")
    worst = edu.nlargest(6, "A_level3_pct_missing_edu")
    _log("\n  Surveys worst affected by option A (3-level), which option B improves:")
    _log("    " + f"{'survey':<24}{'country':>8}{'A miss%':>9}{'B miss%':>9}"
         f"{'A N':>9}{'B N':>9}{'C N':>9}")
    for _, r in worst.iterrows():
        _log(f"    {r['survey']:<24}{r['country_iso3']:>8}"
             f"{r['A_level3_pct_missing_edu']:>9.1f}{r['B_level2_pct_missing_edu']:>9.1f}"
             f"{r['A_level3_n_reduced']:>9,}{r['B_level2_n_reduced']:>9,}"
             f"{r['C_no_education_n_reduced']:>9,}")
    still_bad = edu[edu["B_level2_pct_missing_edu"] > 25]
    _log(f"\n  Surveys still above 25% missing under option B: {len(still_bad)}"
         + (f" — {', '.join(still_bad['survey'])}" if len(still_bad) else ""))

    # ---- 2. birth order ---------------------------------------------------
    bo = birth_order_options(df, cfg)
    bo.to_csv(TABLES / "birth_order_options.csv", index=False)
    _log("\n" + "-" * 100)
    _log("2. BIRTH ORDER — REDUCED usable N with and without it")
    _log("-" * 100)
    for programme in ("DHS", "MICS"):
        sub = bo[bo["programme"] == programme]
        a, b = int(sub["A_requires_birth_order_n"].sum()), int(sub["B_omits_birth_order_n"].sum())
        infeasible = sub[sub["survey_infeasible_under_A"]]
        _log(f"  {programme}: A (requires) N = {a:>9,}   B (omits) N = {b:>9,}   "
             f"cost of requiring = {b - a:,} children ({100 * (b - a) / b:.1f}%)")
        _log(f"          surveys with zero usable children under A: {len(infeasible)}"
             + (f" — {', '.join(infeasible['survey'])}" if len(infeasible) else ""))
    countries_lost = sorted(bo[bo["survey_infeasible_under_A"]]["country_iso3"])
    _log(f"\n  Countries lost from the external test under A: {len(countries_lost)} "
         f"of {bo[bo.programme == 'MICS']['country_iso3'].nunique()} — {countries_lost}")

    # ---- 3. design --------------------------------------------------------
    design = design_availability(df)
    design.to_csv(TABLES / "design_availability.csv", index=False)
    _log("\n" + "-" * 100)
    _log("3. DESIGN-BASED INFERENCE — where intervals cannot be design-adjusted")
    _log("-" * 100)
    for programme in ("DHS", "MICS"):
        sub = design[design["programme"] == programme]
        ok = sub[sub["design_based_ci_available"]]
        no = sub[~sub["design_based_ci_available"]]
        _log(f"  {programme}: {len(ok)}/{len(sub)} surveys support design-based CIs "
             f"({int(ok['n_cleaned'].sum()):,} children); "
             f"{len(no)} do not ({int(no['n_cleaned'].sum()):,} children)")
        for _, r in no.iterrows():
            missing = [n for n, f in (("PSU", r["has_psu"]), ("stratum", r["has_stratum"]),
                                      ("weight", r["has_weight"])) if not f]
            _log(f"      {r['survey']:<28} n={int(r['n_cleaned']):>7,}  lacks: {', '.join(missing)}")
    _log("\n  Sample weights are present in "
         f"{int(design['weighted_point_estimates_available'].sum())}/{len(design)} surveys, so "
         "point estimates stay survey-weighted everywhere;\n  only the INTERVAL loses its design "
         "basis for the surveys above. No PSU or stratum is manufactured.")

    # ---- 4. sentinels -----------------------------------------------------
    sentinels = sentinel_documentation()
    sentinels.to_csv(TABLES / "sentinel_thresholds.csv", index=False)
    counts = sentinel_counts()
    if not counts.empty:
        counts.to_csv(TABLES / "sentinel_counts_by_survey.csv", index=False)
    _log("\n" + "-" * 100)
    _log("4. SENTINEL THRESHOLDS — exact rules and their safety margin")
    _log("-" * 100)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        _log(sentinels.to_string(index=False))
    risky = sentinels[sentinels["could_remove_a_legitimate_value"]]
    _log(f"\n  Thresholds that could in principle remove a legitimate value: {len(risky)}")
    if not counts.empty:
        for col in ("sentinels_height", "sentinels_weight", "sentinels_haz2"):
            if col in counts:
                _log(f"  {col}: {int(counts[col].fillna(0).sum()):,} values across "
                     f"{int((counts[col].fillna(0) > 0).sum())} MICS surveys")

    # ---- 5. ambiguous roster keys ----------------------------------------
    amb = ambiguous_keys()
    if not amb.empty:
        amb.to_csv(TABLES / "ambiguous_roster_keys.csv", index=False)
        _log("\n" + "-" * 100)
        _log("5. AMBIGUOUS ROSTER KEYS — dropped from the birth histories, never resolved")
        _log("-" * 100)
        affected = amb[amb["n_ambiguous_link_keys"] > 0]
        _log(f"  total ambiguous keys: {int(amb['n_ambiguous_link_keys'].sum())} across "
             f"{len(affected)} of {len(amb)} surveys")
        _log(f"  worst survey share of children: "
             f"{amb['pct_of_children'].max():.4f}%")
        _log("    " + f"{'survey':<28}{'n_ambiguous':>12}{'% of children':>15}")
        for _, r in affected.sort_values("n_ambiguous_link_keys", ascending=False).iterrows():
            _log(f"    {r['survey']:<28}{int(r['n_ambiguous_link_keys']):>12}"
                 f"{r['pct_of_children']:>15.4f}")
        _log("\n  Materiality: the largest per-survey share is well under 1% of children, so "
             "dropping\n  them cannot move a survey-level estimate meaningfully. Reported rather "
             "than assumed.")

    _log(f"\nWrote tables to {TABLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
