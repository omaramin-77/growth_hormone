#!/usr/bin/env python
"""Runs the MICS ingest across the external-test surveys, writing one parquet per survey to
data/interim/ and a coverage table to outputs/manifests/. Applies no filter and makes no
inclusion decision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from growthref.ingest_dhs import SCHEMA
from growthref.ingest_mics import EXTRA_COLUMNS, load_mics_survey

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_ROOT / "outputs" / "manifests"
INTERIM = REPO_ROOT / "data" / "interim"

#: Columns whose coverage is worth surfacing in the console summary.
_HEADLINE = ["child_age_days", "child_height_cm", "child_weight_kg", "haz_dhs_supplied",
             "mother_height_cm", "mother_edu_level3", "wealth_quintile", "birth_order",
             "urban_rural", "region", "sample_weight"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--surveys", nargs="*", help="survey folders (default: all external test)")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    surveys = args.surveys or list(cfg["external_test_surveys"])
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)

    reports: list[dict] = []
    coverage_rows: list[dict] = []
    failures: list[tuple[str, str]] = []

    for survey in surveys:
        print(f"\n{'=' * 78}\n{survey}\n{'=' * 78}")
        try:
            df = load_mics_survey(survey)
        except Exception as exc:  # recorded, never swallowed
            print(f"[ingest-mics] {survey}: FAILED — {type(exc).__name__}: {exc}")
            failures.append((survey, f"{type(exc).__name__}: {exc}"))
            continue
        rep = df.attrs["report"]
        reports.append(rep)
        row = {"survey": survey, "iso3": rep["country_iso3"], "year": rep["survey_year"],
               "round": rep["mics_round"], "n_rows": rep["n_rows"]}
        for col in SCHEMA + EXTRA_COLUMNS:
            row[f"pct_{col}"] = rep["coverage"][col]["pct_non_missing"]
        coverage_rows.append(row)
        out_path = INTERIM / f"{survey}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"[ingest-mics] {survey}: wrote {out_path.name} ({len(df):,} rows)")

    cov = pd.DataFrame(coverage_rows)
    cov.to_csv(MANIFESTS / "mics_ingest_coverage.csv", index=False)

    summary = pd.DataFrame([{
        "survey": r["survey_code"], "iso3": r["country_iso3"], "year": r["survey_year"],
        "round": r["mics_round"], "n_rows": r["n_rows"],
        "ch_wm_rate": round(r["merges"].get("ch_wm", {}).get("rate", float("nan")), 4),
        "ch_hh_rate": round(r["merges"].get("ch_hh", {}).get("rate", float("nan")), 4),
        "age_source": r["age_days_source"],
        "birth_order": r["birth_order"]["status"],
        "pct_birth_order": r["birth_order"].get("pct_non_missing"),
        "education": r["education"]["status"],
        "design_ci": r["design_based_ci_available"],
        "n_absent_concepts": len(r["absent_concepts"]),
        "sentinels_height": r["sentinels_removed"].get("child_height_cm"),
        "sentinels_weight": r["sentinels_removed"].get("child_weight_kg"),
        "sentinels_haz2": r["sentinels_removed"].get("HAZ2"),
        "pct_haz_flagged": r.get("pct_haz_flagged"),
    } for r in reports])
    summary.to_csv(MANIFESTS / "mics_ingest_summary.csv", index=False)

    print(f"\n\n{'#' * 100}\n# MICS INGEST SUMMARY\n{'#' * 100}")
    with pd.option_context("display.max_columns", None, "display.width", 250,
                           "display.max_rows", None):
        print(summary.to_string(index=False))

    if not cov.empty:
        print("\n\nCOVERAGE — percent non-missing, headline columns")
        disp = cov.set_index("survey")[[f"pct_{c}" for c in _HEADLINE]]
        disp.columns = _HEADLINE
        with pd.option_context("display.max_columns", None, "display.width", 250,
                               "display.max_rows", None):
            print(disp.to_string())
        print(f"\nTOTAL rows ingested: {int(cov['n_rows'].sum()):,} across {len(cov)} surveys")

    if failures:
        print(f"\n{'!' * 78}\nFAILED SURVEYS ({len(failures)}):")
        for survey, msg in failures:
            print(f"  {survey}: {msg}")
        print("!" * 78)

    print(f"\nWrote {MANIFESTS / 'mics_ingest_coverage.csv'}")
    print(f"Wrote {MANIFESTS / 'mics_ingest_summary.csv'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
